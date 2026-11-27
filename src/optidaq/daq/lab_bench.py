"""Live optical-bench operations used by the V2 preflight and lab runner."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import ctypes
import hashlib
import math
import os
from pathlib import Path
import signal
import subprocess
from tempfile import NamedTemporaryFile
import time

import numpy as np

from optidaq.actuators.motor_point_raster import AXES, MotorPointRasterController
from optidaq.data.transforms import fit_center, rotate
from optidaq.extensions.lab_camera import make_lab_client, read_camera_settings, verify_external_settings
from optidaq.extensions.vialux_alp import AlpDmd


def _xy(counts):
    if set(counts) != set(AXES) or any(type(v) is not int or not -2**31 <= v < 2**31 for v in counts.values()):
        raise ValueError(f"Expected absolute X/Y encoder counts: {counts}")
    return counts


def validate_bench(cfg):
    """Check the optical setup without importing PyDA or connecting to equipment."""
    options = cfg['preflight']['bench']
    if type(options.get('stop_manual_dmd', True)) is not bool:
        raise ValueError('preflight.bench.stop_manual_dmd must be a boolean')
    center = _xy(cfg['motors']['reference_counters'])
    park = _xy(options['park_counts'])
    waypoint = _xy(options['waypoint_counts'])
    stroke = _xy(options['max_move_counts'])
    if min(stroke.values()) <= 0:
        raise ValueError('max_move_counts must be positive')
    for axis in AXES:
        low, high = options['scan_limits_counts'][axis]
        if type(low) is not int or type(high) is not int or not low <= center[axis] <= high or low >= high:
            raise ValueError(f'{axis}: invalid survey bounds or seed outside them')
    previous = center
    for step in _route(center, park, waypoint, stroke):
        if any(abs(previous[a] - step[a]) > stroke[a] for a in AXES):
            raise ValueError('Dock/waypoint route exceeds the configured motor stroke')
        previous = step
    device = cfg['dmd']['device']
    period = device['picture_time_us']
    if type(period) is not int or period <= 0 or device.get('bit_depth', 8) != 8:
        raise ValueError('DMD calibration requires 8-bit patterns and a positive integer period')
    if 'field_side_mirrors' in options and (type(options['field_side_mirrors']) is not int or options['field_side_mirrors'] <= 0):
        raise ValueError('field_side_mirrors must be a positive integer')
    for name in ('field_profile', 'laser_profile'):
        if set(options[name]) != {'cam1', 'cam2'}:
            raise ValueError(f'{name}: specify an exposure and gain for cam1/cam2')
        for cam, row in options[name].items():
            us, gain = row['exposure_us'], row['gain']
            if (type(us) is not int or us < 1 or type(gain) not in (float, int)
                    or not math.isfinite(gain) or gain < 0 or (name == 'field_profile' and us % period)):
                raise ValueError(f'{name}.{cam}: invalid exposure/gain or fractional DMD period')
    for cam, box in options.get('survey_rois', {}).items():
        if (cam not in ('cam1', 'cam2') or not isinstance(box, list) or len(box) != 4
                or any(type(v) is not int for v in box) or min(box[:2]) < 0 or min(box[2:]) < 1):
            raise ValueError(f'{cam}: invalid survey ROI')
    if cfg['actuator']['mode'] in ('dmd', 'dmd_pattern_scan') and 'saturation' in cfg['preflight']:
        streams = cfg['dmd']['streams']
        if len(streams) > 1 and cfg['dmd'].get('seed') is None:
            raise ValueError('DMD saturation checks need a seeded stream mix')
        for stream in streams:
            params = stream.get('params', {})
            if (stream['name'] == 'dynamic_patterns' or params.get('shuffle')) and params.get('seed') is None:
                raise ValueError('DMD saturation checks need reproducible science patterns; set the source seed')
        indices = cfg['preflight']['saturation'].get('pattern_indices', [0])
        if not isinstance(indices, list) or not indices or any(
                type(i) is not int or not 0 <= i < cfg['dmd']['count'] for i in indices):
            raise ValueError('DMD saturation pattern_indices must identify configured science patterns')


def _route(current, target, waypoint, max_move):
    """Use the surveyed waypoint and split a long Y move through its central Y."""
    stops = []
    if abs(target['x'] - current['x']) >= max_move['x'] and target != waypoint and current != waypoint:
        if not min(current['x'], target['x']) < waypoint['x'] < max(current['x'], target['x']):
            raise ValueError("Clearance waypoint is outside the required long X move")
        stops.append(waypoint)
    route = []
    for stop in [*stops, target]:
        if abs(stop['y'] - current['y']) > max_move['y']:
            route.append(dict(x=current['x'], y=waypoint['y']))
        route.append(stop)
        current = stop
    return route


def _native(dmd, name, code, value=None):
    """Use the ALP 4.x 32-bit API for DMD mode and projection-state readback."""
    alp = dmd._alp
    call = getattr(alp._ALPLib, name)
    device = int(getattr(alp.ALP_ID, 'value', alp.ALP_ID))
    i32 = ctypes.c_int32
    call.restype = i32
    if value is None:
        answer = i32()
        call.argtypes = [ctypes.c_uint32, i32, ctypes.POINTER(i32)]
        status = call(device, code, ctypes.byref(answer))
        value = answer.value
    else:
        call.argtypes = [ctypes.c_uint32, i32, i32]
        status = call(device, code, value)
    if status:
        raise RuntimeError(f"{name}({code}) returned {status}")
    return value


def _check_projector(dmd, mode, projection):
    state = (_native(dmd, 'AlpDevInquire', 2064), _native(dmd, 'AlpProjInquire', 2400))
    if state != (mode, projection):
        raise RuntimeError(f"DMD returned {state}, expected mode={mode} projection={projection}")


def _release(dmd):
    try:
        dmd.halt()
        _native(dmd, 'AlpDevControl', 2064, 1)
        _check_projector(dmd, 1, 1201)
        if _native(dmd, 'AlpDevInquire', 2016) != 0 or _native(dmd, 'AlpDevInquire', 2021) == 255:
            raise RuntimeError("DMD connection could not be verified")
    finally:
        AlpDmd.close(dmd)  # Halt, FreeSeq and Free, including after a failed verification.


class _ParkedProjector(AlpDmd):
    def __init__(self, bench, qualified=None):
        super().__init__(**bench.cfg['dmd']['device'])
        self.bench = bench
        self.qualified = qualified or {}
        self.index = 0

    def open(self):
        self.bench.motor._read_idle(self.bench.clear)
        self.bench.released = False
        super().open()
        try:
            self.halt()
            settings = self._alp
            timing = {k: int(settings.SeqInquire(code)) for k, code in
                      [('bits', 2200), ('n_images', 2201), ('period_us', 2203), ('illumination_us', 2204)]}
            timing['mode'] = _native(self, 'AlpProjInquire', 2300)
            self.bench.report['dmd_timing'] = timing
            if (timing['bits'] != self.bit_depth or timing['n_images'] != 1 or timing['mode'] != 2301
                    or timing['period_us'] != self.picture_time_us or not 0 < timing['illumination_us'] <= timing['period_us']):
                raise RuntimeError("DMD sequence timing/master-mode readback differs from the configuration")
            _native(self, 'AlpDevControl', 2064, 0)
            _check_projector(self, 0, 1201)
        except BaseException:
            self.close()
            raise

    def show(self, frame):
        self.bench.motor._read_idle(self.bench.clear)
        digest = _frame_hash(frame)
        if self.index in self.qualified and digest != self.qualified[self.index]:
            raise RuntimeError(f'DMD frame {self.index} differs from the saturation-tested pattern')
        super().show(frame)
        _check_projector(self, 0, 1200)
        self.frame_sha256 = digest
        self.index += 1

    def verify_held(self, point):
        if self.index != point.index + 1:
            raise RuntimeError("DMD pattern advanced during capture")
        _check_projector(self, 0, 1200)
        return {'pattern_index': point.index, 'dmd_frame_sha256': self.frame_sha256,
                'park_counts': self.bench._idle(self.bench.clear), 'dmd_projection_state': 1200}

    def close(self):
        if self._alp is not None:
            _release(self)
            self.bench.released = True


def _frame_hash(frame):
    return hashlib.sha256(np.ascontiguousarray(frame)).hexdigest()


def _camera_geometry(daq, client, device):
    requested = daq.get_value(client, device + '/Setting')
    applied = daq.get_value(client, device + '/AcquiredParameters')
    return dict(window=list(map(int, requested['imageWindow'])),
                roi=list(map(int, requested['imageROI'])),
                enabled=bool(requested['imageROIEnable']),
                applied_roi=list(map(int, applied['acqImageROI'])),
                applied_enabled=bool(applied['acqImageROIEnable']),
                binning=[int(applied['acqCameraBinning' + name]) for name in ('Hor', 'Ver')])


_DMD_DISPLAYS = (
    'experiments/dmd_control', 'tests/dmd_show_png_left_half',
    'tests/dmd_show_random_sgm', 'tests/dmd_show_sliding_blocks',
)
# Match the Python entry point, including the legacy CLEAR2026 checkout. A
# collector that imports a display module or names one in its arguments is separate.
_display_scripts = '|'.join(_DMD_DISPLAYS)
_display_modules = '|'.join(path.replace('/', '[.]') for path in _DMD_DISPLAYS)
_display_directories = {Path(path).name + '.py': Path(path).parent.name for path in _DMD_DISPLAYS}
_display_basenames = '|'.join(Path(path).name for path in _DMD_DISPLAYS)
_DMD_DISPLAY_PATTERN = (
    r'([^[:space:]]*/)?python([0-9]+([.][0-9]+)*)?[[:space:]]+'
    r'(-[BuEIOPsS]+[[:space:]]+)*'
    rf'(([^[:space:]]*/)?({_display_scripts})[.]py|([.]/)?({_display_basenames})[.]py'
    rf'|-m[[:space:]]+({_display_modules}))'
    r'([[:space:]].*)?'
)


def _manual_dmd_processes(*command):
    """Use the same current-user, whole-command match to identify, interrupt and recheck displays."""
    result = subprocess.run([*command, '-u', str(os.getuid()), '-fx', _DMD_DISPLAY_PATTERN],
                            capture_output=True, text=True)
    if result.returncode not in (0, 1):  # procps returns 1 when nothing matches.
        raise RuntimeError(f"DMD display check failed ({command[0]}): {result.stderr.strip()}")
    return sorted(int(pid) for pid in result.stdout.split())


@contextmanager
def bench_lock(cfg):
    """Own the bench across preflight, acquisition, and restoration."""
    import fcntl
    path = cfg['preflight']['bench'].get('lock_path', '/tmp/clear26_full_validation.lock')
    with open(path, 'a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("An acquisition owns the optical bench") from exc
        # Classify competing users of the bench before interrupting a manual display.
        candidates = set(_manual_dmd_processes('pgrep'))
        displays = []
        markers = {'experiment_lab_v1.py',
                   'camera_preview.py', 'camera_area_magnifier.py', 'run_night.py',
                   'preflight.py', 'night_queue.py', 'run_camera_study.py'}
        markers.update(_display_directories)
        markers.update(path.replace('/', '.') for path in _DMD_DISPLAYS)
        for line in subprocess.check_output(['ps', '-eo', 'pid=,comm=,args='], text=True).splitlines():
            parts = line.strip().split(None, 2)
            if len(parts) == 3 and int(parts[0]) != os.getpid() and 'python' in Path(parts[1]).name.lower():
                scripts = [arg for arg in parts[2].split()[1:] if not arg.startswith('-')]
                if int(parts[0]) in candidates:
                    script = str(Path(scripts[0]))
                    if script in _display_directories:
                        # Resolve a bare filename against its own working directory.
                        try:
                            cwd = Path(os.readlink(f'/proc/{parts[0]}/cwd'))
                        except FileNotFoundError:
                            if Path('/proc/self').is_dir() and not Path(f'/proc/{parts[0]}').exists():
                                continue
                            raise RuntimeError(f"Cannot verify working directory for {script}") from None
                        if cwd.name != _display_directories[script]:
                            raise RuntimeError(f"Unrecognized manual DMD tool location: {cwd / script}")
                    displays.append(int(parts[0]))
                elif scripts and Path(scripts[0]).name in markers:
                    raise RuntimeError(f"Close the active bench tool {Path(scripts[0]).name} first")
        if displays:
            displays.sort()
            if not cfg['preflight']['bench'].get('stop_manual_dmd', True):
                raise RuntimeError(f"Manual DMD display active (PIDs {displays}); stop it before preflight")
            print(f"Stopping manual DMD display (PIDs {displays})...", flush=True)
            for pid in displays:
                # Restrict the signal to the checked PID as well as its owner and command.
                with NamedTemporaryFile(mode='w') as pidfile:
                    pidfile.write(f'{pid}\n')
                    pidfile.flush()
                    _manual_dmd_processes('pkill', '-INT', '-F', pidfile.name)
            deadline = time.monotonic() + 10
            while remaining := _manual_dmd_processes('pgrep'):
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Manual DMD display still active after 10 s (PIDs {remaining})")
                time.sleep(0.2)
            print("Manual DMD display stopped.", flush=True)
        yield displays


class LabBench:
    """Hardware state for one preflight and the acquisition it qualifies."""
    def __init__(self, cfg):
        from optidaq.extensions import cern_pyda as daq
        self.daq = daq
        self.cfg = cfg
        self.options = cfg['preflight']['bench']
        validate_bench(cfg)
        self.clear = self.options['park_counts']
        self.waypoint = self.options['waypoint_counts']
        self.center = cfg['motors']['reference_counters']
        self.max_move = self.options['max_move_counts']
        self.limits = self.options['scan_limits_counts']
        self.cameras = daq.camera_map_from_config(cfg)
        if set(self.cameras) != {'cam1', 'cam2'} or len(set(self.cameras.values())) != 2:
            raise ValueError("Optical registration requires distinct cam1 and cam2")
        self.client = make_lab_client(cfg['rbac']['enabled'])
        self.original = read_camera_settings(self.client, self.cameras)
        verify_external_settings(self.original)
        self.original_geom = self._geometry()
        for cam, geom in self.original_geom.items():
            if geom['roi'] != geom['applied_roi'] or geom['enabled'] != geom['applied_enabled'] or geom['binning'] != [1, 1]:
                raise RuntimeError(f"{cam}: native 1×1 with consistent ROI readbacks required")
        self.windows = {cam: row['window'] for cam, row in self.original_geom.items()}
        self.rois = {cam: row['roi'] if row['enabled'] else row['window'] for cam, row in self.original_geom.items()}
        # A one-point controller validates the axes for both laser and DMD stages.
        stride = {a: max(1, math.ceil(2 * cfg['motors'][a]['tol_counts']) + 1) for a in AXES}
        motor_cfg = {**cfg, 'motors': {**cfg['motors'], 'return_to_start': False},
                     'scan': dict(nx=1, ny=1, stride_counts=stride, start_offset_counts=dict(x=0, y=0))}
        self.motor = MotorPointRasterController(self.client, motor_cfg)
        self.motor.preflight()
        self.validate_targets({'center': self.center})
        self._check_route(self.motor.initial_counters, self.clear)
        self.touched = {cam: set() for cam in self.cameras}
        self.geom_touched = set()
        self.confirmed = self.released = self.laser_ready = False
        self.stamps = dict.fromkeys(self.cameras, 0)
        self.report = {'captures': [], 'cleanup': {}}
        self.qualified_patterns = {}
        self.field_exposure_us = self.options['field_profile']['cam2']['exposure_us']

    def _geometry(self):
        return {cam: _camera_geometry(self.daq, self.client, dev) for cam, dev in self.cameras.items()}

    def _idle(self, target=None):
        return {k: v['position_counter'] for k, v in self.motor._read_idle(target).items()}

    def start(self, *, confirmed=False):
        idle = self._idle()
        print(f"Motor readback {idle}, seed {self.center}, dock {self.clear}, waypoint {self.waypoint}.", flush=True)
        if not confirmed and input("Confirm the coordinate frame, dock and waypoint. Type YES: ").strip().upper() != 'YES':
            raise RuntimeError("Bench coordinates were not confirmed")
        self.motor._read_idle(idle)
        self.confirmed = True
        self.release()
        self.set_rois({**self.windows, **self.options.get('survey_rois', {})})

    def release(self):
        self.released = self.laser_ready = False
        device = AlpDmd(**self.cfg['dmd']['device'])
        device.open()
        _release(device)
        self.released = True

    def projector_device(self):
        return _ParkedProjector(self, self.qualified_patterns)

    def _check_route(self, current, target):
        stops = _route(current, _xy(target), self.waypoint, self.max_move)
        for step in stops:
            for axis in AXES:
                self.motor.axes[axis].range_check_absolute_counters([step[axis]])
                if abs(current[axis] - step[axis]) > self.max_move[axis]:
                    raise ValueError(f"{axis} move exceeds the verified clearance stroke")
            current = step
        return stops

    def validate_targets(self, targets):
        for name, target in targets.items():
            _xy(target)
            for axis in AXES:
                low, high = self.limits[axis]
                if not low <= target[axis] <= high:
                    raise ValueError(f"{name}: {axis} target exceeds surveyed scan limits")
                self.motor.axes[axis].range_check_absolute_counters([target[axis]])

    def move(self, target):
        if not self.confirmed or not self.released:
            raise RuntimeError("Motor movement requires confirmed coordinates and a released DMD")
        for step in self._check_route(self._idle(), target):
            self.motor._move(step)
        return self._idle(target)

    def park(self):
        return self.move(self.clear)

    def _set_geometry(self, cam, box, enabled):
        window = self.windows[cam]
        desired = dict(self.original_geom[cam], roi=box, applied_roi=box, enabled=enabled, applied_enabled=enabled)
        self.geom_touched.add(cam)
        self.daq.set_value(self.client, self.cameras[cam] + '/Setting', {
            'imageROIEnable': enabled, 'imageWindow': np.asarray(window, dtype=np.int32),
            'imageROI': np.asarray(box, dtype=np.int32)})
        deadline = time.monotonic() + 15
        while _camera_geometry(self.daq, self.client, self.cameras[cam]) != desired:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"{cam}: hardware geometry readback differs from {desired}")
            time.sleep(.2)

    def set_rois(self, rois):
        if set(rois) != set(self.cameras):
            raise ValueError("Both camera rectangles are required")
        for cam, box in rois.items():
            wx, wy, ww, wh = self.windows[cam]
            x, y, w, h = box
            if (any(type(v) is not int for v in box) or w <= 0 or h <= 0 or x < wx or y < wy
                    or x + w > wx + ww or y + h > wy + wh):
                raise ValueError(f"{cam}: invalid native ROI {box}")
        for cam, box in rois.items():
            self._set_geometry(cam, list(box), True)
        self.rois = {c: row['applied_roi'] for c, row in self._geometry().items()}
        if self.rois != rois:
            raise RuntimeError("Camera geometry changed after applying both ROIs")
        self.laser_ready = False
        return deepcopy(self.rois)

    def _profile(self, profiles):
        for cam, row in profiles.items():
            us, gain = row['exposure_us'], row['gain']
            limits = self.original[cam]['CameraSetting']
            if (type(us) is not int or not limits['cameraExposureTimeUs_min'] <= us <= limits['cameraExposureTimeUs_max']
                    or not limits['cameraGain_min'] <= gain <= limits['cameraGain_max']):
                raise ValueError(f'{cam}: camera profile outside live limits')
        for cam, device in self.cameras.items():
            row = profiles[cam]
            self.touched[cam].update(('cameraExposureTimeUs', 'cameraGain'))
            self.daq.set_value(self.client, device + '/CameraSetting', {
                'cameraExposureTimeUs': np.int64(row['exposure_us']), 'cameraGain': np.float64(row['gain'])})
        deadline = time.monotonic() + 15
        while True:
            settings = read_camera_settings(self.client, self.cameras)
            if all(settings[c]['AcquiredParameters']['acqCameraExposureTimeUs'] == profiles[c]['exposure_us']
                   and settings[c]['AcquiredParameters']['acqCameraGain'] == profiles[c]['gain'] for c in self.cameras):
                verify_external_settings(settings)
                self.expected = settings
                return
            if time.monotonic() >= deadline:
                raise TimeoutError('Exposure/gain readback failed')
            time.sleep(.2)

    def _frames(self, camera, barrier):
        # Read held light at stable settings, rejecting first, buffered and duplicate frames.
        reader = make_lab_client(False)
        sub = reader.subscribe(self.cameras[camera] + '/LastImage', context=self.cfg['tap']['subscribe_selector'],
                               receive_first_updates=False)
        iterator = iter(sub)
        images, numbers, stamps = [], [], []
        deadline = time.monotonic() + 25
        try:
            while len(images) < 3:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f'{camera}: fresh held frames did not arrive')
                try:
                    msg = iterator.next(timeout=min(.5, remaining))
                except Exception as exc:
                    if type(exc).__name__ == 'SubscriptionTimeoutError':
                        continue
                    raise
                if msg.exception is not None:
                    raise msg.exception
                if self.daq._is_first_subscription_update(msg):
                    continue
                stamp = int(self.daq.plain(msg.data['imageTimeStamp']))
                number = int(self.daq.plain(msg.data['imageNumber']))
                if stamp <= max(barrier, self.stamps[camera]) or number in numbers:
                    continue
                image = np.asarray(self.daq.plain(msg.data['image2D']))
                if (image.shape != tuple(reversed(self.rois[camera][2:])) or image.dtype.kind not in 'ui'
                        or image.min() < 0 or image.max() > 4095 or int(self.daq.plain(msg.data['triggerMode'])) != 3):
                    raise RuntimeError(f'{camera}: expected fresh external-trigger Mono12 frame at applied ROI')
                images.append(image.astype(np.uint16, copy=True))
                numbers.append(number)
                stamps.append(stamp)
                self.stamps[camera] = stamp
        finally:
            msg = iterator = sub = reader = None
        return np.stack(images), numbers, stamps

    def _capture(self, label, target, projector=None):
        if projector is None and not self.released:
            raise RuntimeError("Laser capture requires a released DMD")
        if projector is not None:
            _check_projector(projector, 0, 1200)
        time.sleep(.55 + max(v['AcquiredParameters']['acqCameraExposureTimeUs'] for v in self.expected.values()) / 1e6)
        actual = self._idle(target)
        barrier = time.time_ns()
        samples = {c: self._frames(c, barrier) for c in self.cameras}
        if self._idle(target) != actual:
            raise RuntimeError("Motor readback changed during a held exposure")
        if projector is not None:
            _check_projector(projector, 0, 1200)
        state = read_camera_settings(self.client, self.cameras)
        verify_external_settings(self.expected, state)
        profiles = {
            cam: {'exposure_us': row['AcquiredParameters']['acqCameraExposureTimeUs'],
                  'gain': row['AcquiredParameters']['acqCameraGain']}
            for cam, row in state.items()
        }
        self.report['captures'].append(dict(label=label, target=target, actual=actual, rois=deepcopy(self.rois), profiles=profiles,
            image_numbers={c:v[1] for c,v in samples.items()}, image_timestamps_ns={c:v[2] for c,v in samples.items()}))
        return {c:v[0] for c,v in samples.items()}, actual

    def field(self):
        self.park()
        self._check_projector_exposures(self.options['field_profile'])
        self._profile(self.options['field_profile'])
        device = _ParkedProjector(self)
        device.open()
        try:
            h, w = device.height, device.width
            full_side = int(min(h, w) / np.sqrt(2))
            side = self.options.get('field_side_mirrors', full_side)
            if side > full_side:
                raise ValueError(f"Requested diamond exceeds the native DMD's {full_side}-mirror square")
            self.report['dmd_field'] = {'pattern': 'diamond', 'side_mirrors': side, 'rotation_deg': 45,
                                        'native_height': h, 'native_width': w}
            diamond = rotate(fit_center(np.full((side,side), 255, np.uint8), height=h, width=w), degrees=45)
            captures = {}
            for label, frame in [('dark', np.zeros((h,w), np.uint8)), ('white', diamond), ('flat', np.full((h,w),255,np.uint8))]:
                device.show(frame)
                captures[label], _ = self._capture('field-' + label, self.clear, device)
            return captures
        finally:
            self.laser_ready = False
            device.close()

    def laser_dark(self, cam1_exposure_us=None):
        self.laser_ready = False
        self.park()
        profiles = deepcopy(self.options['laser_profile'])
        if cam1_exposure_us is not None:
            profiles['cam1']['exposure_us'] = cam1_exposure_us
        self._profile(profiles)
        images, _ = self._capture('laser-dark', self.clear)
        self.laser_ready = True
        return images

    def laser(self, label, target):
        if not self.laser_ready:
            raise RuntimeError("Measure a matched laser dark after changing ROI, exposure or source")
        self.validate_targets({label: target})
        self.move(target)
        time.sleep(.9)
        return self._capture(label, target)

    @property
    def science_rois(self):
        result = {}
        for cam in self.cameras:
            row = self.daq.camera_setting_for_alias(cam, self.cfg['camera_setting'], self.cameras)
            if self.daq.camera_binning_factors(row) != (1, 1):
                raise ValueError(f"{cam}: V2 optical measurements require native 1×1 binning")
            if not self.daq.camera_roi_enabled(row):
                result[cam] = list(self.windows[cam])
            elif 'roi' in row:
                result[cam] = list(self.daq._roi_values(row['roi']))
            else:
                result[cam] = list(self.original_geom[cam]['applied_roi'] if self.original_geom[cam]['applied_enabled']
                                   else self.windows[cam])
        return result

    def _science_profile(self, cfg):
        rows = {c: self.daq.camera_setting_for_alias(c, cfg['camera_setting'], self.cameras) for c in self.cameras}
        return {cam: {'exposure_us': row['cameraExposureTimeUs'], 'gain': row['cameraGain']} for cam, row in rows.items()}

    def _check_projector_exposures(self, profile):
        period = self.cfg['dmd']['device']['picture_time_us']
        if any(row['exposure_us'] % period for row in profile.values()):
            raise ValueError(f"DMD exposure must cover whole {period} us projection periods")

    def science_dmd(self):
        """Yield qualification frames from the science stream at the configured exposure."""
        from optidaq.actuators.dmd_pattern_scan import DmdPatternScanController
        self.park()
        self.laser_ready = False
        profile = self._science_profile(self.cfg)
        self._check_projector_exposures(profile)
        self._profile(profile)
        dark, _ = self._capture('science-dmd-dark', self.clear)
        ctl = DmdPatternScanController(self.client, self.cfg)
        ctl.device = _ParkedProjector(self)
        wanted = set(self.cfg['preflight']['saturation'].get('pattern_indices', [0]))
        if not wanted or any(type(i) is not int or not 0 <= i < len(ctl.plan) for i in wanted):
            raise ValueError("DMD saturation pattern_indices must refer to a configured pattern")
        ctl.preflight()
        try:
            for point in ctl.plan[:max(wanted) + 1]:
                _, source_id, pattern = next(ctl.stream)
                if point.index not in wanted:
                    continue
                frame = ctl.display(pattern)
                ctl.device.show(frame)
                label = f"dmd-{point.index}-{source_id}"
                images, _ = self._capture(label, self.clear, ctl.device)
                self.qualified_patterns[point.index] = _frame_hash(frame)
                yield label, dark, images
        finally:
            ctl.cleanup()

    def readback(self):
        state = read_camera_settings(self.client, self.cameras)
        verify_external_settings(state)
        geom = self._geometry()
        return {'motor_counts': self._idle(), 'dmd_timing': self.report.get('dmd_timing'),
                'camera_settings': state,
                'dmd_field': self.report.get('dmd_field'),
                'qualified_dmd_frame_sha256': dict(self.qualified_patterns), 'cameras': {
            c: dict(roi_xywh=g['applied_roi'] if g['applied_enabled'] else g['window'],
                    roi_enabled=g['applied_enabled'], binning_xy=g['binning'],
                    exposure_us=state[c]['AcquiredParameters']['acqCameraExposureTimeUs'],
                    gain=state[c]['AcquiredParameters']['acqCameraGain'])
            for c,g in geom.items()}}

    def prepare_acquisition(self, mode, effective_cfg):
        """Verify the science profile again immediately before transfer to acquisition."""
        self.release()
        if mode == 'motor_raster':
            target = effective_cfg['motors']['reference_counters']
            self.validate_targets({'science centre': target})
            self.move(target)
        else:
            self.park()
            if mode in ('dmd', 'dmd_pattern_scan'):
                self._check_projector_exposures(self._science_profile(effective_cfg))
        settings = effective_cfg['camera_setting']
        for cam in self.cameras:
            row = self.daq.camera_setting_for_alias(cam, settings, self.cameras)
            for key in self.daq.camera_setting_payload(row):
                if key not in self.original[cam]['CameraSetting']:
                    raise ValueError(f'{cam}: cannot restore unknown camera setting {key}')
                self.touched[cam].add(key)
            self.geom_touched.add(cam)
        configured = self.daq.configure_cameras(
            self.client, self.cameras, settings, get_selector=self.cfg['tap'].get('get_selector'),
            use_subscription=True, subscribe_selector=self.cfg['tap']['subscribe_selector'])
        state = self.readback()
        state['camera_configuration_readback'] = configured
        for cam, actual in state['cameras'].items():
            row = self.daq.camera_setting_for_alias(cam, settings, self.cameras)
            enabled = self.daq.camera_roi_enabled(row)
            roi = list(self.daq._roi_values(row['roi'])) if enabled and 'roi' in row else None
            if (actual['exposure_us'] != row['cameraExposureTimeUs'] or actual['gain'] != row['cameraGain']
                    or actual['binning_xy'] != [1, 1] or (not enabled and actual['roi_enabled'])
                    or (roi is not None and (not actual['roi_enabled'] or actual['roi_xywh'] != roi))):
                raise RuntimeError(f'{cam}: applied camera state differs from the qualified science settings')
        return state

    def cleanup(self):
        if not self.confirmed:
            return
        errors = []
        try:
            self.release()
        except Exception as exc:
            errors.append('source release: ' + str(exc))
        try:
            if not self.motor.abort():
                raise RuntimeError("motor stop could not be confirmed")
            if self.released:
                self.report['cleanup']['park_readback'] = self.park()
        except Exception as exc:
            errors.append('motor stop/parking: ' + str(exc))
        for cam in self.cameras:
            try:
                if self.touched[cam]:
                    original = self.original[cam]['CameraSetting']
                    payload = self.daq.camera_setting_payload({k: original[k] for k in self.touched[cam]})
                    self.daq.set_value(self.client, self.cameras[cam] + '/CameraSetting', payload)
                if cam in self.geom_touched:
                    row = self.original_geom[cam]
                    self._set_geometry(cam, row['roi'], row['enabled'])
            except Exception as exc:
                errors.append(f'{cam} restoration: {exc}')
        try:
            deadline = time.monotonic() + 15
            while self._geometry() != self.original_geom or read_camera_settings(self.client, self.cameras) != self.original:
                if time.monotonic() >= deadline:
                    raise RuntimeError("original camera state did not return")
                time.sleep(.2)
        except Exception as exc:
            errors.append('camera verification: ' + str(exc))
        self.report['cleanup']['errors'] = errors
        if errors:
            raise RuntimeError('Bench cleanup failed: ' + ', '.join(errors))


@contextmanager
def open_bench(cfg, *, confirmed=False):
    """Call under bench_lock. Restoration also runs on failed startup or interruption."""
    bench = LabBench(cfg)
    def interrupted(*_):
        raise KeyboardInterrupt('Optical bench interrupted')
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        for sig in previous:
            signal.signal(sig, interrupted)
        bench.start(confirmed=confirmed)
        yield bench
    finally:
        for sig in previous:
            signal.signal(sig, signal.SIG_IGN)
        try:
            bench.cleanup()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
