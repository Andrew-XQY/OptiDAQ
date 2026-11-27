"""Offline checks for the optical bench's move/release and qualification boundaries."""
import os
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from optidaq.daq import lab_bench as lab


SEED = dict(x=79528, y=18924)
PARK = dict(x=109912, y=18924)
VIA = dict(x=94912, y=18924)


def make_bench():
    bench = object.__new__(lab.LabBench)
    bench.confirmed = True
    bench.released = True
    bench.center, bench.clear, bench.waypoint = SEED, PARK, VIA
    bench.max_move = dict(x=24000, y=15000)
    bench.limits = dict(x=[74412,85412], y=[4908,34908])
    bench.motor = Mock()
    bench.motor.axes = {'x': Mock(), 'y': Mock()}
    return bench


def test_dock_and_probe_consistently_use_verified_route():
    bench = make_bench()
    assert bench._check_route(SEED, PARK) == [VIA, PARK]
    assert bench._check_route(PARK, SEED) == [VIA, SEED]
    bench.validate_targets({'center': SEED})
    with pytest.raises(ValueError, match='surveyed scan limits'):
        bench.validate_targets({'corner': dict(x=85413, y=18924)})
    bench.released = False
    with pytest.raises(RuntimeError, match='released DMD'):
        bench.move(SEED)
    bench.motor._move.assert_not_called()


@pytest.fixture
def displays(monkeypatch, tmp_path):
    """Simulate procps filtering against fixture command lines; never signal a process."""
    uid = os.getuid()
    fixture = SimpleNamespace(cfg={'preflight': {'bench': {'lock_path': str(tmp_path/'lock')}}},
                              processes={}, signalled=[], ignore_interrupt=False)
    original_run = subprocess.run

    def ps(*_args, **_kwargs):
        return ''.join(f'{pid} python3 {command}\n' for pid, (_, command) in fixture.processes.items())

    def procps(argv, **_kwargs):
        assert argv[0] in ('pgrep', 'pkill')
        assert argv[argv.index('-u') + 1] == str(uid)
        switches = ''.join(arg[1:] for arg in argv[1:-1] if arg.startswith('-'))
        assert 'x' in switches and 'f' in switches
        # Use the same POSIX extended-regex and full-line matching as procps.
        matches = [pid for pid, (owner, cmd) in fixture.processes.items()
                   if owner == uid and original_run(['grep', '-Exq', '--', argv[-1]], text=True,
                                                    input=cmd + '\n').returncode == 0]
        if argv[0] == 'pkill':
            assert '-INT' in argv or '-SIGINT' in argv
            from pathlib import Path
            target_pid = int(Path(argv[argv.index('-F') + 1]).read_text())
            matches = [pid for pid in matches if pid == target_pid]
            fixture.signalled.extend(matches)
            if not fixture.ignore_interrupt:
                for pid in matches:
                    del fixture.processes[pid]
        return subprocess.CompletedProcess(argv, 0 if matches else 1,
                                           stdout=''.join(f'{pid}\n' for pid in matches), stderr='')

    monkeypatch.setattr(lab.subprocess, 'check_output', ps)
    monkeypatch.setattr(lab.subprocess, 'run', procps)
    return fixture


def test_bench_stops_manual_displays_and_retains_idle_motor_console(displays):
    uid = os.getuid()
    displays.processes = {
        205: (uid, '/venv/bin/python3 -u /afs/lab/experiments/dmd_control.py --test diamond_cross'),
        203: (uid, 'python tests/dmd_show_sliding_blocks.py'),
        204: (uid, 'python tests/dmd_show_random_sgm.py'),
        202: (uid, 'python tests/dmd_show_png_left_half.py'),
        206: (uid, 'python experiments/motor_control.py'),
        207: (uid, 'python archive.py experiments/dmd_control.py'),
    }
    with lab.bench_lock(displays.cfg) as stopped:
        assert stopped == [202, 203, 204, 205]
        assert set(displays.processes) == {206, 207}
        assert sorted(displays.signalled) == stopped


@pytest.mark.parametrize('folder,allowed', [('experiments', True), ('unrelated', False)])
def test_bare_dmd_script_uses_its_launch_directory(displays, monkeypatch, folder, allowed):
    displays.processes[41] = (os.getuid(), 'python -Bu ./dmd_control.py --test checker')
    monkeypatch.setattr(lab.os, 'readlink', lambda path: f'/lab/repo/{folder}')
    if allowed:
        with lab.bench_lock(displays.cfg):
            assert displays.signalled == [41]
    else:
        with pytest.raises(RuntimeError, match='tool location'), lab.bench_lock(displays.cfg):
            pytest.fail('A same-name script in an unrelated directory must stay untouched.')
        assert not displays.signalled


@pytest.mark.parametrize('blocker', ['disabled', 'foreign', 'collector'])
def test_bench_holds_before_interrupting_a_preview(displays, blocker):
    uid = os.getuid()
    displays.processes[101] = (uid, 'python experiments/dmd_control.py --test white')
    if blocker == 'disabled':
        displays.cfg['preflight']['bench']['stop_manual_dmd'] = False
    elif blocker == 'foreign':
        displays.processes[102] = (uid + 1, 'python experiments/dmd_control.py --test checker')
    else:
        displays.processes[102] = (uid, 'python experiments/experiment_lab_v1.py')
    with pytest.raises(RuntimeError), lab.bench_lock(displays.cfg):
        pytest.fail('The blocked preflight must not start.')
    assert not displays.signalled


def test_bench_waits_for_preview_exit_before_starting(displays, monkeypatch):
    displays.processes[301] = (os.getuid(), 'python experiments/dmd_control.py --test white')
    displays.ignore_interrupt = True
    elapsed = []
    monkeypatch.setattr(lab, 'time', SimpleNamespace(monotonic=lambda: sum(elapsed), sleep=elapsed.append))
    with pytest.raises((RuntimeError, TimeoutError)), lab.bench_lock(displays.cfg):
        pytest.fail('The preview still holds the projector.')
    assert 10 <= sum(elapsed) < 11
    assert displays.signalled == [301]


def test_projector_refuses_qualification_mismatch_before_display(monkeypatch):
    bench = make_bench()
    bench.cfg = {'dmd': {'device': {'picture_time_us': 20000}}}
    bench.qualified_patterns = {0: lab._frame_hash(np.array([[1]], dtype=np.uint8))}
    device = bench.projector_device()
    display = Mock()
    monkeypatch.setattr(lab.AlpDmd, 'show', display)
    monkeypatch.setattr(lab, '_check_projector', Mock())
    with pytest.raises(RuntimeError, match='differs'):
        device.show(np.array([[2]], dtype=np.uint8))
    display.assert_not_called()
    device.show(np.array([[1]], dtype=np.uint8))
    display.assert_called_once()
    assert device.index == 1
    bench.motor._read_idle.assert_called_with(PARK)


def test_failed_release_still_stops_motor_without_parking(monkeypatch):
    bench = make_bench()
    def failed_release():
        bench.released = False
        raise RuntimeError('ALP device busy')
    bench.release = failed_release
    bench.park = Mock()
    bench.cameras = {}
    bench._geometry = lambda: {}
    bench.original = bench.original_geom = {}
    bench.client = None
    bench.report = {'cleanup': {}}
    monkeypatch.setattr(lab, 'read_camera_settings', lambda *_: {})
    with pytest.raises(RuntimeError, match='ALP device busy'):
        bench.cleanup()
    bench.motor.abort.assert_called_once()
    bench.park.assert_not_called()


def test_camera_crops_are_native_sensor_boxes(monkeypatch):
    bench = make_bench()
    bench.cameras = {'cam1': 'one', 'cam2': 'two'}
    bench.windows = {'cam1': [0,0,1200,1200], 'cam2': [0,0,2000,1200]}
    bench.cfg = {'camera_setting': {'cam1': {'roi_enabled': False},
                                   'cam2': {'roi': dict(offsetX=980,offsetY=590,width=440,height=460)}}}
    bench.daq = SimpleNamespace(
        camera_setting_for_alias=lambda cam, cfg, cams: cfg[cam],
        camera_binning_factors=lambda row: (1,1),
        camera_roi_enabled=lambda row: row.get('roi_enabled', True),
        _roi_values=lambda r: (r['offsetX'] - r['width']//2, r['offsetY'] - r['height']//2, r['width'], r['height']))
    assert bench.science_rois == {'cam1': [0,0,1200,1200], 'cam2': [760,360,440,460]}
    bench._set_geometry = Mock()
    with pytest.raises(ValueError, match='native ROI'):
        bench.set_rois({'cam1': [0,0,1600,1200], 'cam2': [760,360,440,460]})
    bench._set_geometry.assert_not_called()


def test_optical_config_rejects_mismatched_dmd_period_and_offstage_route(tmp_path):
    from copy import deepcopy
    from pathlib import Path
    import json

    fixture = Path(__file__).resolve().parents[1] / 'configs' / 'experiment_lab_v2.example.json'
    cfg = json.loads(fixture.read_text())
    lab.validate_bench(cfg)
    bad = deepcopy(cfg)
    bad['preflight']['bench']['field_profile']['cam2']['exposure_us'] += 1
    with pytest.raises(ValueError, match='fractional DMD period'):
        lab.validate_bench(bad)
    bad = deepcopy(cfg)
    bad['preflight']['bench']['waypoint_counts']['x'] = bad['motors']['reference_counters']['x']
    with pytest.raises(ValueError, match='waypoint'):
        lab.validate_bench(bad)


def test_science_handoff_retains_configuration_readbacks():
    bench = make_bench()
    bench.cfg = {'tap': {'subscribe_selector': 'SPS.USER.ALL'}}
    bench.cameras = {'cam1': 'camera1', 'cam2': 'camera2'}
    settings = dict(roi_enabled=False, cameraExposureTimeUs=6000, cameraGain=1.0)
    requested = dict.fromkeys(bench.cameras, settings)
    bench.original = {cam: {'CameraSetting': {'cameraGain': 0.0}} for cam in bench.cameras}
    bench.touched = {cam: set() for cam in bench.cameras}
    bench.geom_touched = set()
    bench.client = object()
    bench.release, bench.park = Mock(), Mock()
    bench.daq = Mock()
    bench.daq.camera_setting_for_alias.side_effect = lambda cam, rows, devices: rows[cam]
    bench.daq.camera_setting_payload.return_value = {'cameraGain': 1.0}
    bench.daq.camera_roi_enabled.return_value = False
    configured = {cam: {'fesa': dev, 'requested': settings, 'readback': {'cameraGain': 1.0}}
                  for cam, dev in bench.cameras.items()}
    bench.daq.configure_cameras.return_value = configured
    summaries = {cam: dict(exposure_us=6000, gain=1.0, roi_enabled=False, binning_xy=[1, 1])
                 for cam in bench.cameras}
    bench.readback = Mock(return_value={'cameras': summaries})
    state = bench.prepare_acquisition('noop', {'camera_setting': requested})
    assert state['cameras'] == summaries
    assert state['camera_configuration_readback'] == configured
