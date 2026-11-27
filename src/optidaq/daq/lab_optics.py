"""Optical checks for the lab runner. All coordinates are native sensor pixels or absolute encoder counts."""

from __future__ import annotations

from math import isfinite

import numpy as np

from . import lab_optics_imaging as imaging
from . import lab_optics_registration as reg
from .lab_config import actuator_mode
from optidaq.extensions.lab_camera import camera_setting_for_alias


CHECKS = ("cam1_fibre_roi", "cam2_field_roi", "laser_center", "saturation")


def _probe_counts(config):
    pre = config["preflight"]
    return pre.get("laser_center", {}).get("probe_counts", pre.get("bench", {}).get("probe_counts"))


def validate_optics(config, only=None, override_reason=None):
    """Validate measurement policy before opening the bench. Return the selected check names."""
    pre = config["preflight"]
    if not isinstance(pre, dict):
        raise ValueError("preflight must be an object")
    unknown = set(pre) - {*CHECKS, "bench", "_comment"}
    if unknown:
        raise ValueError(f"Unknown optical preflight keys: {sorted(unknown)}")
    if only is not None and (only not in CHECKS or only not in pre):
        raise ValueError(f"Requested check is not configured: {only}")
    selected = [name for name in CHECKS if name in pre and (only is None or only == name)]
    for name in selected:
        if not isinstance(pre[name], dict):
            raise ValueError(f"preflight.{name} must be an object")
    for name in ("cam1_fibre_roi", "cam2_field_roi"):
        if name in selected:
            margin = pre[name]["target_margin_px"]
            if type(margin) is not int or margin < 1:
                raise ValueError(f"{name}.target_margin_px must be a positive integer")
    if "cam2_field_roi" in selected and pre["cam2_field_roi"].get("include_laser_corners", True) is not True:
        raise ValueError("Cam2 field ROI must include all four laser corner spots")
    if "laser_center" in selected:
        policy = pre["laser_center"]
        for key in (
            "aim_px",
            "accept_limit_px",
            "outward_margin_px",
            "corner_tolerance_px",
        ):
            value = policy[key]
            if type(value) not in (float, int) or not isfinite(value) or value <= 0:
                raise ValueError(f"laser_center.{key} must be a positive finite number")
        if policy["aim_px"] > policy["accept_limit_px"]:
            raise ValueError("Laser centre aim exceeds its acceptance limit")
    if selected and (set(selected) != {"saturation"} or actuator_mode(config) == "motor_raster"):
        probes = _probe_counts(config)
        if not isinstance(probes, dict) or set(probes) != set(reg.CORNERS):
            raise ValueError("Four named absolute motor probe_counts are required")
        for target in probes.values():
            if not isinstance(target, dict) or set(target) != {"x", "y"}:
                raise ValueError("Each probe requires x and y absolute motor counts")
            reg._counts(target)
            limits = pre["bench"].get("scan_limits_counts")
            if limits and any(not limits[axis][0] <= value <= limits[axis][1] for axis, value in target.items()):
                raise ValueError("Laser probe counts must lie within the surveyed scan limits")
        reg._edges([reg._counts(probes[name]) for name in reg.CORNERS])
    if override_reason is not None and (
        "saturation" not in selected
        or pre["saturation"].get("allow_override") is not True
        or not isinstance(override_reason, str)
        or not override_reason.strip()
    ):
        raise ValueError("A clipping override requires an enabled advisory saturation check and a reason")
    if "saturation" in selected:
        policy = pre["saturation"]
        limit = policy["max_clipped_nonhot_pixels"]
        if type(limit) is not int or limit < 0:
            raise ValueError("max_clipped_nonhot_pixels must be a nonnegative integer")
        if actuator_mode(config) == "motor_raster":
            for camera, row in _science_profile(config).items():
                diagnostic = pre["bench"]["laser_profile"][camera]
                if (
                    diagnostic["gain"] != row["gain"]
                    or camera == "cam2"
                    and diagnostic["exposure_us"] != row["exposure_us"]
                ):
                    raise ValueError(
                        f"{camera}: laser_profile gains and Cam2 exposure must match camera_setting"
                    )
    if "saturation" in pre:
        fallbacks = pre["saturation"].get("cam1_fallback_us", [])
        if not isinstance(fallbacks, list) or any(type(x) is not int or x <= 0 for x in fallbacks):
            raise ValueError("cam1_fallback_us must be a list of positive exposure times")
        if fallbacks != sorted(set(fallbacks), reverse=True):
            raise ValueError("cam1_fallback_us must be strictly descending")
    return selected


def _field(bench):
    frames = bench.field()
    dark = frames["dark"]["cam2"]
    white = imaging.corrected(frames["white"]["cam2"], dark)
    flat = imaging.corrected(frames["flat"]["cam2"], dark)
    return imaging.field(white, flat, bench.rois["cam2"], exposure_us=bench.field_exposure_us)


def _sample_sites(bench, targets, exposure_us, *, need_spots, need_fibre, saturation=None, fibre=None,
                  keep_frames=False, dark=None):
    """Measure the five sites; retain raw frames only for grading the same applied crop."""
    bench.validate_targets(targets)
    if dark is None:
        dark = bench.laser_dark(cam1_exposure_us=exposure_us)
    result = {"sites": {}, "readbacks": {}, "saturation": {}, "dark": dark}
    if keep_frames:
        result.update(frames={}, exposure_us=exposure_us,
                      rois={cam: list(roi) for cam, roi in bench.rois.items()})
    envelope = None
    for name in ("center", *reg.CORNERS):
        lit, actual = bench.laser(name, targets[name])
        result["readbacks"][name] = actual
        if keep_frames:
            result["frames"][name] = lit
        if name == "center":
            dock = imaging.parked_laser(dark["cam2"], lit["cam2"], bench.rois["cam2"])
            if not dock["passed"]:
                raise _DockIsolationError(f"Cam2 laser dock isolation check failed: {dock}")
            result["dock"] = dock
        if saturation is not None:
            result["saturation"][name] = _grade(lit, dark, bench.rois, fibre, saturation)
        if need_spots:
            result["sites"][name] = imaging.spot(
                imaging.corrected(lit["cam2"], dark["cam2"]), bench.rois["cam2"]
            )
        if need_fibre:
            try:
                image = imaging.corrected(lit["cam1"], dark["cam1"])
            except imaging.LightClipped as exc:
                raise _Cam1Clip(f"Cam1 at {name}: {exc}") from exc
            envelope = image if envelope is None else np.maximum(envelope, image, out=envelope)
    result["envelope"] = envelope
    return result


class _DockIsolationError(ValueError):
    """Source isolation must hold before continuing with any laser measurement."""


class _Cam1Clip(ValueError):
    """Cam1 alone can use a configured shorter diagnostic exposure."""


def _grade(lit, dark, rois, fibre, policy):
    checks = {}
    for camera in ("cam1", "cam2"):
        checks[camera] = imaging.camera_metrics(
            lit[camera],
            dark[camera],
            camera,
            rois[camera],
            fibre,
            policy["max_clipped_nonhot_pixels"],
        )
    for camera, measured in checks.items():
        if not measured["signal_passed"]:
            raise ValueError(f"{camera} science signal failed: {measured}")
    return checks


def _calibrate(bench, field, targets, first, exposure_us, policy, *, need_fibre):
    """Use two measured motor axes, then reimage every new command before accepting it."""
    latest = first
    history = []
    corner_attempts = 0
    initial_error = None
    while True:
        measured = reg.assess(
            field,
            latest["sites"],
            bench.rois["cam2"],
            policy,
            center_tolerance_px=policy["accept_limit_px"],
        )
        error = measured["center_error_px"]
        if initial_error is None:
            initial_error = error
        print(
            f"Cam2 centre error {error:.2f} px, largest corner error "
            f"{measured['max_corner_target_error_px']:.2f} px",
            flush=True,
        )
        adjust_center = error > policy["aim_px"] and len(history) < 2
        if (measured["corners_passed"] and not adjust_center) or (
            not measured["corners_passed"] and corner_attempts >= 2
        ):
            if not measured["passed"]:
                raise ValueError(reg.failure_reason(measured))
            return targets, latest, history, initial_error
        updated = dict(targets)
        if adjust_center:
            command = None
            if not history:
                try:
                    command = reg.corrected_center(measured, latest["readbacks"], first["readbacks"])
                except reg.MotorMapError:
                    pass
            method = "five-site"
            if command is None:
                method = "local-xy"
                local_sites, actual = {}, {}
                origin = targets["center"]
                probes = {"center": origin}
                for axis, step in (("x", 400), ("y", 1000)):
                    direction = -1 if origin[axis] > bench.center[axis] else 1
                    probes[axis] = {**origin, axis: origin[axis] + direction * step}
                bench.validate_targets(probes)
                for target in probes.values():
                    reg.require_inside_probe(target, first["readbacks"])
                for name, target in probes.items():
                    lit, actual[name] = bench.laser("local-" + name, target)
                    local_sites[name] = imaging.spot(
                        imaging.corrected(lit["cam2"], first["dark"]["cam2"]), bench.rois["cam2"]
                    )
                command = reg.corrected_center(
                    measured,
                    latest["readbacks"],
                    first["readbacks"],
                    local_sites=local_sites,
                    local_actual=actual,
                )
            updated["center"] = command
            history.append({"method": method, "from_error_px": error, "command": command})
        if not measured["corners_passed"]:
            try:
                updated.update(reg.corrected_targets(measured, latest["readbacks"]))
                corner_attempts += 1
            except reg.MotorMapError:
                if not (adjust_center and len(history) == 1):
                    raise
        targets = updated
        # Laser mode, ROI and exposure stay fixed for this uninterrupted survey.
        first.pop("envelope", None)
        latest = _sample_sites(bench, targets, exposure_us, need_spots=True, need_fibre=need_fibre,
                               dark=first["dark"])


class _CropDrift(ValueError):
    """The effective centre moved on the independently remeasured crop."""


def _geometry(bench, cfg, selected, exposure_us, survey):
    pre = cfg["preflight"]
    center = "laser_center" in selected
    screen = center or "cam2_field_roi" in selected
    fibre_needed = "cam1_fibre_roi" in selected
    seed = dict(bench.center)
    targets = {"center": seed, **_probe_counts(cfg)}
    if bench.rois != survey:
        bench.set_rois(survey)
    print("Surveying the centre and four corners.", flush=True)
    field = _field(bench) if screen else None
    first = _sample_sites(bench, targets, exposure_us, need_spots=screen, need_fibre=fibre_needed)
    proposed = dict(bench.science_rois)
    history, initial_error = [], None
    latest = first
    if center:
        targets, latest, history, initial_error = _calibrate(
            bench, field, targets, first, exposure_us, pre["laser_center"], need_fibre=fibre_needed
        )
    if fibre_needed:
        margin = pre["cam1_fibre_roi"]["target_margin_px"]
        proposed["cam1"] = _fibre_crop(latest.pop("envelope"), survey["cam1"], margin)
    if screen:
        # A standalone centre measurement uses the same qualified screen crop.
        margin = pre.get("cam2_field_roi", {}).get("target_margin_px", 8)
        proposed["cam2"] = imaging.screen_roi(field, latest["sites"], bench.rois["cam2"], margin)
    del first, latest  # Release survey images before acquiring the native crops.
    return _verify_geometry(bench, cfg, selected, exposure_us, survey, proposed, targets, history, initial_error)


def _fibre_crop(envelope, survey, margin):
    # The fit bins relative to the crop origin. Check the proposed grid on
    # the wide image before spending another motor pass on actual readback.
    crop = imaging.fibre(envelope, survey, margin)["roi_xywh"]
    while True:
        x, y, w, h = crop
        dx, dy = x - survey[0], y - survey[1]
        try:
            imaging.fibre(envelope[dy : dy + h, dx : dx + w], crop, margin, verify_only=True, survey_roi=survey)
            return crop
        except imaging.FibreCropAdjustment as exc:
            crop = exc.roi_xywh  # Strictly expands inside the finite surveyed window.
        except ValueError:
            # Only a real exposure on the applied crop can disqualify the wide fit.
            return crop


def _verify_geometry(bench, cfg, selected, exposure_us, survey, proposed, targets, history, initial_error):
    pre = cfg["preflight"]
    center = "laser_center" in selected
    screen = center or "cam2_field_roi" in selected
    fibre_needed = "cam1_fibre_roi" in selected
    policy = pre.get("laser_center")
    keep_frames = ("saturation" in selected and actuator_mode(cfg) == "motor_raster"
                   and exposure_us == _science_profile(cfg)["cam1"]["exposure_us"])
    cropped = None
    for attempt in range(3):
        print(f"Verifying applied sensor crops: {proposed}", flush=True)
        bench.set_rois(proposed)
        try:
            if screen and cropped is None:
                cropped = _field(bench)
            result, final = _check_crop(
                bench, pre, cropped, fibre_needed, survey["cam1"], targets, exposure_us, keep_frames
            )
            if center:
                measured = reg.assess(
                    cropped,
                    final["sites"],
                    bench.rois["cam2"],
                    policy,
                    center_tolerance_px=policy["accept_limit_px"],
                )
                if not measured["passed"]:
                    if measured["tight_spot_sides"]:
                        raise imaging.SurveyBoundary(
                            reg.failure_reason(measured), measured["tight_spot_sides"]
                        )
                    if measured["corners_passed"] and not measured["center_within_tolerance"]:
                        raise _CropDrift(reg.failure_reason(measured))
                    raise ValueError("Final Cam2 crop: " + reg.failure_reason(measured))
            break
        except imaging.FibreCropAdjustment as exc:
            if attempt == 2:
                raise
            print(str(exc), flush=True)
            proposed["cam1"] = exc.roi_xywh
        except imaging.SurveyBoundary as exc:
            if attempt == 2:
                raise
            try:
                proposed["cam2"] = imaging.expand_survey(proposed["cam2"], survey["cam2"], exc.sides, step_px=8)
            except ValueError:
                raise exc
            cropped = None  # The DMD reference must match the new Cam2 crop.
    if keep_frames:
        result["_laser_sample"] = final
    if center:
        result["laser_center"] = {
            "seed_counts": dict(bench.center) if initial_error is not None else dict(targets["center"]),
            "initial_error_px": initial_error if initial_error is not None else measured["center_error_px"],
            "attempts": history,
            "command": targets["center"],
            "readback": final["readbacks"]["center"],
            "residual_px": measured["center_error_px"],
            "dmd_center_xy": measured["dmd_center_sensor_xy"],
            "centroid_xy": measured["laser_center_sensor_xy"],
        }
        result["corner_counts"] = {s: targets[s] for s in reg.CORNERS}
        result["corner_readbacks"] = {s: final["readbacks"][s] for s in reg.CORNERS}
        result["registration"] = measured
    return result, targets


def _check_crop(bench, pre, cropped, fibre_needed, cam1_survey, targets, exposure_us, keep_frames):
    final = _sample_sites(bench, targets, exposure_us, need_spots=cropped is not None,
                          need_fibre=fibre_needed, keep_frames=keep_frames)
    result = {"rois": dict(bench.rois), "dock": final["dock"]}
    if fibre_needed:
        result["cam1_fibre_roi"] = imaging.fibre(
            final.pop("envelope"),
            bench.rois["cam1"],
            pre["cam1_fibre_roi"]["target_margin_px"],
            verify_only=True, survey_roi=cam1_survey,
        )
    if cropped is not None:
        # Check that the field and all observed spots still lie inside the applied crop.
        boxes = [
            cropped["bounds_sensor_xyxy"],
            *(s["spot_10pct_bbox_sensor_xyxy"] for s in final["sites"].values()),
        ]
        result["cam2_field_roi"] = {
            "field": cropped,
            "sites": final["sites"],
            "margin_ltrb_px": np.min(
                [imaging.margins(box, bench.rois["cam2"]) for box in boxes], axis=0
            ).tolist(),
        }
        margin = pre.get("cam2_field_roi", {}).get("target_margin_px", 8)
        tight = [
            side
            for side, measured in zip(imaging.SIDES, result["cam2_field_roi"]["margin_ltrb_px"])
            if measured < margin
        ]
        if tight:
            raise imaging.SurveyBoundary("Applied Cam2 crop misses the configured field/spot margin", tight)
    return result, final


def _science_profile(cfg):
    settings = cfg["camera_setting"]
    return {
        camera: {"exposure_us": row["cameraExposureTimeUs"], "gain": row["cameraGain"]}
        for camera in ("cam1", "cam2")
        for row in [camera_setting_for_alias(camera, settings, ("cam1", "cam2"))]
    }


def _exposures(nominal, preflight):
    return [
        nominal,
        *(us for us in preflight.get("saturation", {}).get("cam1_fallback_us", []) if us < nominal),
    ]


def _survey(bench, cfg, selected, survey, *, prior_geometry=None):
    pre = cfg["preflight"]
    nominal = pre["bench"]["laser_profile"]["cam1"]["exposure_us"]
    trials = _exposures(nominal, pre)
    if prior_geometry is not None:
        print(f"Rechecking geometry from {prior_geometry['dataset']} on the bench.", flush=True)
        rois = dict(prior_geometry["rois"])
        targets = {"center": prior_geometry["laser_center"]["command"], **prior_geometry["corner_counts"]}
        try:
            for cam, (x, y, w, h) in rois.items():
                if min(imaging.margins([x, y, x + w, y + h], survey[cam])) < 0:
                    raise ValueError(f"Previous {cam} crop extends beyond this survey")
            result, targets = _verify_geometry(bench, cfg, selected, nominal, survey, rois, targets, [], None)
            if result["laser_center"]["residual_px"] > pre["laser_center"]["aim_px"]:
                raise _CropDrift("Previous laser command misses the configured centre aim")
        except _DockIsolationError:
            raise
        except ValueError as exc:
            print(f"Previous geometry needs a fresh survey: {exc}", flush=True)
        else:
            result["geometry_seed_dataset"] = prior_geometry["dataset"]
            result["geometry_cam1_exposure_us"] = nominal
            return result, targets
    for exposure_us in trials:
        drift_retries = 0
        expansions = 0
        while True:
            try:
                result, targets = _geometry(bench, cfg, selected, exposure_us, survey)
                result["geometry_cam1_exposure_us"] = exposure_us
                return result, targets
            except _Cam1Clip:
                if exposure_us == trials[-1]:
                    raise
                break
            except _CropDrift:
                if drift_retries:
                    raise
                drift_retries += 1
                print("Centre moved on the final crop. Repeating the live registration.", flush=True)
            except imaging.SurveyBoundary as exc:
                if expansions == 3:
                    raise
                survey["cam2"] = imaging.expand_survey(
                    survey["cam2"], bench.windows["cam2"], exc.sides, to_limit=expansions >= 1
                )
                expansions += 1


def run_optical_preflight(bench, cfg, *, only=None, override_reason=None, prior_geometry=None):
    """Measure selected checks with the caller's locked, source-isolated bench."""
    selected = validate_optics(cfg, only, override_reason)
    pre = cfg["preflight"]
    survey = {cam: list(roi) for cam, roi in bench.rois.items()}
    if any(name != "saturation" for name in selected):
        result, targets = _survey(bench, cfg, selected, survey, prior_geometry=prior_geometry)
    else:
        bench.set_rois(bench.science_rois)
        result = {"rois": dict(bench.rois)}
        targets = {"center": dict(bench.center), **(_probe_counts(cfg) or {})}
    final_sample = result.pop("_laser_sample", None)
    result["checks"] = selected
    if "saturation" not in selected:
        return result

    policy = pre["saturation"]
    fibre = result.get("cam1_fibre_roi")
    profile = _science_profile(cfg)
    is_laser = actuator_mode(cfg) == "motor_raster"
    nominal = profile["cam1"]["exposure_us"]
    trials = _exposures(nominal, pre) if is_laser else [nominal]
    for exposure_us in trials:
        if (is_laser and final_sample is not None and final_sample["exposure_us"] == exposure_us
                and final_sample["rois"] == bench.rois):
            measurements = {
                name: _grade(lit, final_sample["dark"], bench.rois, fibre, policy)
                for name, lit in final_sample["frames"].items()
            }
            final_sample = None
        elif is_laser:
            sample = _sample_sites(
                bench,
                targets,
                exposure_us,
                need_spots=False,
                need_fibre=False,
                saturation=policy,
                fibre=fibre,
            )
            measurements = sample["saturation"]
        else:
            measurements = {
                name: _grade(lit, dark, bench.rois, fibre, policy) for name, dark, lit in bench.science_dmd()
            }
            if not measurements:
                raise ValueError("DMD saturation requires at least one science scene")
        failures = {
            (scene, camera): metrics
            for scene, cameras in measurements.items()
            for camera, metrics in cameras.items()
            if not metrics["passed"]
        }
        if failures:
            description = ", ".join(
                f"{scene}/{camera}: {row['clipped_pixels']} clipped px"
                for (scene, camera), row in failures.items()
            )
            if exposure_us != trials[-1] and all(camera == "cam1" for _, camera in failures):
                print(f"{description}. Checking a shorter configured Cam1 science exposure.", flush=True)
                continue
            if not override_reason:
                raise ValueError("Science exposure exceeds clipping limit: " + description)
            result["saturation_override"] = {
                "status": "OVERRIDDEN",
                "reason": override_reason,
                "failed": description,
            }
        result["saturation"] = measurements
        if is_laser:
            result["cam1_exposure_us"] = exposure_us
            profile["cam1"]["exposure_us"] = exposure_us
        result["saturation_profile"] = profile
        return result
