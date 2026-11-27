"""Regression checks for grading saturation on the existing geometry exposures."""
from unittest.mock import patch

from optidaq.daq import lab_optics as optics
from test_lab_optics import OpticalBench, config


def test_final_geometry_and_dedicated_science_pass_grade_identically():
    bench = OpticalBench()
    cfg = config()
    with patch.object(optics, "_sample_sites", wraps=optics._sample_sites) as sample:
        result = optics.run_optical_preflight(bench, cfg)
    assert not any(call.kwargs.get("saturation") is not None for call in sample.call_args_list)
    assert "_laser_sample" not in result

    targets = {"center": result["laser_center"]["command"], **result["corner_counts"]}
    dedicated = optics._sample_sites(
        bench, targets, 12500, need_spots=False, need_fibre=False,
        saturation=cfg["preflight"]["saturation"], fibre=result["cam1_fibre_roi"],
    )
    assert result["saturation"] == dedicated["saturation"]
    assert result["saturation"]["center"]["cam1"]["signal_metric"] == "fibre_core_mean_dn"


def test_different_science_exposure_still_takes_its_own_five_sites():
    bench = OpticalBench()
    cfg = config()
    cfg["camera_setting"]["cam1"]["cameraExposureTimeUs"] = 20000
    with patch.object(optics, "_sample_sites", wraps=optics._sample_sites) as sample:
        result = optics.run_optical_preflight(bench, cfg)
    dedicated = [call.args[2] for call in sample.call_args_list if call.kwargs.get("saturation") is not None]
    assert dedicated == [20000]
    assert bench.laser_exposures[-1] == result["cam1_exposure_us"] == 20000


def test_different_roi_at_same_exposure_requires_fresh_frames():
    bench = OpticalBench()
    cfg = config()
    targets = {"center": bench.center, **cfg["preflight"]["laser_center"]["probe_counts"]}
    stale = {"exposure_us": 12500, "rois": {**bench.rois, "cam1": [8, 0, 504, 512]}}
    geometry = {"rois": bench.rois, "_laser_sample": stale}
    with patch.object(optics, "_survey", return_value=(geometry, targets)):
        result = optics.run_optical_preflight(bench, cfg)
    assert bench.events.count("laser") == 5
    assert set(result["saturation"]) == set(targets)


def test_clipped_final_frames_trigger_actual_shorter_exposure_trial():
    bench = OpticalBench()
    bench.clip_above = 10000
    cfg = config()
    del cfg["preflight"]["cam1_fibre_roi"]
    cfg["preflight"]["saturation"]["cam1_fallback_us"] = [6250]
    with patch.object(optics, "_sample_sites", wraps=optics._sample_sites) as sample:
        result = optics.run_optical_preflight(bench, cfg)
    dedicated = [call.args[2] for call in sample.call_args_list if call.kwargs.get("saturation") is not None]
    assert dedicated == [6250]
    assert bench.laser_exposures[-1] == result["cam1_exposure_us"] == 6250
    assert result["saturation"]["center"]["cam1"]["clipped_pixels"] == 0
