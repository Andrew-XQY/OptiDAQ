"""Measure preflight visits and crop retries through the same entry point as a run."""

from copy import deepcopy

import pytest

from optidaq.daq.lab_optics import run_optical_preflight
from optidaq.daq.lab_optics_registration import CORNERS
from test_lab_optics import OpticalBench, config


SITES = ["center", *CORNERS]


class RecordingBench(OpticalBench):
    def __init__(self, fibre_x=None):
        super().__init__()
        self.crops = []
        self.visits = []
        self.fibre_x = fibre_x

    def laser(self, label, counts):
        if label == "center":
            self.crops.append(deepcopy(self.rois))
        self.visits.append(label)
        frames, actual = super().laser(label, counts)
        if self.fibre_x:
            cx = self.fibre_x(self, label, counts)
            intensity = 700 + 10 * len(self.crops)  # Distinguish successive sets of frames.
            frames["cam1"] = self.stack(
                "cam1", lambda x, y: 5 + intensity * ((x - cx)**2 + (y - 255)**2 < 162**2)
            )
        return frames, actual


@pytest.fixture(scope="module")
def cold_run():
    bench = RecordingBench()
    return bench, run_optical_preflight(bench, config())


def test_cold_survey_corrects_once_then_grades_final_visits(cold_run):
    bench, result = cold_run
    assert bench.crops == [bench.windows, bench.windows, result["rois"]]
    assert bench.visits == SITES * 3
    assert bench.events.count("dark") == 2
    assert bench.events.count("DMD") == 2
    assert len(result["laser_center"]["attempts"]) == 1
    assert result["registration"]["passed"]
    assert set(result["saturation"]) == set(SITES)


def test_next_dmd_dataset_remeasures_prior_geometry_in_one_pass(cold_run):
    _, cold = cold_run
    seed = dict(cold, dataset="laser-raster")
    cfg = config()
    cfg["actuator"]["mode"] = "dmd"
    bench = RecordingBench()
    result = run_optical_preflight(bench, cfg, prior_geometry=seed)
    assert bench.crops == [cold["rois"]]
    assert bench.visits == SITES
    assert bench.events.count("DMD") == 1
    assert result["geometry_seed_dataset"] == "laser-raster"
    assert result["registration"]["passed"]
    assert bench.science_frames == 1
    assert result["saturation"]["actual-science-command"]["cam2"]["passed"]


def test_warm_center_missing_aim_repeats_wide_survey(cold_run):
    _, cold = cold_run
    seed = dict(deepcopy(cold), dataset="laser-raster")
    seed["laser_center"]["command"]["x"] += 130  # 6.5 pixels, between aim and acceptance.
    bench = RecordingBench()
    result = run_optical_preflight(bench, config(), prior_geometry=seed)
    assert bench.crops == [cold["rois"], bench.windows, bench.windows, result["rois"]]
    assert bench.visits == SITES * 4
    assert "geometry_seed_dataset" not in result
    assert result["laser_center"]["command"] == cold["laser_center"]["command"]
    assert result["registration"]["passed"]


def test_warm_dock_isolation_failure_stops_before_other_sites(cold_run, monkeypatch):
    _, cold = cold_run
    bench = RecordingBench()
    monkeypatch.setattr("optidaq.daq.lab_optics.imaging.parked_laser",
                        lambda *args: {"passed": False})
    with pytest.raises(ValueError, match="dock isolation"):
        run_optical_preflight(bench, config(), prior_geometry=dict(cold, dataset="laser-raster"))
    assert bench.visits == ["center"]


def test_tight_actual_cam1_crop_reacquires_sites_without_repeating_dmd_field():
    def fibre_x(bench, label, counts):
        return 255 if bench.rois["cam1"] == bench.windows["cam1"] else 265

    bench = RecordingBench(fibre_x)
    result = run_optical_preflight(bench, config())
    first, repaired = bench.crops[-2:]
    x, y, width, height = first["cam1"]
    assert repaired["cam1"] == [x, y, width + 8, height]
    assert repaired["cam2"] == first["cam2"]
    assert result["rois"] == repaired
    assert min(result["cam1_fibre_roi"]["clearance_ltrb_px"]) >= 16
    assert bench.visits == SITES * 4
    assert bench.events.count("DMD") == 2
    for site in SITES:
        assert result["saturation"][site]["cam1"]["signal_dn"] == pytest.approx([740] * 3)


def test_initial_cam1_crop_uses_fibre_at_corrected_motor_sites():
    cfg = config()
    seeds = {"center": OpticalBench.center, **cfg["preflight"]["laser_center"]["probe_counts"]}

    def fibre_x(bench, label, counts):
        return 255 if counts == seeds[label] else 279

    bench = RecordingBench(fibre_x)
    result = run_optical_preflight(bench, cfg)
    assert bench.visits == SITES * 3
    assert bench.crops == [bench.windows, bench.windows, result["rois"]]
    assert result["cam1_fibre_roi"]["center_sensor_xy"][0] == pytest.approx(279, abs=1)
    assert min(result["cam1_fibre_roi"]["clearance_ltrb_px"]) >= 16
