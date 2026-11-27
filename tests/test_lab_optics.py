"""Synthetic dual-camera bench with real field, spot, crop and motor map fits."""

from copy import deepcopy
import json
import unittest

import numpy as np

from optidaq.daq.lab_optics import run_optical_preflight
from optidaq.daq.lab_optics_registration import CORNERS


class OpticalBench:
    center = {"x": 4000, "y": 8000}
    field_exposure_us = 40000

    def __init__(self):
        self.windows = {"cam1": [0, 0, 512, 512], "cam2": [0, 0, 320, 320]}
        self.rois = deepcopy(self.windows)
        self.science_rois = deepcopy(self.windows)
        self.events = []
        self.bad_fibre = False
        self.clip_cam1 = False
        self.clip_above = None
        self.laser_exposures = []
        self.science_frames = 0
        self.bias = np.array([1, -2])

    def set_rois(self, rectangles):
        self.rois = deepcopy(rectangles)
        return deepcopy(self.rois)

    def validate_targets(self, targets):
        for counts in targets.values():
            assert 1000 < counts["x"] < 7000 and 4000 < counts["y"] < 12000

    def stack(self, camera, brightness):
        x, y, w, h = self.rois[camera]
        yy, xx = np.ogrid[y : y + h, x : x + w]
        data = np.broadcast_to(brightness(xx, yy), (h, w)).astype(np.uint16)
        return np.broadcast_to(data, (3, h, w))

    def dark(self):
        return {k: self.stack(k, lambda x, y: 5) for k in self.rois}

    def field(self):
        self.events.append("DMD")
        dark = self.dark()
        white = {
            **dark,
            "cam2": self.stack(
                "cam2",
                lambda x, y: 5 + 600 * ((x >= 68) & (x <= 252) & (y >= 68) & (y <= 252)),
            ),
        }
        return {
            "dark": dark,
            "white": white,
            "flat": {**dark, "cam2": self.stack("cam2", lambda x, y: 805)},
        }

    def laser_dark(self, cam1_exposure_us=None):
        self.events.append("dark")
        self.laser_exposures.append(cam1_exposure_us)
        return self.dark()

    def laser(self, label, counts):
        self.events.append("laser")
        actual = np.array([counts["x"], counts["y"]]) + self.bias
        # The encoder readback differs from the commanded position, and both axes
        # contribute to the image displacement.
        sx, sy = np.array([168.0, 151.0]) + np.array([[0.05, 0.001], [0.0005, 0.04]]) @ (
            actual - [4000, 8000]
        )
        spot = self.stack("cam2", lambda x, y: 5 + 800 * np.exp(-((x - sx) ** 2 + (y - sy) ** 2) / 55))
        cam1 = self.stack(
            "cam1",
            lambda x, y: 5 + 1000 * ((x - 255.0) ** 2 + (y - 255.0) ** 2 < 162**2),
        )
        if self.bad_fibre:
            cam1 = self.stack("cam1", lambda x, y: 5)
        if self.clip_cam1 or (self.clip_above and self.laser_exposures[-1] > self.clip_above):
            cam1 = cam1.copy()
            cam1[:, cam1.shape[1] // 2, cam1.shape[2] // 2] = 4095
        return {"cam1": cam1, "cam2": spot}, {"x": int(actual[0]), "y": int(actual[1])}

    def science_dmd(self):
        self.science_frames += 1
        dark = self.dark()
        lit = {k: self.stack(k, lambda x, y: 800) for k in self.rois}
        yield "actual-science-command", dark, lit


def config():
    targets = {
        k: {"x": 4000 + x, "y": 8000 + y}
        for k, (x, y) in zip(CORNERS, [(-1900, -2400), (1900, -2400), (1900, 2400), (-1900, 2400)])
    }
    return {
        "actuator": {"mode": "motor_raster"},
        "camera_setting": {
            "cam1": {"cameraExposureTimeUs": 12500, "cameraGain": 1},
            "cam2": {"cameraExposureTimeUs": 250, "cameraGain": 0},
        },
        "preflight": {
            "bench": {
                "laser_profile": {
                    "cam1": {"exposure_us": 12500, "gain": 1},
                    "cam2": {"exposure_us": 250, "gain": 0},
                }
            },
            "laser_center": {
                "aim_px": 4,
                "accept_limit_px": 14,
                "outward_margin_px": 5,
                "corner_tolerance_px": 4,
                "probe_counts": targets,
            },
            "cam2_field_roi": {"target_margin_px": 8},
            "cam1_fibre_roi": {"target_margin_px": 16},
            "saturation": {"max_clipped_nonhot_pixels": 0},
        },
    }


class TestOptics(unittest.TestCase):
    def test_standalone_center_measures_field_first_without_fibre_fit(self):
        bench = OpticalBench()
        bench.bad_fibre = True
        result = run_optical_preflight(bench, config(), only="laser_center")
        self.assertEqual(bench.events[0], "DMD")
        centre = result["laser_center"]
        self.assertGreater(centre["initial_error_px"], 4)
        self.assertLess(centre["residual_px"], 0.2)
        self.assertNotEqual(centre["readback"], centre["command"])
        self.assertEqual(result["checks"], ["laser_center"])
        self.assertLess(result["rois"]["cam2"][2], 320)
        self.assertEqual(bench.events.count("DMD"), 2)
        json.dumps(result, allow_nan=False)

    def test_full_preflight_applies_and_remeasures_native_crops(self):
        bench = OpticalBench()
        result = run_optical_preflight(bench, config())
        self.assertLess(result["rois"]["cam1"][2], 512)
        self.assertLess(result["rois"]["cam2"][2], 320)
        self.assertEqual(set(result["saturation"]), {"center", *CORNERS})
        self.assertGreater(min(result["cam1_fibre_roi"]["clearance_ltrb_px"]), 0)
        self.assertTrue(result["registration"]["passed"])
        self.assertEqual(bench.rois, result["rois"])
        json.dumps(result, allow_nan=False)

    def test_saturation_override_records_measured_failure(self):
        bench = OpticalBench()
        bench.clip_cam1 = True
        cfg = config()
        with self.assertRaisesRegex(ValueError, "clipping limit"):
            run_optical_preflight(bench, cfg, only="saturation")
        with self.assertRaisesRegex(ValueError, "override"):
            run_optical_preflight(
                bench,
                cfg,
                only="saturation",
                override_reason="operator accepts one clipped pixel",
            )
        cfg["preflight"]["saturation"]["allow_override"] = True
        result = run_optical_preflight(
            bench,
            cfg,
            only="saturation",
            override_reason="operator accepts one clipped pixel",
        )
        self.assertEqual(result["saturation_override"]["status"], "OVERRIDDEN")
        self.assertFalse(result["saturation"]["center"]["cam1"]["passed"])

    def test_dmd_saturation_only_uses_science_command(self):
        bench = OpticalBench()
        cfg = config()
        cfg["actuator"]["mode"] = "dmd"
        result = run_optical_preflight(bench, cfg, only="saturation")
        self.assertEqual(bench.events, [])
        self.assertEqual(bench.science_frames, 1)
        self.assertTrue(result["saturation"]["actual-science-command"]["cam2"]["passed"])

    def test_dmd_geometry_can_use_a_shorter_laser_exposure(self):
        bench = OpticalBench()
        bench.clip_above = 10000
        cfg = config()
        cfg["actuator"]["mode"] = "dmd"
        cfg["preflight"]["saturation"]["cam1_fallback_us"] = [6250]
        result = run_optical_preflight(bench, cfg, only="cam1_fibre_roi")
        self.assertEqual(result["geometry_cam1_exposure_us"], 6250)
        self.assertNotIn("cam1_exposure_us", result)
        self.assertEqual(bench.science_frames, 0)

    def test_laser_science_qualifies_requested_exposure_and_rejects_gain_mismatch(self):
        bench = OpticalBench()
        cfg = config()
        cfg["camera_setting"]["cam1"]["cameraExposureTimeUs"] = 20000
        cfg["actuator"]["mode"] = "motor_point_raster"
        result = run_optical_preflight(bench, cfg, only="saturation")
        self.assertEqual(bench.laser_exposures, [20000])
        self.assertEqual(result["saturation_profile"]["cam1"]["exposure_us"], 20000)
        cfg["camera_setting"]["cam1"]["cameraGain"] = 2
        with self.assertRaisesRegex(ValueError, "must match camera_setting"):
            run_optical_preflight(bench, cfg, only="saturation")
        self.assertEqual(bench.laser_exposures, [20000])
