"""End-to-end V2 orchestration with simulated hardware and real dataset publication."""
from contextlib import closing, contextmanager, nullcontext
from copy import deepcopy
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from optidaq.analysis.cam2_mip import cam2_projection, write_cam2_mip
from optidaq.daq.contracts import Frame
from optidaq.daq.run_store import build_raw_spec, write_resolved_config
from optidaq.daq.save_backends import make_save_backend
from optidaq.data.scientific_png_export import finalize_png_dataset

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("experiment_lab_v2", ROOT / "experiments/experiment_lab_v2.py")
v2 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(v2)


def acquire_images(cfg, path, lifecycle, bench):
    """Replace the camera controller only; write and finalize real 16-bit camera frames."""
    work = Path(cfg["run"]["data_root"]) / cfg["run"]["runs_subdir"] / "run"
    work.mkdir()
    count = cfg["dmd"]["count"] if cfg["actuator"]["mode"] == "dmd" else cfg["scan"]["nx"] * cfg["scan"]["ny"]
    cameras = {c: {"shape": [8, 8], "dtype": "int16", "payload_nbytes": 128} for c in cfg["cameras"]}
    write_resolved_config(work, {"config": cfg, "lifecycle": lifecycle, "cameras": cameras, "points_total": count})
    for camera in cameras:
        spec = build_raw_spec(file_prefix=camera, payload_nbytes=128, segment_max_bytes=4096)
        backend = make_save_backend(camera, work, spec, image_shape=(8, 8), image_dtype="int16", config=cfg)
        backend.open()
        try:
            for i in range(count):
                stamp = 1_800_000_000_000_000_000 + i * 1_000_000_000
                pixels = np.full((8, 8), 1000 + i, dtype=np.int16)
                backend.save(Frame(camera, i, stamp, pixels.tobytes(), pulse_id=i + 1))
        finally:
            backend.close()
    if cfg["actuator"]["mode"] == "dmd":
        patterns = work / "dmd_patterns"
        patterns.mkdir()
        Image.new("L", (8, 8), 127).save(patterns / "000000.png")
    finalize_png_dataset(work)
    return work


class LabV2Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.recipe = json.loads((ROOT / "configs/experiment_lab_v2.example.json").read_text())
        self.recipe["run"]["data_root"] = str(self.root)
        self.recipe["run"]["runs_subdir"] = "published"
        self.path = self.root / "experiment.json"
        self.path.write_text(json.dumps(self.recipe))
        self.seed = deepcopy(self.recipe["motors"]["reference_counters"])
        self.command = {"x": self.seed["x"] + 15, "y": self.seed["y"] - 8}
        self.actual = {"x": self.command["x"] - 1, "y": self.command["y"]}
        self.rois = {"cam1": [16, 24, 8, 8], "cam2": [32, 40, 8, 8]}
        self.cameras = {cam: {"roi_xywh": box, "gain": 1, "exposure_us": 6250} for cam, box in self.rois.items()}
        self.cleanup = {"park_readback": self.recipe["preflight"]["bench"]["park_counts"], "errors": []}
        self.failing_cleanup = False
        self.window = [0, 0, 1920, 1200]

        @contextmanager
        def bench(cfg, *, confirmed):
            device = Mock(
                report={"cleanup": {}}, cameras={cam: cfg["camera_setting"][cam]["device"] for cam in cfg["cameras"]},
                rois={cam: self.window[:] for cam in cfg["cameras"]}, original={},
                original_geom={cam: {"window": self.window[:]} for cam in cfg["cameras"]},
            )
            device.prepare_acquisition.return_value = {"cameras": self.cameras, "motor_counts": self.actual}
            device.readback.return_value = {"cameras": self.cameras, "motor_counts": {"x": 100, "y": 200}}
            try:
                yield device
            finally:
                device.report["cleanup"] = deepcopy(self.cleanup)
                if self.failing_cleanup:
                    device.report["cleanup"]["errors"] = ["camera restore failed"]
                    raise RuntimeError("camera restore failed")

        self.lock = self.patched("bench_lock", return_value=nullcontext())
        self.bench = self.patched("open_bench", side_effect=bench)
        self.qualify = self.patched("run_optical_preflight", return_value={
            "rois": self.rois, "cam1_exposure_us": 6250,
            "registration": {"passed": True}, "cam1_fibre_roi": {"passed": True}, "cam2_field_roi": {},
            "laser_center": {"seed_counts": self.seed, "command": self.command, "readback": self.actual,
                             "initial_error_px": 15, "residual_px": 1},
            "corner_counts": self.recipe["preflight"]["laser_center"]["probe_counts"],
        })
        self.acquire = self.patched("acquire", side_effect=acquire_images)

    def patched(self, name, **kwargs):
        patcher = patch.object(v2, name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def test_two_datasets_publish_cleanly_after_one_confirmation(self):
        fresh = deepcopy(self.qualify.return_value)
        fresh["laser_center"]["residual_px"] = 2.5
        self.qualify.side_effect = [self.qualify.return_value, fresh]
        output = v2.run(self.recipe, self.path)
        self.lock.assert_called_once_with(self.recipe)
        self.assertEqual([call.kwargs["confirmed"] for call in self.bench.call_args_list], [False, True])
        names = [d["name"] for d in self.recipe["datasets"]]
        first, second = self.qualify.call_args_list
        self.assertNotIn("prior_geometry", first.kwargs)
        self.assertEqual(second.kwargs["prior_geometry"], {
            "dataset": names[0], "rois": self.rois, "laser_center": {"command": self.command},
            "corner_counts": self.recipe["preflight"]["laser_center"]["probe_counts"],
        })
        self.assertEqual([call.args[0]["run"]["name"] for call in self.acquire.call_args_list], names)
        self.assertEqual(self.recipe, json.loads(self.path.read_text()))
        self.assertEqual({p.name for p in output.iterdir()}, set(names))
        for name in names:
            with self.subTest(dataset=name):
                folder = output / name
                self.assertEqual({p.name for p in folder.iterdir()}, {"cam1", "cam2", "dataset.db", "Cam2 MIP.png"})
                session = self.root / "sessions" / output.name / name
                self.assertTrue((session / "cam2.sync.jsonl").is_file())
                receipt = json.loads((session / "preflight.json").read_text())
                self.assertEqual(receipt["cleanup"], self.cleanup)
                with closing(sqlite3.connect(folder / "dataset.db")) as db:
                    info = dict(db.execute("SELECT key, value FROM run_info"))
                    self.assertEqual(info["acquisition_complete"], "true")
                    self.assertEqual(json.loads(info["bench_cleanup"]), self.cleanup)
                    self.assertEqual(json.loads(info["acquisition_end_readback"])["motor_counts"], {"x": 100, "y": 200})
                    self.assertEqual(info["run_dir_path"], str(folder))
                    resolved = json.loads(info["resolved_config_json"])
                    record = resolved["lifecycle"]
                    self.assertEqual(record["requested_config"], self.recipe)
                    self.assertEqual(record["preflight"]["laser_center"]["readback"], self.actual)
                    self.assertEqual(record["preflight"]["laser_center"]["residual_px"], 1 if name == names[0] else 2.5)
                    self.assertEqual(record["acquisition_readback"]["cameras"], self.cameras)
                    effective = resolved["config"]
                    self.assertEqual(effective["motors"]["reference_counters"], self.command)
                    self.assertEqual(effective["camera_setting"]["cam1"]["cameraExposureTimeUs"], 6250)
                    self.assertEqual(effective["camera_setting"]["cam2"]["roi"],
                                     {"offsetX": 36, "offsetY": 44, "width": 8, "height": 8})
                    if effective["actuator"]["mode"] == "dmd":
                        pattern, = db.execute("SELECT png FROM dmd_patterns").fetchone()
                        with Image.open(BytesIO(pattern)) as image:
                            self.assertEqual(image.getextrema(), (127, 127))
                    else:
                        self.assertEqual(effective["scan"]["registered_corners"], record["preflight"]["corner_counts"])
                peak, count = cam2_projection(folder)
                self.assertEqual(count, resolved["points_total"])
                np.testing.assert_array_equal(peak, np.full((8, 8), 1000 + count - 1, dtype=np.uint16))
                with Image.open(folder / "Cam2 MIP.png") as image:
                    image.verify()

    def test_ineligible_previous_stage_starts_a_fresh_survey(self):
        self.acquire.side_effect = None
        self.patched("publish_dataset")
        self.patched("run_after_collection", return_value=[])
        for change in ("sensor window", "geometry policy", "incomplete geometry", "saturation override"):
            with self.subTest(change=change):
                recipe = deepcopy(self.recipe)
                first = deepcopy(self.qualify.return_value)
                if change == "geometry policy":
                    recipe["datasets"][1]["preflight"]["cam1_fibre_roi"] = {"target_margin_px": 24}
                elif change == "incomplete geometry":
                    del first["cam1_fibre_roi"]
                elif change == "saturation override":
                    first["saturation_override"] = {"reason": "accepted clipping"}

                def measure(bench, cfg, **kwargs):
                    if cfg["run"]["name"] == recipe["datasets"][0]["name"]:
                        if change == "sensor window":
                            self.window[2] -= 8
                        return first
                    return self.qualify.return_value

                self.qualify.side_effect = measure
                self.qualify.reset_mock()
                v2.run(recipe, self.path)
                self.assertTrue(all("prior_geometry" not in call.kwargs for call in self.qualify.call_args_list))

    def test_warm_start_cannot_skip_over_an_overridden_stage(self):
        self.acquire.side_effect = None
        self.patched("publish_dataset")
        self.patched("run_after_collection", return_value=[])
        self.recipe["datasets"].append({**self.recipe["datasets"][1], "name": "DMD-repeat"})
        good = self.qualify.return_value
        self.qualify.side_effect = [good, {**good, "saturation_override": {"reason": "accepted clipping"}}, good]
        v2.run(self.recipe, self.path)
        first, second, third = self.qualify.call_args_list
        self.assertNotIn("prior_geometry", first.kwargs)
        self.assertEqual(second.kwargs["prior_geometry"]["dataset"], self.recipe["datasets"][0]["name"])
        self.assertNotIn("prior_geometry", third.kwargs)

    def test_standalone_check_releases_bench_without_acquisition(self):
        name = self.recipe["datasets"][0]["name"]
        session = v2.run(self.recipe, self.path, dataset=name, only="laser_center")
        self.assertEqual(self.qualify.call_args.kwargs["only"], "laser_center")
        self.acquire.assert_not_called()
        receipt = json.loads((session / name / "preflight.json").read_text())
        self.assertEqual(receipt["preflight"]["laser_center"]["command"], self.command)
        self.assertEqual(receipt["cleanup"], self.cleanup)
        self.assertFalse(list(self.root.rglob("dataset.db")))
        self.assertFalse(list(self.root.rglob("Cam2 MIP.png")))

    def test_invalid_publication_path_or_dmd_exposure_guard_fails_offline(self):
        for folder in ("../outside", "/absolute", "sessions"):
            recipe = deepcopy(self.recipe)
            recipe["run"]["runs_subdir"] = folder
            with self.subTest(folder=folder), self.assertRaisesRegex(ValueError, "runs_subdir"):
                v2.run(recipe, self.path)
        self.recipe["datasets"][1]["capture"]["guard_s"] = 0.1
        with self.assertRaisesRegex(ValueError, "longest requested exposure"):
            v2.run(self.recipe, self.path)
        self.bench.assert_not_called()

    def test_cleanup_failure_preserves_work_without_publishing(self):
        self.failing_cleanup = True
        name = self.recipe["datasets"][0]["name"]
        with self.assertRaisesRegex(RuntimeError, "camera restore failed"):
            v2.run(self.recipe, self.path, dataset=name)
        self.assertFalse(list((self.root / "published").rglob("dataset.db")))
        self.assertFalse(list(self.root.rglob("Cam2 MIP.png")))
        working, = (self.root / "sessions").rglob("dataset.db")
        with closing(sqlite3.connect(working)) as db:
            self.assertNotIn(("true",), db.execute("SELECT value FROM run_info WHERE key='acquisition_complete'"))
        receipt_path, = (self.root / "sessions").rglob("preflight.json")
        receipt = json.loads(receipt_path.read_text())
        self.assertEqual(receipt["cleanup"]["errors"], ["camera restore failed"])
        self.assertIn("camera restore failed", receipt["error"])

    def test_acquisition_failure_skips_remaining_datasets_and_still_restores_bench(self):
        self.acquire.side_effect = RuntimeError("writer stopped")
        with self.assertRaisesRegex(RuntimeError, "writer stopped"):
            v2.run(self.recipe, self.path)
        self.assertEqual(self.bench.call_count, 1)
        self.assertFalse(list(self.root.rglob("Cam2 MIP.png")))
        self.assertFalse(list((self.root / "published").rglob("dataset.db")))
        path, = (self.root / "sessions").rglob("preflight.json")
        self.assertEqual(json.loads(path.read_text())["cleanup"], self.cleanup)

    def test_failed_mip_can_be_replayed_without_reacquiring(self):
        name = self.recipe["datasets"][0]["name"]
        with patch("optidaq.analysis.cam2_mip.write_cam2_mip", side_effect=OSError("cannot write preview")):
            with self.assertRaisesRegex(RuntimeError, "cannot write preview"):
                v2.run(self.recipe, self.path, dataset=name)
        db_path, = (self.root / "published").rglob("dataset.db")
        dataset = db_path.parent
        self.assertFalse((dataset / "Cam2 MIP.png").exists())
        with Image.open(write_cam2_mip(dataset)) as image:
            image.verify()
        self.assertEqual(self.acquire.call_count, 1)


if __name__ == "__main__":
    unittest.main()
