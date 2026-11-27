"""The V2 MIP operates only on accepted, indexed dataset frames."""
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np
from PIL import Image

from optidaq.after_collection import configured_actions, run_after_collection
from optidaq.analysis.cam2_mip import cam2_projection, write_cam2_mip


class Cam2MipTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.run = Path(scratch.name)
        folder = self.run / "cam2"
        folder.mkdir()
        frames = [np.array([[4095, 0], [13, 250]], dtype=np.uint16),
                  np.array([[4000, 0], [255, 23]], dtype=np.uint16)]
        self.db = sqlite3.connect(self.run / "dataset.db")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE run_info(key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE images(camera,frame_index,png_path,width,height,png_dtype);
        """)
        resolved = {"config": {"experiment_version": "2.0"}, "points_total": 2}
        self.db.executemany("INSERT INTO run_info VALUES(?,?)", [
            ("acquisition_complete", "true"), ("resolved_config_json", json.dumps(resolved))
        ])
        for index, frame in enumerate(frames):
            name = f"cam2/frame{index}.png"
            Image.fromarray(frame).save(self.run / name)
            self.db.execute("INSERT INTO images VALUES(?,?,?,?,?,?)", ("cam2", index, name, 2, 2, "uint16"))
        self.db.commit()

    def test_projects_every_indexed_frame_with_native_precision_and_ignores_unindexed_values(self):
        Image.fromarray(np.full((2, 2), 65000, dtype=np.uint16)).save(self.run / "cam2/orphan.png")
        peak, count = cam2_projection(self.run)
        self.assertEqual(count, 2)
        self.assertEqual(peak.dtype, np.uint16)
        np.testing.assert_equal(peak, [[4095, 0], [255, 250]])
        status, = run_after_collection(self.run, ["cam2_mip"], completed=True)
        self.assertEqual(status["status"], "success", status.get("error"))
        out = Path(status["path"])
        self.assertEqual(out.name, "Cam2 MIP.png")
        with Image.open(out) as png:
            png.verify()
        self.assertFalse((self.run / "cam2_mip").exists())

    def test_skips_incomplete_run_and_refuses_offline_replay(self):
        status, = run_after_collection(self.run, ["cam2_mip"], completed=False)
        self.assertEqual(status["status"], "skipped")
        self.db.execute("DELETE FROM run_info WHERE key='acquisition_complete'")
        self.db.commit()
        with self.assertRaisesRegex(ValueError, "completion record"):
            write_cam2_mip(self.run)
        self.assertFalse((self.run / "Cam2 MIP.png").exists())

    def test_dimension_error_preserves_previous_projection(self):
        target = self.run / "Cam2 MIP.png"
        target.write_bytes(b"previous preview")
        self.db.execute("UPDATE images SET width=3 WHERE frame_index=1")
        self.db.commit()
        status, = run_after_collection(self.run, ["cam2_mip"], completed=True)
        self.assertEqual(status["status"], "failed")
        self.assertEqual(target.read_bytes(), b"previous preview")

    def test_v1_config_does_not_accept_v2_action(self):
        with self.assertRaises(ValueError):
            configured_actions({"postprocess": {"actions": ["cam2_mip"]}})


if __name__ == "__main__":
    unittest.main()
