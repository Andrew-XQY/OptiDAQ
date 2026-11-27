"""Make one linear, native-count Cam2 maximum-intensity preview from a finalized dataset."""

from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image


def cam2_projection(run_dir: Path) -> tuple[np.ndarray, int]:
    """Read indexed PNGs, accumulating a pixelwise maximum in the stored bit depth."""
    run = Path(run_dir).resolve()
    db_path = run / "dataset.db"
    camera_dir = run / "cam2"
    if db_path.is_symlink() or camera_dir.is_symlink():
        raise ValueError("Expected a dataset with its own Cam2 directory and database")

    peak = None
    count = 0
    seen = set()
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        info = dict(db.execute(
            "SELECT key, value FROM run_info WHERE key IN ('resolved_config_json', 'acquisition_complete')"
        ))
        resolved = json.loads(info.get("resolved_config_json", "{}"))
        config = resolved.get("config", {})
        if config.get("experiment_version") == "2.0" and info.get("acquisition_complete") != "true":
            raise ValueError("The V2 dataset has no successful acquisition completion record")
        if "points_total" in resolved:
            minimum = resolved["points_total"] * config.get("scan", {}).get("frames_per_point", 1)
            indexed = db.execute("SELECT COUNT(*) FROM images WHERE camera='cam2'").fetchone()[0]
            if indexed < minimum:
                raise ValueError(f"Only {indexed} Cam2 frames were indexed, expected at least {minimum}")

        rows = db.execute(
            "SELECT frame_index, png_path, height, width, png_dtype FROM images "
            "WHERE camera='cam2' ORDER BY frame_index"
        )
        for index, name, height, width, dtype in rows:
            relative = Path(name)
            if (index != count or relative.parent != Path("cam2") or relative.suffix.lower() != ".png"
                    or relative in seen or (run / relative).is_symlink()):
                raise ValueError(f"Invalid Cam2 index or filename at frame {count}: {name}")
            seen.add(relative)
            with Image.open(run / relative) as image:
                if image.format != "PNG" or image.size != (width, height):
                    raise ValueError(f"Cam2 PNG format or dimensions disagree with the index: {name}")
                # Older Pillow releases decode a 16-bit PNG into a signed 32-bit array.
                if image.mode == "L":
                    stored = "uint8"
                elif image.mode in ("I", "I;16", "I;16B"):
                    stored = "uint16"
                else:
                    raise ValueError(f"Cam2 MIP requires grayscale PNGs, found {image.mode} in {name}")
                if dtype != stored:
                    raise ValueError(f"Cam2 PNG bit depth disagrees with the index: {name}")
                pixels = np.asarray(image, dtype=stored)
                if peak is None:
                    peak = pixels.copy()
                elif pixels.shape != peak.shape or pixels.dtype != peak.dtype:
                    raise ValueError(f"Cam2 dimensions or bit depth changed at frame {index}")
                else:
                    np.maximum(peak, pixels, out=peak)
            count += 1

    if peak is None:
        raise ValueError("The dataset contains no indexed Cam2 images")
    return peak, count


def write_cam2_mip(run_dir: Path) -> Path:
    """Render the projection atomically so a failed replay preserves the previous preview."""
    from matplotlib.figure import Figure

    run = Path(run_dir).resolve()
    peak, count = cam2_projection(run)
    figure = Figure(figsize=(8, 6), tight_layout=True)
    axes = figure.subplots()
    artist = axes.imshow(peak, origin="upper", interpolation="nearest", cmap="viridis",
                         vmin=0, vmax=max(int(peak.max()), 1))
    axes.set(xlabel="Cam2 ROI x (pixels)", ylabel="Cam2 ROI y (pixels)",
             title=f"{run.name} · Cam2 maximum intensity\n{count:,} indexed frames")
    figure.colorbar(artist, ax=axes, label="Stored pixel value (DN)")
    target = run / "Cam2 MIP.png"
    with NamedTemporaryFile(dir=run, prefix=".cam2-mip-", delete=False) as staged:
        path = Path(staged.name)
        try:
            figure.savefig(staged, format="png", dpi=180)
            staged.close()
            path.replace(target)
        finally:
            path.unlink(missing_ok=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Directory containing the finalized dataset.db")
    print(write_cam2_mip(parser.parse_args().run_dir))
