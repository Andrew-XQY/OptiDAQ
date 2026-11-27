"""Run an optical experiment or one preflight check from a V2 JSON recipe."""
from __future__ import annotations

import argparse
from contextlib import closing
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
import sys
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from optidaq.actuators.dmd_pattern_scan import validate_dmd_config
from optidaq.after_collection import run_after_collection
from optidaq.daq.lab_bench import bench_lock, open_bench, validate_bench
from optidaq.daq.lab_config import actuator_mode
from optidaq.daq.lab_motor_run import run_paired_lab, validate_motor_lab_config, validate_paired_lab_config
from optidaq.daq.lab_optics import CHECKS, run_optical_preflight, validate_optics

DEFAULT_CONFIG = ROOT / "configs/experiment_lab_v2.json"


def merge_settings(base, overrides):
    """Overlay dataset settings without changing the authored recipe."""
    result = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_settings(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def dataset_plans(recipe):
    if recipe.get("experiment_version") != "2.0":
        raise ValueError("experiment_version must be '2.0'")
    subdir = Path(recipe["run"]["runs_subdir"])
    if not subdir.parts or subdir.is_absolute() or ".." in subdir.parts or subdir.parts[0] == "sessions":
        raise ValueError("run.runs_subdir must be a relative dataset directory outside sessions")
    if not isinstance(recipe["cameras"], list) or sorted(recipe["cameras"]) != ["cam1", "cam2"]:
        raise ValueError("The V2 optical bench requires cam1 and cam2")
    base = {key: value for key, value in recipe.items() if key != "datasets"}
    entries = recipe.get("datasets", [{"name": base["run"]["name"]}])
    if not isinstance(entries, list) or not entries:
        raise ValueError("datasets must be a nonempty ordered list")
    plans = {}
    for entry in entries:
        if not isinstance(entry, dict) or "name" not in entry:
            raise ValueError("Each dataset requires a name")
        name = entry["name"]
        if not isinstance(name, str) or not name.strip() or name.startswith(".") or Path(name).name != name or name in plans:
            raise ValueError(f"Invalid or duplicate dataset name: {name!r}")
        allowed = {"name", "actuator", "scan", "dmd", "camera_setting", "capture", "output", "postprocess", "preflight"}
        if set(entry) - allowed:
            raise ValueError(f"{name}: unknown dataset override {set(entry) - allowed}")
        cfg = merge_settings(base, {k: v for k, v in entry.items() if k != "name"})
        if cfg["preflight"]["bench"] != base["preflight"]["bench"]:
            raise ValueError("All datasets in an experiment share the same bench")
        if any(cfg["camera_setting"][c]["device"] != base["camera_setting"][c]["device"] for c in cfg["cameras"]):
            raise ValueError("All datasets in an experiment share the same cameras")
        if cfg["dmd"]["device"] != base["dmd"]["device"]:
            raise ValueError("All datasets in an experiment share the same DMD")
        actions = cfg.get("postprocess", {}).get("actions", [])
        if actions not in ([], ["cam2_mip"]):
            raise ValueError(f"{name}: V2 postprocess.actions supports cam2_mip")
        if cfg.get("postprocess", {}).get("cam2_mip", {}).get("frames", "all_indexed") != "all_indexed":
            raise ValueError("cam2_mip.frames must be all_indexed")
        cfg["run"]["name"] = name
        # The V2 runner dispatches its actions after dataset publication.
        cfg.setdefault("postprocess", {})["actions"] = []
        mode = actuator_mode(cfg)
        if mode not in ("motor_raster", "dmd"):
            raise ValueError("V2 optical stages support motor_raster or dmd")
        cfg["actuator"] = dict(cfg["actuator"]) if isinstance(cfg.get("actuator"), dict) else {}
        cfg["actuator"]["mode"] = mode
        if "registered_corners" in cfg["scan"]:
            raise ValueError("The live laser_center check supplies scan.registered_corners")
        if mode == "motor_raster" and (
            cfg["scan"].get("field") != "registered_dmd" or "laser_center" not in cfg["preflight"]
        ):
            raise ValueError("A V2 laser raster requires scan.field=registered_dmd and preflight.laser_center")
        if mode == "dmd" and "field" in cfg["scan"]:
            raise ValueError("scan.field applies only to the laser raster")
        if mode == "motor_raster":
            validate_motor_lab_config(cfg)
        else:
            validate_paired_lab_config(cfg)
            validate_dmd_config(cfg["dmd"])
        settings = [cfg["camera_setting"][cam] for cam in cfg["cameras"]]
        if any([row.get("cameraBinningHor"), row.get("cameraBinningVer")] != [1, 1] for row in settings):
            raise ValueError("Optical calibration requires native 1×1 camera settings")
        validate_bench(cfg)
        exposures = [row["cameraExposureTimeUs"] for row in settings]
        if any(type(us) not in (int, float) or not math.isfinite(us) or us <= 0 for us in exposures):
            raise ValueError(f"{name}: cameraExposureTimeUs must be finite and positive")
        if cfg["capture"]["guard_s"] < max(exposures) / 1e6:
            raise ValueError(f"{name}: capture.guard_s must cover the longest requested exposure")
        if mode == "dmd" and any(us % cfg["dmd"]["device"]["picture_time_us"] for us in exposures):
            raise ValueError(f"{name}: camera exposure must span whole DMD picture periods")
        validate_optics(cfg)
        plans[name] = (cfg, actions)
    return plans


def resolved_settings(cfg, receipt):
    effective = deepcopy(cfg)
    for cam, (left, top, width, height) in receipt["rois"].items():
        # The OptiDAQ JSON adapter takes centre offsets; Cam2 measurements use sensor xywh.
        effective["camera_setting"][cam].update(roi_enabled=True, roi=dict(
            offsetX=left + width // 2, offsetY=top + height // 2, width=width, height=height))
    if "cam1_exposure_us" in receipt:
        effective["camera_setting"]["cam1"]["cameraExposureTimeUs"] = receipt["cam1_exposure_us"]
    if "laser_center" in receipt:
        effective["motors"]["reference_counters"] = dict(receipt["laser_center"]["command"])
    if effective["scan"].get("field") == "registered_dmd":
        effective["scan"]["registered_corners"] = receipt["corner_counts"]
    return effective


def save_receipt(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def publish_dataset(work, destination, session, record):
    """Publish camera directories and the finalized DB together; keep operations in the session."""
    db_path = work / "dataset.db"
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=rw", uri=True)) as db, db:
        db.executemany("INSERT OR REPLACE INTO run_info(key,value) VALUES(?,?)", [
            ("acquisition_complete", "true"),
            ("run_dir_name", destination.name), ("run_dir_path", str(destination)),
            ("acquisition_end_readback", json.dumps(record["acquisition_end_readback"])),
            ("bench_cleanup", json.dumps(record["cleanup"])),
        ])
        patterns = work / "dmd_patterns"
        if patterns.is_dir():
            db.execute("CREATE TABLE IF NOT EXISTS dmd_patterns(path TEXT PRIMARY KEY, png BLOB NOT NULL)")
            db.executemany("INSERT INTO dmd_patterns VALUES(?,?)", (
                (str(p.relative_to(work)), p.read_bytes()) for p in sorted(patterns.glob("*.png"))))
    # The V1 writer places its journals next to the image directories. Retain them in the session.
    for item in work.iterdir():
        if item.name not in ("cam1", "cam2", "dataset.db"):
            item.rename(session / item.name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    work.rename(destination)


def acquire(cfg, path, lifecycle, bench):
    projector = bench.projector_device() if actuator_mode(cfg) == "dmd" else None
    return run_paired_lab(cfg, path, lifecycle=lifecycle, projector=projector)


def _geometry_settings(cfg, bench):
    """Identify compatible survey settings at bench entry, before either ROI changes."""
    pre = cfg["preflight"]
    cameras = {
        cam: {k: v for k, v in cfg["camera_setting"][cam].items() if k not in ("cameraExposureTimeUs", "cameraGain")}
        for cam in cfg["cameras"]
    }
    return deepcopy((
        {key: value for key, value in pre.items() if key not in ("saturation", "_comment")},
        pre.get("saturation", {}).get("cam1_fallback_us", []),
        cfg["motors"], cfg["dmd"]["device"], cameras, bench.cameras,
        bench.original_geom, bench.original, bench.rois,
    ))


def run(recipe, path, *, dataset=None, only=None, override_reason=None):
    plans = dataset_plans(recipe)
    if dataset is not None:
        if dataset not in plans:
            raise ValueError(f"Unknown dataset {dataset!r}")
        plans = {dataset: plans[dataset]}
    if only is not None and len(plans) != 1:
        raise ValueError("Select --dataset for a standalone check in a multi-dataset recipe")
    selected = None if only in (None, "all") else only
    for cfg, _ in plans.values():
        validate_optics(cfg, selected, override_reason)
    data_root = Path(recipe["run"]["data_root"]).resolve()
    sessions = data_root / "sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("v2-%Y%m%dT%H%M%SZ-")
    batch = Path(mkdtemp(prefix=stamp, dir=sessions))
    output = data_root / recipe["run"]["runs_subdir"] / batch.name
    if only is None:
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.parent.stat().st_dev != batch.stat().st_dev:
            raise ValueError("The session and published datasets must share a filesystem for atomic publication")
    print(f"Session: {batch}", flush=True)
    post_errors = []
    with bench_lock(recipe) as stopped_displays:
        confirmed = False
        previous = None
        for name, (cfg, actions) in plans.items():
            session = batch / name
            session.mkdir()
            receipt_path = session / "preflight.json"
            record = {"experiment_version": "2.0", "dataset": name, "requested_config": recipe}
            if stopped_displays:
                record["manual_dmd_pids_stopped_at_batch_start"] = stopped_displays
            bench = None
            try:
                with open_bench(cfg, confirmed=confirmed) as bench:
                    confirmed = True
                    settings = _geometry_settings(cfg, bench)
                    warm = {"prior_geometry": previous[1]} if previous and previous[0] == settings else {}
                    checks = run_optical_preflight(bench, cfg, only=selected, override_reason=override_reason, **warm)
                    outcome = "OVERRIDDEN" if checks.get("saturation_override") else "PASS"
                    record.update(preflight=checks, preflight_status=outcome, status=outcome)
                    save_receipt(receipt_path, record)
                    print(f"{name} {record['status']}: {receipt_path}", flush=True)
                    if "laser_center" in checks:
                        center = checks["laser_center"]
                        print(f"Centre {center['seed_counts']} -> {center['command']}; readback {center['readback']}; "
                              f"Cam2 error {center['initial_error_px']:.2f} -> {center['residual_px']:.2f} px", flush=True)
                    if only is None:
                        effective = resolved_settings(cfg, checks)
                        # Keep the paired writer's journals with the session until it finalizes the DB.
                        effective["run"].update(data_root=str(session), runs_subdir="work")
                        effective.setdefault("writer", {})["configure_cameras"] = False
                        effective["motors"]["return_to_start"] = False
                        (session / "work").mkdir()
                        record["acquisition_readback"] = bench.prepare_acquisition(actuator_mode(effective), effective)
                        for camera, actual in record["acquisition_readback"]["cameras"].items():
                            print(f"{camera}: sensor ROI {actual['roi_xywh']}, "
                                  f"{actual['exposure_us']} µs, gain {actual['gain']}", flush=True)
                        save_receipt(receipt_path, record)
                        work = acquire(effective, path, record, bench)
                        end = bench.readback()
                        record["acquisition_end_readback"] = {key: end[key] for key in ("cameras", "motor_counts")}
                        if end["cameras"] != record["acquisition_readback"]["cameras"]:
                            raise RuntimeError("Camera settings changed during acquisition")
                        record["acquisition_status"] = "complete"
            except BaseException as exc:
                record["error"] = str(exc) or type(exc).__name__
                record["status"] = "HOLD"
                raise
            finally:
                if bench is not None:
                    record["cleanup"] = bench.report.get("cleanup", {})
                    record["bench"] = {key: value for key, value in bench.report.items() if key != "cleanup"}
                save_receipt(receipt_path, record)
            if only is None:
                final = output / name
                try:
                    publish_dataset(work, final, session, record)
                except Exception as exc:
                    record.update(status="HOLD", error=f"Dataset publication failed: {exc}")
                    save_receipt(receipt_path, record)
                    raise
                print(f"Dataset: {final}", flush=True)
                record["postprocess"] = run_after_collection(final, actions, completed=True)
                save_receipt(receipt_path, record)
                for result in record["postprocess"]:
                    if result["status"] != "success":
                        post_errors.append(f"{name}: {result.get('error')}")
                previous = None
                if (outcome == "PASS" and checks.get("registration", {}).get("passed")
                        and checks.get("cam1_fibre_roi", {}).get("passed") and "cam2_field_roi" in checks
                        and all(item["status"] == "success" for item in record["postprocess"])):
                    previous = settings, deepcopy({
                        "dataset": name, "rois": checks["rois"], "corner_counts": checks["corner_counts"],
                        "laser_center": {"command": checks["laser_center"]["command"]},
                    })
    if post_errors:
        raise RuntimeError("Acquisition complete; postprocessing failed: " + ", ".join(post_errors))
    return batch if only is not None else output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dataset", help="Run only this named dataset")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight-only", nargs="?", const="all", choices=("all", *CHECKS),
                      help="Measure the selected check, park and restore the bench, then exit")
    mode.add_argument("--check-config", action="store_true", help="Validate configuration offline")
    parser.add_argument("--override-saturation", metavar="REASON",
                        help="Accept measured clipping when permitted by the recipe; records the reason")
    args = parser.parse_args()
    try:
        recipe = json.loads(args.config.read_text(encoding="utf-8"))
        if args.check_config:
            plans = dataset_plans(recipe)
            print("Valid V2 configuration: " + ", ".join(plans))
        else:
            run(recipe, args.config, dataset=args.dataset, only=args.preflight_only,
                override_reason=args.override_saturation)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"HOLD: {exc}\n")


if __name__ == "__main__":
    main()
