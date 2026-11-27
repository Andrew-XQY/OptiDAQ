"""Validate lab acquisition settings without importing the CERN SDK."""
from __future__ import annotations

from collections.abc import Mapping
from optidaq.actuators.dmd_pattern_scan import validate_dmd_config
from optidaq.actuators.noop import make_noop_plan
from optidaq.daq.save_backends import output_format, png_mode
from optidaq.daq.sync_tools import validate_poll_rate


def actuator_mode(cfg: Mapping) -> str:
    actuator = cfg.get("actuator", {})
    if isinstance(actuator, str):
        mode = actuator
    elif isinstance(actuator, Mapping):
        mode = actuator.get("mode", "dmd")
    else:
        raise RuntimeError("actuator must be an object or string")
    mode = str(mode).lower()
    if mode in ("dmd", "dmd_pattern_scan"):
        return "dmd"
    if mode in ("motor_raster", "motor_point_raster"):
        return "motor_raster"
    if mode in ("none", "noop", "no_op", "dummy", "external", "external_actuator"):
        return "noop"
    raise RuntimeError("experiment_lab_v1 supports motor_raster, dmd and noop")


def validate_config_minimal(cfg: Mapping) -> None:
    if output_format(cfg) != "png":
        raise RuntimeError("experiment_lab_v1 requires output.format=png; use experiment_v1 for raw acquisition")
    png_mode(cfg)
    mode = actuator_mode(cfg)
    for section in ("run", "rbac", "cameras", "tap", "scan", "writer", "camera_setting", "sync"):
        if section not in cfg:
            raise RuntimeError("config missing section %r" % section)
    if not cfg["cameras"]:
        raise RuntimeError("config cameras must not be empty")
    if float(cfg["scan"]["trigger_hz"]) <= 0:
        raise RuntimeError("scan.trigger_hz must be positive")
    if int(cfg["scan"]["frames_per_point"]) <= 0:
        raise RuntimeError("scan.frames_per_point must be positive")
    if float(cfg["scan"]["point_timeout_s"]) <= 0:
        raise RuntimeError("scan.point_timeout_s must be positive")
    if mode == "motor_raster":
        from optidaq.daq.lab_motor_run import validate_motor_lab_config
        validate_motor_lab_config(cfg)
        return
    if mode == "dmd":
        if "dmd" not in cfg:
            raise RuntimeError("config missing section 'dmd'")
        validate_dmd_config(cfg["dmd"])
    else:
        make_noop_plan(cfg)
    validate_poll_rate(cfg["scan"], cfg["tap"], cfg["sync"])
