"""Offline checks of the V2 raster built from optically registered motor corners."""

from unittest.mock import Mock

import pytest

from optidaq.actuators.motor_point_raster import MotorPointRasterController, make_motor_raster_plan


@pytest.fixture
def config():
    axis = dict(poll_s=0.1, timeout_s=1, tol_counts=1, settle_s=0)
    return {
        "experiment_version": "2.0",
        "motors": {
            "reference_counters": dict(x=101, y=212),
            "x": dict(axis, device="test.x"), "y": dict(axis, device="test.y"),
        },
        "preflight": {"bench": {
            "max_move_counts": dict(x=100, y=100),
            "scan_limits_counts": dict(x=[0, 200], y=[0, 300]),
        }},
        "scan": {
            "field": "registered_dmd", "nx": 3, "ny": 3,
            "registered_corners": {
                "upper_left": dict(x=80, y=190), "upper_right": dict(x=120, y=178),
                "lower_right": dict(x=148, y=230), "lower_left": dict(x=80, y=242),
            },
        },
    }


@pytest.mark.parametrize("serpentine", [True, False])
def test_skewed_field_and_acquisition_order(config, serpentine):
    config["scan"]["serpentine"] = serpentine
    expected = [[(80, 190), (100, 184), (120, 178)],
                [(80, 216), (107, 210), (134, 204)],
                [(80, 242), (114, 236), (148, 230)]]
    order = [(r, c) for r in range(3) for c in (reversed(range(3)) if serpentine and r == 1 else range(3))]
    plan = make_motor_raster_plan(config)
    assert [(p.index, p.row, p.column) for p in plan] == [(i, r, c) for i, (r, c) in enumerate(order)]
    assert [(101 + p.x_offset_counts, 212 + p.y_offset_counts) for p in plan] == [
        expected[r][c] for r, c in order]


def test_rejects_crossed_corner_labels(config):
    corners = config["scan"]["registered_corners"]
    corners["lower_right"], corners["lower_left"] = corners["lower_left"], corners["lower_right"]
    with pytest.raises(ValueError, match="ordered convex field"):
        make_motor_raster_plan(config)


@pytest.mark.parametrize("width,tolerance", [(1, 0), (4, 1)])
def test_detects_rounded_duplicates_and_touching_counter_tolerances(config, width, tolerance):
    corners = config["scan"]["registered_corners"]
    for left, right in [("upper_left", "upper_right"), ("lower_left", "lower_right")]:
        corners[right] = dict(x=corners[left]["x"] + width, y=corners[left]["y"])
    config["motors"]["x"]["tol_counts"] = tolerance
    with pytest.raises(ValueError, match="overlapping motor tolerance boxes"):
        make_motor_raster_plan(config)


def test_limits_cover_first_leg_and_row_transitions(config):
    config["preflight"]["bench"]["max_move_counts"] = dict(x=34, y=26)
    assert len(make_motor_raster_plan(config)) == 9  # An exact-limit move is allowed.
    config["scan"]["serpentine"] = False
    with pytest.raises(ValueError, match="x move.*max_move_counts"):
        make_motor_raster_plan(config)
    config["scan"]["serpentine"] = True
    config["motors"]["reference_counters"]["y"] = 220
    with pytest.raises(ValueError, match="y move 220 -> 190"):
        make_motor_raster_plan(config)


def test_ordinary_v2_raster_stays_in_scan_envelope(config):
    config["scan"] = dict(nx=2, ny=2, stride_counts=dict(x=10, y=10),
                          start_offset_counts=dict(x=98, y=0))
    with pytest.raises(ValueError, match="outside surveyed scan limits"):
        make_motor_raster_plan(config)


def test_checks_actual_encoder_delta_before_either_axis_moves(config):
    controller = MotorPointRasterController(None, config)
    controller._read_idle = Mock(return_value={
        "x": {"position_counter": 80}, "y": {"position_counter": 291},
    })
    controller.axes = {"x": Mock(), "y": Mock()}
    with pytest.raises(ValueError, match="y move 291 -> 190"):
        controller._move({"x": 80, "y": 190})
    for axis in controller.axes.values():
        axis.move_abs_raw.assert_not_called()
