"""Cam2 field registration and bounded encoder corrections."""

import numpy as np
from .lab_optics_imaging import margins

CORNERS = ("upper_left", "upper_right", "lower_right", "lower_left")
SITES = (*CORNERS, "center")
AXES = ("x", "y")


def _counts(row):
    if any(type(row[a]) is not int for a in AXES):
        raise ValueError("Expected integer encoder counts on both axes")
    return np.array([row[a] for a in AXES], dtype=np.int64)


def _edges(quad):
    """Inward unit normals and line offsets in image coordinates, y increasing down."""
    quad = np.asarray(quad, dtype=float)
    if quad.shape != (4, 2) or not np.isfinite(quad).all():
        raise ValueError("Expected four finite xy points")
    delta = np.roll(quad, -1, axis=0) - quad
    lengths = np.linalg.norm(delta, axis=1)
    if np.any(lengths < 1):
        raise ValueError("Two measured endpoints coincide")
    normals = np.column_stack((-delta[:, 1], delta[:, 0])) / lengths[:, None]
    offsets = np.sum(normals * quad, axis=1)
    if np.any(np.sum(normals * np.roll(quad, -2, axis=0), axis=1) <= offsets):
        raise ValueError("Four endpoints do not form an ordered, clockwise convex perimeter")
    return normals, offsets


def field_center(quad):
    """Intersect the diagonals of the ordered Cam2 footprint in sensor coordinates."""
    quad = np.asarray(quad, dtype=float)
    _edges(quad)
    diagonals = np.column_stack((quad[2] - quad[0], quad[1] - quad[3]))
    fraction = np.linalg.solve(diagonals, quad[1] - quad[0])[0]
    return quad[0] + fraction * (quad[2] - quad[0])


def assess(field, sites, roi, policy, *, center_tolerance_px):
    """Grade observed locations in full sensor pixels, independent of motor predictions."""
    quad = np.asarray(field["dmd_corners_sensor_xy"], dtype=float)
    normals, offsets = _edges(quad)
    thresholds = np.asarray(field["threshold_corners_sensor_xy"], dtype=float)
    if thresholds.shape != (3, 4, 2):
        raise ValueError("Expected a four-corner fit for each measured field boundary")
    for fit in thresholds:
        _edges(fit)
    points = thresholds.reshape(-1, 2)
    # The four half-planes contain every measured threshold contour, including
    # the protruding tips of a slightly rotated fit.
    outer_offsets = np.min(points @ normals.T, axis=0)
    guard = policy["outward_margin_px"]
    tolerance = policy["corner_tolerance_px"]
    targets = np.asarray(
        [np.linalg.solve(normals[[i - 1, i]], outer_offsets[[i - 1, i]] - guard) for i in range(4)]
    )
    measured = {name: dict(sites[name]) for name in SITES}
    beams = np.asarray([measured[name]["centroid_sensor_xy"] for name in CORNERS], dtype=float)
    beam_normals, beam_offsets = _edges(beams)
    center = np.asarray(measured["center"]["centroid_sensor_xy"], dtype=float)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("Invalid centre spot measurement")
    # Optical centre corresponds to the intersection of the projected diagonals.
    dmd_center = field_center(quad)
    center_error = float(np.linalg.norm(center - dmd_center))
    uncertainty_parts = [
        field["edge_threshold_and_flank_sensitivity_px"],
        field["edge_fit_rms_px"],
        *[row["centroid_sensitivity_px"] for row in measured.values()],
    ]
    if not np.isfinite(uncertainty_parts).all() or np.min(uncertainty_parts) < 0:
        raise ValueError("Invalid DMD edge or spot uncertainty")
    # All threshold contours are already included in the required field coverage.
    allowance = float(uncertainty_parts[1] + max(uncertainty_parts[2:]))
    center_tolerance = center_tolerance_px
    errors = np.linalg.norm(beams - targets, axis=1)
    for i, name in enumerate(CORNERS):
        outward = (outer_offsets - normals @ beams[i])[[i - 1, i]]
        measured[name].update(
            target_delta_xy_px=(beams[i] - targets[i]).tolist(),
            target_error_px=float(errors[i]),
            outward_edge_distances_px=outward.tolist(),
        )
    coverage = float(np.min(points @ beam_normals.T - beam_offsets))
    center_clearance = float(
        min(
            np.min(normals @ center - offsets),
            np.min(beam_normals @ center - beam_offsets),
        )
    )
    support_margins = [margins(row["spot_10pct_bbox_sensor_xyxy"], roi) for row in measured.values()]
    dmd_margins = margins([*points.min(axis=0), *(points.max(axis=0) + 1)], roi)
    worst_spot_margin = float(np.min(support_margins))
    # On remeasurement the remaining
    # space must still cover a full endpoint tolerance plus the optical error.
    required_spot_margin = tolerance + allowance
    tight_spot_sides = [
        side
        for side, distance in zip(("left", "top", "right", "bottom"), np.min(support_margins, axis=0))
        if distance < required_spot_margin
    ]
    failed = []
    if allowance > tolerance:
        failed.append(f"optical uncertainty {allowance:.2f} px exceeds {tolerance:.2f} px")
    if worst_spot_margin < required_spot_margin:
        failed.append(
            f"Cam2 spot-to-crop margin {worst_spot_margin:.2f} px needs {required_spot_margin:.2f} px"
        )
    if min(dmd_margins) <= allowance:
        failed.append(f"DMD-to-crop margin {min(dmd_margins):.2f} px needs more than {allowance:.2f} px")
    if center_clearance <= allowance:
        failed.append(
            f"centre-to-field boundary clearance {center_clearance:.2f} px needs more than {allowance:.2f} px"
        )
    if coverage <= allowance:
        failed.append(f"raster-to-field clearance {coverage:.2f} px needs more than {allowance:.2f} px")
    if max(errors) > tolerance:
        failed.append(f"largest measured corner error {max(errors):.2f} px exceeds {tolerance:.2f} px")
    corners_passed = not failed
    if center_error > center_tolerance:
        failed.append(f"laser-to-DMD centre offset {center_error:.2f} px exceeds {center_tolerance:.2f} px")
    return dict(
        dmd_corners_sensor_xy=quad.tolist(),
        intended_laser_corners_sensor_xy=targets.tolist(),
        laser_corners_sensor_xy=beams.tolist(),
        sites=measured,
        dmd_center_sensor_xy=dmd_center.tolist(),
        laser_center_sensor_xy=center.tolist(),
        laser_minus_dmd_center_xy_px=(center - dmd_center).tolist(),
        center_error_px=center_error,
        center_tolerance_px=center_tolerance,
        center_within_tolerance=bool(center_error <= center_tolerance),
        corners_passed=corners_passed,
        dmd_corner_clearance_ltrb_px=dmd_margins,
        min_spot_support_roi_margin_px=worst_spot_margin,
        spot_margin_required_px=required_spot_margin,
        tight_spot_sides=tight_spot_sides,
        failed_checks=failed,
        geometry_allowance_px=allowance,
        corner_target_tolerance_px=tolerance,
        guard_target_px=guard,
        min_polygon_coverage_px=coverage,
        max_corner_target_error_px=float(max(errors)),
        center_clearance_px=center_clearance,
        passed=not failed,
    )


def failure_reason(result):
    return ", ".join(result.get("failed_checks", ())) or "see the measured centre, corner and crop margins"


class MotorMapError(ValueError):
    """The observed motor moves do not resolve a two-dimensional Cam2 response."""


def _motor_map(names, sites, actual_counts, tolerance):
    # The last observation is the centre in both the survey and the local axis probe.
    positions = np.array([_counts(actual_counts[name]) for name in names])
    pixels = np.asarray([sites[name]["centroid_sensor_xy"] for name in names], dtype=float)
    if pixels.shape != (len(names), 2) or not np.isfinite(pixels).all():
        raise MotorMapError("Expected a measured finite centroid at each calibration site")
    center = positions[-1]
    radius = np.max(np.abs(positions[:-1] - center), axis=0)
    if np.any(radius == 0):
        raise MotorMapError("Too little encoder motion to fit two independent motor axes")
    # Normalization makes the fit sensitivity independent of different X/Y scale factors.
    design = np.column_stack((np.ones(len(names)), (positions - center) / radius))
    coeff, _, rank, _ = np.linalg.lstsq(design, pixels, rcond=None)
    scales = np.linalg.svd(coeff[1:], compute_uv=False)
    if rank != 3 or np.linalg.cond(design) > 10 or scales[-1] < 1 or scales[0] / scales[-1] > 10:
        raise MotorMapError("Live laser measurements do not resolve two independent motor directions")
    residual = np.linalg.norm(design @ coeff - pixels, axis=1)
    if max(residual) > 2 * tolerance:
        raise MotorMapError(f"Motor map has inconsistent measurements (max residual {max(residual):.2f} px)")
    if len(names) == 3:
        uncertainties = np.array([sites[name]["centroid_sensitivity_px"] for name in names])
        if (
            not np.isfinite(uncertainties).all()
            or np.any(uncertainties < 0)
            or scales[-1] <= 3 * uncertainties.max()
        ):
            raise MotorMapError("Local axis probes do not exceed the measured centroid uncertainty")
    return positions, pixels, radius, coeff[1:]


def corrected_targets(result, actual_counts):
    """Use the measured forward derivative to update each of the four endpoints."""
    positions, pixels, radius, slope = _motor_map(
        SITES, result["sites"], actual_counts, result["corner_target_tolerance_px"]
    )
    center = positions[-1]
    desired = np.asarray(result["intended_laser_corners_sensor_xy"])
    # Apply the delta at each measured site, retaining its measured distortion.
    delta = np.linalg.solve(slope.T, (desired - pixels[:4]).T).T * radius
    new_positions = positions[:4] + delta
    if np.any(np.abs(new_positions - center) > 2 * radius):
        raise ValueError("Proposed endpoints exceed twice the optically measured probe radius")
    return {name: dict(x=int(x), y=int(y)) for name, (x, y) in zip(CORNERS, np.rint(new_positions))}


def require_inside_probe(target, probe_actual):
    """Confine centre calibration to the interior of the original measured motor quadrilateral."""
    point = _counts(target)
    corners = np.array([_counts(probe_actual[name]) for name in CORNERS])
    normals, offsets = _edges(corners)
    if np.any(normals @ point - offsets < -1e-8):
        raise ValueError("Laser centre correction is outside the measured motor probe area")


def corrected_center(result, actual_counts, probe_actual, *, local_sites=None, local_actual=None):
    """Predict an absolute centre command from current encoder readbacks and spot centroids."""
    if (local_sites is None) != (local_actual is None):
        raise ValueError("Local centre calibration needs both images and motor readbacks")
    names, sites, counts = SITES, result["sites"], actual_counts
    if local_sites is not None:
        names, sites, counts = ("x", "y", "center"), local_sites, local_actual
        for name in names:
            require_inside_probe(counts[name], probe_actual)
    positions, pixels, radius, slope = _motor_map(names, sites, counts, result["corner_target_tolerance_px"])
    desired = np.asarray(result["dmd_center_sensor_xy"], dtype=float)
    if desired.shape != (2,) or not np.isfinite(desired).all():
        raise ValueError("Invalid measured DMD centre")
    delta = np.linalg.solve(slope.T, desired - pixels[-1]) * radius

    def command(change):
        x, y = np.rint(positions[-1] + change)
        if not all(-(2**31) <= v < 2**31 for v in (x, y)):
            raise ValueError("Laser centre correction exceeds encoder range")
        return dict(x=int(x), y=int(y))

    target = command(delta)
    require_inside_probe(target, probe_actual)
    if local_sites is not None:
        # Limit a correction from three local samples to the excursion tested on each axis.
        target = command(delta / max(1.0, float(np.max(np.abs(delta) / radius))))
        require_inside_probe(target, probe_actual)
    return target
