"""Dark-corrected optical measurements in native sensor coordinates."""

from collections import deque
import numpy as np

SIDES = ("left", "top", "right", "bottom")


def margins(bounds, roi):
    x, y, w, h = roi
    l, t, r, b = bounds
    return [float(l - x), float(t - y), float(x + w - r), float(y + h - b)]


def component(mask, seed):
    out = np.zeros_like(mask, dtype=bool)
    if not mask[seed]:
        return out
    q = deque([seed])
    out[seed] = True
    while q:
        y, x = q.popleft()
        for r, c in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= r < mask.shape[0] and 0 <= c < mask.shape[1] and mask[r, c] and not out[r, c]:
                out[r, c] = True
                q.append((r, c))
    return out


def largest(mask):
    remaining = mask.copy()
    best = np.zeros_like(mask)
    while remaining.any():
        part = component(remaining, np.unravel_index(remaining.argmax(), remaining.shape))
        remaining[part] = False
        if part.sum() > best.sum():
            best = part
    return best


def _fit_fibre(field, roi):
    factor = 16
    h, w = field.shape
    coarse = field.reshape(h // factor, factor, w // factor, factor).mean(axis=(1, 3))
    peak = float(np.percentile(coarse, 95))
    if peak <= 20:
        raise ValueError("Five-site Cam1 fibre envelope has insufficient signal")
    fits = []
    for frac in (0.10, 0.20, 0.30):
        threshold = max(10.0, frac * peak)
        part = largest(coarse >= threshold)
        if part.sum() < 100:
            raise ValueError("Insufficient Cam1 fibre support on the 16-pixel grid")
        inner = np.pad(part, 1)
        yy, xx = np.nonzero(part & ~(inner[:-2, 1:-1] & inner[2:, 1:-1] & inner[1:-1, :-2] & inner[1:-1, 2:]))
        x = (xx + 0.5) * factor - 0.5
        y = (yy + 0.5) * factor - 0.5
        cx, cy, offset = np.linalg.lstsq(
            np.column_stack((2 * x, 2 * y, np.ones_like(x))), x * x + y * y, rcond=None
        )[0]
        radius = float(np.sqrt(offset + cx * cx + cy * cy))
        residual = np.hypot(x - cx, y - cy) - radius
        fits.append(
            dict(
                fraction=frac,
                threshold_dn=threshold,
                center_sensor_xy=[float(cx + roi[0]), float(cy + roi[1])],
                radius_px=radius,
                edge_fit_rms_px=float(np.sqrt(np.mean(residual**2))),
            )
        )
    center = np.asarray(fits[1]["center_sensor_xy"])
    radius = max(f["radius_px"] + np.linalg.norm(np.asarray(f["center_sensor_xy"]) - center) for f in fits)
    return {
        "center_sensor_xy": center.tolist(),
        "radius_px": float(radius),
        "threshold_fits": fits,
        "fit_allowance_px": factor / 2 + max(f["edge_fit_rms_px"] for f in fits),
    }


def _measure_spot(image, roi):
    h, w = image.shape
    padded = np.pad(image, 1, mode="edge")
    sm = sum(padded[i : i + h, j : j + w] for i in range(3) for j in range(3)) / 9
    y, x = np.unravel_index(sm.argmax(), sm.shape)
    yy, xx = np.ogrid[:h, :w]
    distance = np.hypot(xx - x, yy - y)
    annulus = image[(distance >= 47) & (distance <= 59)]
    if len(annulus) < 100:
        raise ValueError("Cam2 spot has insufficient surrounding background")
    bg = np.median(annulus)
    noise = max(0.5, 1.4826 * np.median(np.abs(annulus - bg)))
    peak = sm[y, x] - bg
    if peak < max(100, 15 * noise):
        raise ValueError("Weak Cam2 spot")
    centers = []
    bbox = None
    for f in (0.05, 0.10, 0.20):
        mask = component((image > bg + max(6 * noise, f * peak)) & (distance <= 55), (y, x))
        ry, rx = np.nonzero(mask)
        if len(rx) < 20 or np.max(distance[mask]) >= 54:
            raise ValueError("Unresolved or incomplete Cam2 spot")
        weights = image[mask] - bg
        centers.append(
            np.asarray(
                [
                    np.average(rx, weights=weights) + roi[0],
                    np.average(ry, weights=weights) + roi[1],
                ]
            )
        )
        if f == 0.10:
            bbox = [
                int(rx.min() + roi[0]),
                int(ry.min() + roi[1]),
                int(rx.max() + 1 + roi[0]),
                int(ry.max() + 1 + roi[1]),
            ]
    return dict(
        centroid_sensor_xy=centers[1].tolist(),
        centroid_sensitivity_px=float(max(np.linalg.norm(c - centers[1]) for c in centers)),
        spot_10pct_bbox_sensor_xyxy=bbox,
        spot_10pct_clearance_ltrb_px=margins(bbox, roi),
    )


def convex_hull(points):
    pts = sorted(set(map(tuple, points)))
    if len(pts) <= 2:
        return np.asarray(pts, dtype=float)

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1], dtype=float)


def minimum_rectangle(points):
    delta = np.roll(points, -1, axis=0) - points
    angles = np.unique(np.mod(np.arctan2(delta[:, 1], delta[:, 0]), np.pi / 2))
    best = None
    for angle in angles:
        c, s = np.cos(angle), np.sin(angle)
        basis = np.array([[c, -s], [s, c]])
        uv = points @ basis
        low, high = uv.min(axis=0), uv.max(axis=0)
        area = float(np.prod(high - low))
        if best is None or area < best[0]:
            best = (area, basis, low, high)
    return best[1:]


def _edge_crossings(ratio, reliable, component, threshold):
    # Subpixel crossing uses measured ratios on both sides of a connected edge.
    pts = []
    a, b = ratio[:, :-1], ratio[:, 1:]
    keep = (
        reliable[:, :-1]
        & reliable[:, 1:]
        & ((a - threshold) * (b - threshold) < 0)
        & (component[:, :-1] | component[:, 1:])
    )
    y, x = np.nonzero(keep)
    fraction = (threshold - a[y, x]) / (b[y, x] - a[y, x])
    pts.extend(np.column_stack((x + fraction, y)))
    a, b = ratio[:-1, :], ratio[1:, :]
    keep = (
        reliable[:-1, :]
        & reliable[1:, :]
        & ((a - threshold) * (b - threshold) < 0)
        & (component[:-1, :] | component[1:, :])
    )
    y, x = np.nonzero(keep)
    fraction = (threshold - a[y, x]) / (b[y, x] - a[y, x])
    pts.extend(np.column_stack((x, y + fraction)))
    return np.asarray(pts, dtype=float)


def fit_line(points, interior):
    accepted = np.ones(len(points), dtype=bool)
    for _ in range(6):
        p = points[accepted]
        if len(p) < 30:
            raise ValueError("Too few supported points on a canvas edge")
        center = p.mean(axis=0)
        _, _, v = np.linalg.svd(p - center, full_matrices=False)
        n = v[-1]
        if np.dot(n, interior - center) < 0:
            n = -n
        offset = float(n @ center)
        residual = points @ n - offset
        scale = max(
            0.3,
            1.4826 * np.median(np.abs(residual[accepted] - np.median(residual[accepted]))),
        )
        new = np.abs(residual) <= max(1.5, 3.5 * scale)
        if np.array_equal(new, accepted):
            break
        accepted = new
    residual = points[accepted] @ n - offset
    return n, offset, float(np.sqrt(np.mean(residual**2)))


def intersections(normals, offsets):
    # Edges order vmin,umax,vmax,umin. Corners00,10,11,01.
    return np.array([np.linalg.solve(normals[[i - 1, i]], offsets[[i - 1, i]]) for i in range(4)])


class LightClipped(ValueError):
    """Non-hot pixels reached the Mono12 ceiling in one or more held frames."""


class SurveyBoundary(ValueError):
    """A measured optical feature needs more room on the named Cam2 survey sides."""

    def __init__(self, reason, sides):
        self.sides = tuple(sides)
        super().__init__(f"{reason} ({', '.join(self.sides)})")


class FibreCropAdjustment(ValueError):
    """Reimage Cam1 on this enlarged hardware ROI before accepting the fit."""

    def __init__(self, roi_xywh, sides, clearance):
        self.roi_xywh = roi_xywh
        self.sides = tuple(sides)
        super().__init__(f"Cam1 needs more room on {', '.join(sides)} "
                         f"(minimum clearance {min(clearance):.1f} px). Remeasure {roi_xywh}.")


def expand_survey(roi, window, sides, *, to_limit=False, step_px=None):
    """Expand only measured sides, inside the live native window and on its ROI grid."""
    if not sides or not set(sides).issubset(SIDES):
        raise ValueError(f"Unknown Cam2 survey sides {sides}")
    x, y, w, h = roi
    wx, wy, ww, wh = window
    if min(w, h, ww, wh) <= 0 or x < wx or y < wy or x + w > wx + ww or y + h > wy + wh:
        raise ValueError(f"Cam2 survey {roi} lies outside native window {window}")
    edges = [x, y, x + w, y + h]
    limits = [wx, wy, wx + ww, wy + wh]
    # Requests on this bench use an eight-native-pixel grid. Use only the
    # aligned part of the live window if its edge is not representable.
    for i, side in enumerate(SIDES):
        if side not in sides:
            continue
        outward = -1 if i < 2 else 1
        limit = ((limits[i] + 7) // 8 if i < 2 else limits[i] // 8) * 8
        step = step_px if step_px is not None else ((max(64, roi[2 + (i % 2)] // 2) + 7) // 8) * 8
        available = outward * (limit - edges[i])
        if available <= 0:
            raise ValueError(f"Cam2 {side} optical support reaches the usable sensor window {window}")
        edges[i] += outward * (available if to_limit else min(step, available))
    return [edges[0], edges[1], edges[2] - edges[0], edges[3] - edges[1]]


def corrected(light_stack, dark_stack):
    light, dark = map(np.asarray, (light_stack, dark_stack))
    if (
        light.ndim not in (2, 3)
        or light.shape != dark.shape
        or not light.size
        or any(a.dtype.kind not in "ui" or a.max() > 4095 or a.min() < 0 for a in (light, dark))
    ):
        raise ValueError("Expected equal, nonempty light and dark Mono12 arrays")
    if light.ndim == 2:
        light, dark = light[None, ...], dark[None, ...]
    good = dark.max(axis=0) < 4000
    if good.mean() < 0.95:
        raise ValueError("Matched dark has excessive near-saturated pixels")
    clipped = (light >= 4095) & good
    if np.any(clipped):
        raise LightClipped(
            f"Light clipped outside the matched dark-hot mask: "
            f"{np.count_nonzero(clipped)} samples at "
            f"{np.count_nonzero(clipped.any(axis=0))} pixels"
        )
    net = (np.median(light, axis=0) - np.median(dark, axis=0)).astype(np.float32)
    net[~good] = 0
    return net


def _check_frame(image, roi):
    if len(roi) != 4 or image.shape != (roi[3], roi[2]) or not np.isfinite(image).all():
        raise ValueError(f"Invalid frame for native survey ROI {roi}")


def _enclose(bounds, survey_roi, margin, *, fit_allowance=None):
    bounds = np.asarray(bounds, dtype=float)
    origin = np.asarray(survey_roi[:2])
    end = origin + survey_roi[2:]
    if bounds.shape != (4,) or not np.isfinite(bounds).all() or (bounds[2:] <= bounds[:2]).any():
        raise ValueError(f"Invalid optical bounds {bounds}")
    lo = (np.floor((bounds[:2] - margin) / 8) * 8).astype(int)
    hi = (np.ceil((bounds[2:] + margin) / 8) * 8).astype(int)
    if fit_allowance is not None:
        # An edge exactly on the fit uncertainty is not a verified clear edge.
        lo -= 8 * (bounds[:2] - lo <= fit_allowance)
        hi += 8 * (hi - bounds[2:] <= fit_allowance)
    if (lo < origin).any() or (hi > end).any():
        raise ValueError(
            f"Optical support {bounds.round(1).tolist()} plus {margin:g} px "
            f"margin exceeds measured survey {list(survey_roi)}"
        )
    return [*lo.tolist(), *(hi - lo).tolist()]


def fibre(full, roi, margin_px, *, verify_only=False, survey_roi=None):
    """Measure the five-site fibre envelope at three thresholds using the prior 16-pixel grid."""
    _check_frame(full, roi)
    if survey_roi is not None:
        x, y, w, h = roi
        if min(margins([x, y, x + w, y + h], survey_roi)) < 0:
            raise ValueError(f"Cam1 ROI {roi} lies outside the measured survey {survey_roi}")
    # The historical routine bins on a 16-pixel grid. Pad only the
    # last partial bin, then repeat the clearance and border checks on real pixels.
    width, height = roi[2:]
    padded_width, padded_height = ((n + 15) // 16 * 16 for n in (width, height))
    padded = np.pad(full, ((0, padded_height - height), (0, padded_width - width)), mode="edge")
    fitted = _fit_fibre(padded, [*roi[:2], padded_width, padded_height])
    radius = fitted["radius_px"]
    worst_rms = max(fit["edge_fit_rms_px"] for fit in fitted["threshold_fits"])
    if not np.isfinite(radius) or not np.isfinite(worst_rms) or worst_rms > max(8.0, 0.06 * radius):
        raise ValueError("Cam1 illuminated support has no well-constrained circular fibre edge")
    center = np.asarray(fitted["center_sensor_xy"])
    bounds = [*(center - radius).tolist(), *(center + radius + 1).tolist()]
    strips = (
        full[:, :3].mean(axis=1),
        full[:3].mean(axis=0),
        full[:, -3:].mean(axis=1),
        full[-3:].mean(axis=0),
    )
    peak = [float(np.pad(v, (0, -len(v) % 8), mode="edge").reshape(-1, 8).mean(axis=1).max()) for v in strips]
    lit_edges = [v >= fitted["threshold_fits"][0]["threshold_dn"] for v in peak]
    touches = any(lit_edges)
    clearance = margins(bounds, roi)
    allowance = fitted["fit_allowance_px"]
    after_allowance = min(clearance) - allowance
    if verify_only and survey_roi is not None:
        # Per edge, the configured margin is inclusive and fit uncertainty is strict.
        # An illuminated edge always needs at least one more hardware increment.
        steps = []
        for gap, illuminated in zip(clearance, lit_edges):
            margin_steps = int(np.ceil((margin_px - gap) / 8))
            uncertainty_steps = int(np.floor((allowance - gap) / 8)) + 1
            steps.append(max(margin_steps, uncertainty_steps, 1 if illuminated else 0))
        if any(steps):
            x, y, w, h = roi
            expanded = [x - 8 * steps[0], y - 8 * steps[1], x + w + 8 * steps[2], y + h + 8 * steps[3]]
            proposed = _enclose(expanded, survey_roi, 0)
            raise FibreCropAdjustment(proposed, [side for side, count in zip(SIDES, steps) if count], clearance)
    if touches or after_allowance <= 0:
        raise ValueError(
            f"Cam1 fibre is truncated or too close to a survey edge "
            f"(clearance {min(clearance):.1f} px, border support {touches})"
        )
    margin = max(margin_px, allowance)
    if verify_only and min(clearance) < margin_px:
        raise ValueError(f"Applied Cam1 crop has {min(clearance):.1f} px clearance, needs {margin_px} px")
    proposed = list(roi) if verify_only else _enclose(bounds, roi, margin, fit_allowance=allowance)
    fitted.update(
        bounds_sensor_xyxy=bounds,
        roi_xywh=proposed,
        clearance_ltrb_px=clearance,
        min_clearance_px=min(clearance),
        clearance_after_allowance_px=after_allowance,
        edge_support_reaches_border=touches,
        border_peak_dn_ltrb=peak,
        passed=True,
        crop_margin_px=margin,
    )
    return fitted


def spot(image, roi):
    """Centroid and 10% connected spot extent from matched Cam2 laser data."""
    _check_frame(image, roi)
    measured = _measure_spot(image, roi)
    touches = [s for s, margin in zip(SIDES, measured["spot_10pct_clearance_ltrb_px"]) if margin < 1]
    if touches:
        raise SurveyBoundary("Cam2 laser spot touches a survey boundary", touches)
    # The peak-to-centroid method assumes an isolated laser. Flag a second
    # comparably bright source outside the spatial support used by that fit.
    x, y = np.asarray(measured["centroid_sensor_xy"]) - roi[:2]
    yy, xx = np.ogrid[: image.shape[0], : image.shape[1]]
    far = (xx - x) ** 2 + (yy - y) ** 2 > 55**2
    padded = np.pad(image, 1, mode="edge")
    h, w = image.shape
    smoothed = sum(padded[i : i + h, j : j + w] for i in range(3) for j in range(3)) / 9
    if far.any() and np.max(smoothed[far]) >= 0.75 * np.max(smoothed):
        raise ValueError("Cam2 contains a second bright source away from the laser spot")
    return measured


def _fit_field(ratio, reliable, threshold):
    from PIL import Image, ImageFilter

    binary = Image.fromarray(np.uint8((ratio >= threshold) & reliable) * 255)
    closed = np.asarray(binary.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))) > 0
    # Pick an interior seed with contiguous support on the scale of a laser
    # spot. This avoids selecting individual hot pixels in the flat's wings.
    core = np.asarray(Image.fromarray(np.uint8(closed) * 255).filter(ImageFilter.BoxBlur(8)))
    if core.max() < 245:
        raise ValueError("Cam2 DMD pattern has insufficient contiguous illumination")
    seed = np.unravel_index(core.argmax(), core.shape)
    if not closed[seed]:
        ys, xs = np.nonzero(closed & (core >= 245))
        if not len(ys):
            raise ValueError("No interior pixels on Cam2")
        seed = (ys[0], xs[0])
    region = component(closed, seed)
    if region.sum() < 1000:
        raise ValueError("Cam2 DMD footprint has insufficient support")
    edges = (region[:, 0], region[0], region[:, -1], region[-1])
    touches = [s for s, edge in zip(SIDES, edges) if edge.any()]
    if touches:
        raise SurveyBoundary("Cam2 DMD footprint touches a survey boundary", touches)
    if np.count_nonzero((core >= 245) & ~region) > max(100, 0.02 * region.sum()):
        raise ValueError("Cam2 DMD flat ratio contains multiple illuminated regions")

    points = []
    for y in np.flatnonzero(region.any(axis=1)):
        xs = np.flatnonzero(region[y])
        points.extend(((xs[0], y), (xs[-1], y)))
    basis, low, high = minimum_rectangle(convex_hull(points))
    crossings = _edge_crossings(ratio, reliable, region, threshold)
    if len(crossings) < 200:
        raise ValueError("Too few measured bright-to-dark crossings on the DMD boundary")
    uv = crossings @ basis
    distances = np.column_stack(
        (
            abs(uv[:, 1] - low[1]),
            abs(uv[:, 0] - high[0]),
            abs(uv[:, 1] - high[1]),
            abs(uv[:, 0] - low[0]),
        )
    )
    sides = distances.argmin(axis=1)
    interior = ((low + high) / 2) @ basis.T
    normals, offsets, errors = [], [], []
    for side in range(4):
        tangent = side % 2
        position = (uv[:, tangent] - low[tangent]) / (high[tangent] - low[tangent])
        selected = (sides == side) & (position > 0.12) & (position < 0.88)
        normal, offset, rms = fit_line(crossings[selected], interior)
        # Require support along the length of the edge, not a small bright patch.
        line_residual = abs(crossings @ normal - offset)
        measured = position[selected & (line_residual <= max(2, 3 * rms))]
        if len(measured) < 30 or not all(
            np.any((measured >= a) & (measured < a + 0.18)) for a in (0.14, 0.32, 0.5, 0.68)
        ):
            raise ValueError(f"Cam2 DMD edge {side + 1} lacks distributed, flat-supported crossings")
        normals.append(normal)
        offsets.append(offset)
        errors.append(rms)
    corners = intersections(np.array(normals), np.array(offsets))
    if not np.isfinite(corners).all() or (corners @ np.array(normals).T - offsets).min() < -1e-4:
        raise ValueError("Cam2 DMD fit is not a convex quadrilateral")
    # Native screen axes: upper-left, upper-right, lower-right, lower-left.
    start = np.argmin(corners.sum(axis=1))
    corners = np.roll(corners, -int(start), axis=0)
    signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    if np.any((corners - corners.mean(axis=0)) * signs <= 0):
        raise ValueError("Cam2 DMD corner identities are ambiguous in native sensor coordinates")
    # Two tips of the projected diamond touch the native DMD boundary. A
    # full-flat patch surrounding those tips need not exist. Require nearby
    # observed *lit* pixels in addition to independently constrained edges.
    h, w = region.shape
    ix, iy = np.rint(corners).astype(int).T
    margins = [ix.min(), iy.min(), w - 1 - ix.max(), h - 1 - iy.max()]
    touches = [s for s, margin in zip(SIDES, margins) if margin < 8]
    if touches:
        raise SurveyBoundary("Fitted Cam2 DMD tip too close to survey border", touches)
    for x, y in corners:
        ix, iy = int(round(x)), int(round(y))
        lit = region[iy - 8 : iy + 9, ix - 8 : ix + 9] & reliable[iy - 8 : iy + 9, ix - 8 : ix + 9]
        yy, xx = np.nonzero(lit)
        if len(xx) < 8 or np.min(np.hypot(xx + ix - 8 - x, yy + iy - 8 - y)) > 6:
            raise ValueError("A fitted DMD tip lacks nearby measured foreground support")
    return corners, max(errors)


def field(white_net, flat_net, roi, exposure_us=40000):
    """Fit current DMD outer edges in field/native-flat ratio with matched dark and exposure."""
    for frame in (white_net, flat_net):
        _check_frame(frame, roi)
    if not np.isfinite(exposure_us) or exposure_us <= 0:
        raise ValueError("Invalid field calibration exposure")
    reliable = flat_net > 50 * (exposure_us / 200_000)
    if not reliable.any():
        raise ValueError("Cam2 native flat has insufficient illumination")
    ratio = np.divide(white_net, flat_net, out=np.zeros_like(flat_net, dtype=float), where=reliable)
    fits = [_fit_field(ratio, reliable, threshold) for threshold in (0.4, 0.5, 0.6)]
    corners = fits[1][0] + roi[:2]
    all_corners = np.stack([quad + roi[:2] for quad, _ in fits])
    sensitivity = float(np.max(np.linalg.norm(all_corners - corners, axis=2)))
    rms = max(err for _, err in fits)
    # A soft edge can shift with threshold. Keep all measured boundaries for
    # coverage so this shift does not count against the motor aiming accuracy.
    # A displacement beyond the 8 px crop margin still needs optical review.
    if not np.isfinite([sensitivity, rms]).all() or sensitivity > 8 or rms > 2:
        raise ValueError(
            f"Unresolved Cam2 DMD corners (threshold variation {sensitivity:.2f} px, "
            f"edge RMS {rms:.2f} px)"
        )
    return dict(
        dmd_corners_sensor_xy=corners.tolist(),
        threshold_corners_sensor_xy=all_corners.tolist(),
        bounds_sensor_xyxy=[
            *all_corners.min(axis=(0, 1)).tolist(),
            *(all_corners.max(axis=(0, 1)) + 1).tolist(),
        ],
        edge_threshold_and_flank_sensitivity_px=sensitivity,
        edge_fit_rms_px=float(rms),
        native_flat_normalized=True,
        flat_reliable_fraction=float(reliable.mean()),
    )


def screen_roi(field_dict, site_dict, survey_roi, margin_px):
    required = {"upper_left", "upper_right", "lower_right", "lower_left"}
    if not required.issubset(site_dict):
        raise ValueError("Cam2 ROI requires four actual laser corner images")
    boxes = np.array(
        [
            field_dict["bounds_sensor_xyxy"],
            *(site["spot_10pct_bbox_sensor_xyxy"] for site in site_dict.values()),
        ]
    )
    bounds = np.r_[boxes[:, :2].min(axis=0), boxes[:, 2:].max(axis=0)]
    x, y, w, h = survey_roi
    margins = [bounds[0] - x, bounds[1] - y, x + w - bounds[2], y + h - bounds[3]]
    touches = [s for s, margin in zip(SIDES, margins) if margin < margin_px]
    if touches:
        raise SurveyBoundary("Cam2 field and laser spots need more crop margin", touches)
    return _enclose(bounds, survey_roi, margin_px)


def blocks(stack, good):
    """5-by-5 local mean on the usable pixels of each complete patch."""
    h, w = good.shape
    h, w = h // 5 * 5, w // 5 * 5
    good = good[:h, :w].reshape(h // 5, 5, w // 5, 5)
    counts = good.sum(axis=(1, 3))
    data = stack[:, :h, :w].reshape(len(stack), h // 5, 5, w // 5, 5)
    means = (data * good).sum(axis=(2, 4)) / np.maximum(counts, 1)
    return means[:, counts >= 20]


def parked_laser(dark, center, roi):
    """Find persistent spatially extended light in Cam2's parked, DMD-off frames."""
    if dark.shape != center.shape or dark.shape != (3, roi[3], roi[2]):
        raise ValueError("Source isolation needs matched three-frame Cam2 crops")

    def patch_means(image):
        # Median of the local 3x3 suppresses isolated hot pixels without masking
        # a real, saturated cluster. All 5x5 windows include the sensor borders.
        padded = np.pad(image, 1, mode="edge")
        median = np.median(np.lib.stride_tricks.sliding_window_view(padded, (3, 3)), axis=(-1, -2))
        integral = np.pad(median.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
        return (integral[5:, 5:] + integral[:-5, :-5] - integral[5:, :-5] - integral[:-5, 5:]) / 25

    parked = np.array([patch_means(frame) for frame in dark])
    lit = np.array([patch_means(frame) for frame in center])
    pedestal = np.median(parked, axis=(1, 2))
    residuals = parked - pedestal[:, None, None]
    # Six robust spatial standard deviations provide a conservative one-sided
    # contrast floor for searching across the entire captured ROI.
    mad = np.median(np.abs(residuals), axis=(1, 2))
    floor = max(2.0, 6 * 1.4826 * float(mad.max()))
    repeated = residuals.min(axis=0)
    j, i = np.unravel_index(repeated.argmax(), repeated.shape)
    peak = max(0.0, float(repeated[j, i]))
    on_peak = float((lit - np.median(parked, axis=0)).min(axis=0).max())
    return dict(
        passed=bool(peak <= floor and on_peak > floor),
        roi_xywh=list(roi),
        detected_peak_dn=peak,
        detection_floor_dn=floor,
        peak_patch_center_sensor_xy=[int(roi[0] + i + 2), int(roi[1] + j + 2)],
        center_peak_dn=on_peak,
        parked_pedestal_dn=pedestal.tolist(),
        detection_fraction_of_center=floor / on_peak if on_peak > 0 else None,
        observed_fraction_of_center=peak / on_peak if on_peak > 0 else None,
    )


def camera_metrics(light, dark, camera, roi, fibre, max_clipped_pixels, expect_signal=True):
    if (
        light.ndim != 3
        or light.shape != dark.shape
        or light.shape != (3, roi[3], roi[2])
        or light.dtype != np.uint16
        or dark.dtype != np.uint16
        or max(light.max(), dark.max()) > 4095
    ):
        raise ValueError(f"{camera}: expected three matched, native Mono12 frames")
    # Production excludes dark-hot locations only when a majority of the
    # matched background samples reach 4000 DN. Use the same rule here.
    good = np.count_nonzero(dark >= 4000, axis=0) <= len(dark) // 2
    if good.mean() < 0.95:
        raise ValueError(f"{camera}: more than 5% of the dark pixels approach saturation")
    usable = light[:, good]
    clipped = int(np.count_nonzero(usable >= 4095))
    peak = int(usable.max())
    del usable
    # Use identical spatial weights for each of the three held samples and their darks.
    bg = np.median(dark, axis=0).astype(np.float32)
    net = light.astype(np.float32) - bg
    noise = dark.astype(np.float32) - bg
    if camera == "cam1" and fibre is not None:
        cx, cy = fibre["center_sensor_xy"]
        yy, xx = np.ogrid[: roi[3], : roi[2]]
        core = good & ((xx + roi[0] - cx) ** 2 + (yy + roi[1] - cy) ** 2 <= (0.98 * fibre["radius_px"]) ** 2)
        if not core.any():
            raise ValueError("No usable Cam1 fibre core in the applied ROI")
        signal = net[:, core].mean(axis=1)
        noise_limit = max(0.05, 3 * float(noise[:, core].mean(axis=1).std()))
        metric = "fibre_core_mean_dn"
    else:
        patches, dark_patches = blocks(net, good), blocks(noise, good)
        if not patches.shape[1]:
            raise ValueError("No complete usable Cam2 5-by-5 region")
        # The brightest common patch must be visible in every light repeat. Use
        # the strongest matched-dark patch to account for the spatial search.
        best = np.argmax(np.mean(patches, axis=0))
        signal = patches[:, best]
        noise_limit = max(
            2.0,
            3 * float(dark_patches[:, best].std()),
            float(np.max(np.abs(dark_patches.mean(axis=0)))),
        )
        metric = "screen_peak_5x5_mean_dn"
    signal = [float(x) for x in signal]
    consistent = min(signal) > noise_limit if expect_signal else max(signal) <= noise_limit
    clipped_pixels = int(np.count_nonzero(np.any(light >= 4095, axis=0) & good))
    return dict(
        usable_peak_dn=peak,
        headroom_dn=4095 - peak,
        clipped_samples=clipped,
        raw_clipped_samples=int(np.count_nonzero(light >= 4095)),
        masked_dark_pixels=int((~good).sum()),
        signal_metric=metric,
        signal_dn=signal,
        signal_floor_dn=noise_limit,
        expected_light=expect_signal,
        clipped_pixels=clipped_pixels,
        signal_passed=bool(consistent),
        passed=bool(clipped_pixels <= max_clipped_pixels and consistent),
    )
