"""Sample figure of a fit step: measured against synthetic images, per fibre and fit.

One figure per saved frame, drawn from samples.npz and frames.csv of one pipeline
step (their layout is in forward_fit/run.py). Nothing is recomputed from datasets.

One group of columns per fibre. In a group, the first column is the measurement
and every further column is one fit. Rows:

    (a) beam camera: the measured beam; for a fit, the sum of the laser-spot
        images with the fit's weights, scaled to the total light of the
        measured beam. Marks: plus = fibre axis of the group, small circle =
        centre of the measured beam, dashed circle = the points at that
        centre's distance from the axis.
    (b) fibre image, divided by the 99.9th percentile of the measured image.
        The synthetic image is first scaled by one factor: least squares
        against the measured image inside the fibre mask.
    (c) synthetic minus measured fibre image, in the units of row (b).

The panels of a row share one colour range. In rows (a) and (b) it runs from 0
to the 99.9th percentile of the measured image of the row. Higher values, such
as the spot centres of a fit in row (a), get the top colour.

Numbers in the panels are read from frames.csv: beam_rel_l2 in row (a),
shape_rel_l2 in row (b). A number is written top left; in row (a) it moves to
another corner when the measured beam has light under it. The number of fibres
and fits follows the artefact.

Figure block; every key but "figure" and "source" is optional:

    figure      "fit_samples"
    source      name of the pipeline step whose artefacts are drawn
    fibres      fibre labels to draw, in this order; null: all in the artefact
    fits        fits to draw, in this order; null: all in the artefact
    samples     sample ids to draw; null: every saved frame
    labels      display text {key: text}; keys: "measured", "intensity",
                "difference", a fit name, a fibre label or a metric name. The
                text "" for a fibre label leaves out the title of its columns.
    rows        text at the right of rows (a), (b) and (c), e.g. ["Screen image",
                "MMF output", "Difference map"]; null: none
    width_in    figure width in inches; null: 3.375 for one fibre, 7 for more
    diff_limit  colour range of row (c), as a share of the measured peak
    marks       draw the marks of row (a)
    formats     file types to write, e.g. ["png", "pdf"]
    dpi         resolution of raster files
    style       overrides of the shared style (figures/style.py)
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Mapping

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Circle
import matplotlib.pyplot as plt
import numpy as np

from optidaq.analysis.config import fill
from optidaq.analysis.figures.style import DOUBLE_COLUMN, SINGLE_COLUMN, rc, resolve

DEFAULTS = {
    "figure": "fit_samples",
    "source": None,
    "fibres": None,
    "fits": None,
    "samples": None,
    "labels": {},
    "rows": None,
    "width_in": None,
    "diff_limit": 0.08,
    "marks": True,
    "formats": ["png"],
    "dpi": 400,
    "style": {},
}
LABELS = {
    "measured": "Measured",
    "intensity": r"$I/I_{\max}$",
    "difference": r"$\Delta I/I_{\max}$ (%)",
    "beam_rel_l2": r"$\varepsilon_{\rm ref}$",
    "shape_rel_l2": r"$\varepsilon_{\rm MMF}$",
}
# Geometry in inches: left margin, right margin, gap between fit columns, gap after
# the measured column, gap between fibre groups, gap between rows, header height.
# The lengths that hold text (left margin, headers, colour bars) are for the 8 pt
# base size and are multiplied by font_size / 8.
LEFT, RIGHT, GAP, SEP, GROUP, ROW, HEAD = 0.20, 0.01, 0.03, 0.07, 0.16, 0.05, 0.20
# Corners of a panel for a number, as (horizontal, vertical), in order of preference.
CORNERS = (("left", "top"), ("left", "bottom"), ("right", "top"), ("right", "bottom"))


def draw(params: Mapping, *, root, out_dir, style: Mapping = None, log=print) -> list:
    """Draw the figures of one config block; returns the written paths."""

    p = fill(params, DEFAULTS, "figure fit_samples", required=("source",))
    if p["rows"] is not None and (isinstance(p["rows"], str) or len(p["rows"]) != 3):
        raise ValueError("figure fit_samples: rows needs three texts, one per row, got %r" % (p["rows"],))
    look = resolve(style, p["style"])
    source, out_dir = Path(root) / p["source"], Path(out_dir)
    with open(source / "frames.csv", newline="") as f:
        numbers = {(r["fibre"], r["fit"], r["run_id"], r["sample_id"]): r for r in csv.DictReader(f)}
    written = []
    with np.load(source / "samples.npz") as data, matplotlib.rc_context(rc(look)):
        fibres = _subset(p["fibres"], data["fibres"], "fibre")
        fits = _subset(p["fits"], data["fits"], "fit")
        saved = [str(v) for v in data["sample_id"]]
        wanted = _subset(p["samples"], saved, "saved sample")
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, sample_id in enumerate(saved):
            if sample_id not in wanted:
                continue
            fig = _figure(data, i, fibres, fits, numbers, p, look)
            stem = ("%s_%s" % (data["run_id"][i], sample_id)).replace("/", "_").replace(" ", "_")
            for suffix in p["formats"]:
                written.append(out_dir / ("%s.%s" % (stem, suffix)))
                fig.savefig(written[-1], dpi=p["dpi"])
            plt.close(fig)
    log("%d files written: %s" % (len(written), out_dir))
    return written


def _subset(wanted, available, what: str) -> list:
    available = [str(v) for v in available]
    if wanted is None:
        return available
    wanted = [str(v) for v in wanted]
    missing = [v for v in wanted if v not in available]
    if missing or not wanted:
        raise ValueError("%s %s not in the artefact; it has %s" % (what, missing, available))
    return wanted


def _layout(width: float, groups: int, columns: int, scale: float = 1.0, side: float = 0.0, titled: bool = True):
    """Left edge of every column, panel size, bottom edge of the three rows and
    figure height, all in inches.

    ``scale`` is the base font size over 8 pt, ``side`` the room for the text at
    the right of the rows; ``titled``: the columns have a title above their headers."""

    left = scale * LEFT
    panel = (width - left - RIGHT - side - groups * (SEP + (columns - 2) * GAP) - (groups - 1) * GROUP) / (
        groups * columns)
    x = [left]
    for c in range(1, groups * columns):
        x.append(x[-1] + panel + (GROUP if c % columns == 0 else SEP if c % columns == 1 else GAP))
    top = scale * HEAD + (scale * 0.23 if titled else 0.0)
    height = top + 3 * panel + 2 * ROW + 0.03
    y = [height - top - panel - r * (panel + ROW) for r in range(3)]
    return x, panel, y, height


def _text_width(texts, size: float) -> float:
    """Width in inches of the widest of ``texts`` at ``size`` pt."""

    fig = Figure()
    renderer = FigureCanvasAgg(fig).get_renderer()
    return max(fig.text(0, 0, text, fontsize=size).get_window_extent(renderer).width for text in texts) / fig.dpi


def _corner(image, width: float, height: float) -> tuple:
    """Corner of a panel for a text that takes ``width`` x ``height`` of the panel
    size, measured from the corner.

    The first of CORNERS where the mean of ``image`` (peak 1) under the text is at
    most 0.02 above that of the darkest corner: top left unless the image has
    light there."""

    rows, cols = image.shape
    h, w = min(max(int(np.ceil(height * rows)), 1), rows), min(max(int(np.ceil(width * cols)), 1), cols)
    light = {}
    for side, level in CORNERS:
        part = image[:h] if level == "top" else image[rows - h:]
        light[side, level] = float((part[:, :w] if side == "left" else part[:, cols - w:]).mean())
    return next(corner for corner in CORNERS if light[corner] <= min(light.values()) + 0.02)


def _figure(data, i: int, fibres: list, fits: list, numbers: Mapping, p: Mapping, look: Mapping):
    labels = {**LABELS, **{name: name.replace("_", " ").capitalize() for name in fits}, **p["labels"]}
    columns = 1 + len(fits)
    width = p["width_in"] or (SINGLE_COLUMN if len(fibres) == 1 else DOUBLE_COLUMN)
    scale = look["font_size"] / 8.0
    # Room at the right of the last column: a gap of 0.06 in, the widest row text and 0.03 in.
    side = 0.06 + _text_width(p["rows"], scale * 6.8) + 0.03 if p["rows"] else 0.0
    x, panel, y, height = _layout(width, len(fibres), columns, scale, side, any(labels.get(f, f) for f in fibres))
    small, head = scale * min(6.5, 6.5 * panel / 0.78), scale * min(6.8, 6.8 * panel / 0.70)
    limit = float(p["diff_limit"])
    fig = plt.figure(figsize=(width, height))

    def axes(left, bottom):
        ax = fig.add_axes([left / width, bottom / height, panel / width, panel / height])
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)
        return ax

    def number(ax, row, metric, form, image=None):
        """Write a metric into the panel: top left, or with ``image`` (the measured
        image of the row, peak 1) in a corner where that image has no light."""

        if row.get(metric) in (None, ""):
            return
        text = ax.text(0.05, 0.94, "%s = %s" % (labels.get(metric, metric), form % float(row[metric])),
                       transform=ax.transAxes, ha="left", va="top", fontsize=small, color="white")
        if image is not None:
            box = text.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transAxes.inverted())
            side, level = _corner(image, box.x1, 1.0 - box.y0)
            text.set(x=0.05 if side == "left" else 0.95, y=0.94 if level == "top" else 0.06, ha=side, va=level)

    beam, centre = data["beam"][i], data["beam_centre"][i]
    beam_peak, total = max(float(np.percentile(beam, 99.9)), 1e-30), float(np.sum(beam, dtype=np.float64))
    key =(str(data["run_id"][i]), str(data["sample_id"][i]))
    signed = plt.get_cmap(look["cmap_diff"]).copy()
    signed.set_bad("white")

    for g, fibre in enumerate(fibres):
        xs = x[g * columns:(g + 1) * columns]
        mask, axis = data["mask/" + fibre].astype(bool), data["axis/" + fibre]
        real = np.maximum(data["measured/" + fibre][i].astype(np.float64), 0.0) * mask
        peak = max(float(np.percentile(real[mask], 99.9)), 1e-30)
        rows, cols = np.nonzero(mask)
        crop = (slice(max(rows.min() - 3, 0), rows.max() + 4), slice(max(cols.min() - 3, 0), cols.max() + 4))

        def beam_panel(ax, image):
            ax.imshow(image, cmap=look["cmap"], vmin=0, vmax=beam_peak)
            if p["marks"] and np.isfinite(axis).all():
                ax.add_patch(Circle(axis, float(np.hypot(*(centre - axis))), fill=False, ec="white", lw=0.6,
                                    ls=(0, (2.5, 1.5))))
                ax.plot(*axis, "+", color="white", ms=4.5, mew=0.8)
                ax.plot(*centre, "o", mfc="none", mec="white", ms=3.2, mew=0.7)
            ax.set_xlim(-0.5, image.shape[1] - 0.5)
            ax.set_ylim(image.shape[0] - 0.5, -0.5)

        beam_panel(axes(xs[0], y[0]), beam)
        axes(xs[0], y[1]).imshow((real / peak)[crop], cmap=look["cmap"], vmin=0, vmax=1)
        for c, fit in enumerate(fits, 1):
            row = numbers.get((fibre, fit) + key, {})
            light = data["light/" + fit][i].astype(np.float64)
            ax = axes(xs[c], y[0])
            beam_panel(ax, light * (total / max(float(light.sum()), 1e-300)))
            number(ax, row, "beam_rel_l2", "%.2f", beam / beam_peak)
            synthetic = data["synthetic/%s/%s" % (fibre, fit)][i].astype(np.float64)
            gain = float((real * synthetic)[mask].sum() / max((synthetic * synthetic)[mask].sum(), 1e-300))
            synthetic = gain * synthetic * mask
            ax = axes(xs[c], y[1])
            ax.imshow((synthetic / peak)[crop], cmap=look["cmap"], vmin=0, vmax=1)
            number(ax, row, "shape_rel_l2", "%.3f")
            axes(xs[c], y[2]).imshow(np.where(mask, (synthetic - real) / peak, np.nan)[crop], cmap=signed,
                                     vmin=-limit, vmax=limit)

        for c, name in enumerate(["measured", *fits]):
            fig.text((xs[c] + panel / 2) / width, (y[0] + panel + 0.035) / height, labels[name],
                     ha="center", va="bottom", fontsize=head, linespacing=1.0)
        if labels.get(fibre, fibre):
            left, right, line = xs[0] / width, (xs[-1] + panel) / width, (y[0] + panel + scale * HEAD) / height
            fig.add_artist(plt.Line2D([left, right], [line, line], color="black", lw=0.6))
            fig.text((left + right) / 2, line + 0.035 / height, labels.get(fibre, fibre), ha="center", va="bottom",
                     fontsize=scale * 7.5)

    for r, letter in enumerate("abc"):
        fig.text((x[0] - 0.035) / width, (y[r] + panel) / height, "(%s)" % letter, ha="right", va="top",
                 fontsize=look["font_size"])
    for r, text in enumerate(p["rows"] or []):
        fig.text((x[-1] + panel + 0.06) / width, (y[r] + panel / 2) / height, text, ha="left", va="center",
                 fontsize=head, linespacing=1.1)
    bars = (
        (look["cmap"], Normalize(0, 1), labels["intensity"], [0, 0.5, 1]),
        (look["cmap_diff"], Normalize(-100 * limit, 100 * limit), labels["difference"], [-100 * limit, 0, 100 * limit]),
    )
    drop = max(0.0, (panel - scale * 0.80) / 2)       # the two colour bars sit in the empty slot of row (c)
    for j, (cmap, norm, title, ticks) in enumerate(bars):
        cax = fig.add_axes([(x[0] + 0.05) / width, (y[2] + panel - drop - scale * 0.17 - scale * 0.30 * j) / height,
                            (panel - 0.10) / width, 0.045 / height])
        bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", ticks=ticks)
        bar.outline.set_linewidth(0.5)
        cax.tick_params(labelsize=scale * 6.0, length=2, width=0.5, pad=1.2, direction="out", top=False)
        cax.minorticks_off()
        cax.set_title(title, fontsize=scale * 6.5, pad=scale * 2)
    return fig
