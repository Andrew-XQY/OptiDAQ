"""Cam1 crop corrections respect measured sensor space and both clearance policies."""
import numpy as np
import pytest

from optidaq.daq import lab_optics_imaging as imaging


SURVEY = [0, 0, 448, 448]
CROP = [64, 64, 256, 256]


def measured_edge(monkeypatch, *, left=12.9, top=48, rms=5):
    radius = 80
    monkeypatch.setattr(imaging, "_fit_fibre", lambda *_: {
        "radius_px": radius,
        "center_sensor_xy": [CROP[0] + left + radius, CROP[1] + top + radius],
        "threshold_fits": [{"edge_fit_rms_px": rms, "threshold_dn": 10}],
        "fit_allowance_px": 8 + rms,
    })


def image(roi):
    return np.zeros((roi[3], roi[2]), dtype=np.float32)


def test_live_clearance_expands_only_tight_edge_and_requires_new_measurement(monkeypatch):
    measured_edge(monkeypatch)
    with pytest.raises(imaging.FibreCropAdjustment) as error:
        imaging.fibre(image(CROP), CROP, 16, verify_only=True, survey_roi=SURVEY)
    fixed = error.value.roi_xywh
    assert error.value.sides == ("left",)
    assert fixed == [56, 64, 264, 256]
    result = imaging.fibre(image(fixed), fixed, 16, verify_only=True, survey_roi=SURVEY)
    assert result["passed"]
    assert result["min_clearance_px"] == pytest.approx(20.9)


def test_growth_resolves_different_shortfalls_in_one_apply(monkeypatch):
    measured_edge(monkeypatch, left=12.9, top=5)
    with pytest.raises(imaging.FibreCropAdjustment) as error:
        imaging.fibre(image(CROP), CROP, 16, verify_only=True, survey_roi=SURVEY)
    assert error.value.sides == ("left", "top")
    assert error.value.roi_xywh == [56, 48, 264, 272]


def test_refit_of_shifted_native_fibre_expands_right_edge_once():
    survey = [0, 0, 512, 512]

    def disc(roi, cx):
        x, y, w, h = roi
        yy, xx = np.ogrid[y:y+h, x:x+w]
        return 1000.0 * ((xx-cx)**2 + (yy-255.0)**2 < 162**2)

    crop = imaging.fibre(disc(survey, 255), survey, 16)["roi_xywh"]
    with pytest.raises(imaging.FibreCropAdjustment) as error:
        imaging.fibre(disc(crop, 265), crop, 16, verify_only=True, survey_roi=survey)
    fixed = error.value.roi_xywh
    assert error.value.sides == ("right",)
    assert fixed == [crop[0], crop[1], crop[2] + 8, crop[3]]
    result = imaging.fibre(disc(fixed, 265), fixed, 16, verify_only=True, survey_roi=survey)
    assert result["min_clearance_px"] >= 16


def test_fit_allowance_equality_requires_one_grid_step(monkeypatch):
    measured_edge(monkeypatch, left=16, rms=8)
    proposal = imaging.fibre(image(SURVEY), SURVEY, 16)
    assert proposal["roi_xywh"][0] == 56
    with pytest.raises(imaging.FibreCropAdjustment) as error:
        imaging.fibre(image(CROP), CROP, 16, verify_only=True, survey_roi=SURVEY)
    assert error.value.roi_xywh == [56, 64, 264, 256]
    measured_edge(monkeypatch, left=16, rms=5)
    assert imaging.fibre(image(CROP), CROP, 16, verify_only=True, survey_roi=SURVEY)["passed"]


def test_visible_border_never_passes_from_fit_clearance_alone(monkeypatch):
    measured_edge(monkeypatch, left=32)
    cropped = image(CROP)
    cropped[32:48, -3:] = 100
    with pytest.raises(imaging.FibreCropAdjustment) as error:
        imaging.fibre(cropped, CROP, 16, verify_only=True, survey_roi=SURVEY)
    assert error.value.sides == ("right",)
    assert error.value.roi_xywh == [64, 64, 264, 256]


def test_sensor_edge_unknown_window_and_bad_fits_still_hold(monkeypatch):
    measured_edge(monkeypatch)
    with pytest.raises(ValueError, match="exceeds measured survey"):
        imaging.fibre(image(CROP), CROP, 16, verify_only=True, survey_roi=CROP)
    with pytest.raises(ValueError, match="outside the measured survey"):
        imaging.fibre(image(CROP), CROP, 16, verify_only=True, survey_roi=[72, 64, 248, 256])
    with pytest.raises(ValueError, match="too close"):
        imaging.fibre(image(CROP), CROP, 16, verify_only=True)
    measured_edge(monkeypatch, rms=25)
    with pytest.raises(ValueError, match="well-constrained"):
        imaging.fibre(image(CROP), CROP, 16, verify_only=True, survey_roi=SURVEY)
