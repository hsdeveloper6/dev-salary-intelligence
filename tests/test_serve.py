"""Model logic behind the web server (serve.py), on the tiny bundle."""
import joblib
import numpy as np
import pytest

from salary_intel.serve import (build_row, check_answers, form_differences, load_bundle, predict,
                                shap_gap)


def test_build_row_looks_like_a_2026_answer():
    row = build_row({"Age": 30, "Country_grouped": "Germany"})
    assert row["survey_year"].iloc[0] == 2026
    assert np.isnan(row["YearsCodePro"].iloc[0])          # 2026 didn't ask: estimated later
    assert row["EdLevel"].iloc[0] == "No answer"           # blank -> labelled like training
    assert row["OpSys"].iloc[0] == "Not asked"             # OS wasn't asked in 2026


def test_check_answers_flags_unknown_answers(bundle):
    assert check_answers(bundle, {"Country_grouped": "Germany"}) == []
    bad = check_answers(bundle, {"Country_grouped": "Atlantis", "OrgSize": 42.0,
                                 "LanguageHaveWorkedWith": ["Python", "Klingon"]})
    assert len(bad) == 3 and "Klingon" in bad[2]


def test_prediction_is_inside_its_range(bundle, full_form):
    out = predict(bundle, full_form)
    assert out["low"] <= out["salary"] <= out["high"]
    assert out["level"] == 90
    assert 0 < len(out["factors"]) <= 8


def test_empty_profile_still_predicts(bundle):
    out = predict(bundle, {})
    assert out["low"] <= out["salary"] <= out["high"]


def test_shap_values_add_up_to_the_prediction(bundle, survey):
    X, _ = survey
    F = bundle["pre_point"].transform(X.iloc[:20].copy())
    assert shap_gap(bundle, F) < 1e-6


def test_form_reproduces_real_rows(bundle, survey):
    X, _ = survey
    assert form_differences(bundle, X[X.survey_year == 2026].iloc[:50]) == []


def test_warns_when_library_versions_differ(bundle_path, tmp_path):
    raw = joblib.load(bundle_path)
    raw["meta"]["versions"]["lightgbm"] = "0.0.1"
    joblib.dump(raw, tmp_path / "old.joblib")
    with pytest.warns(UserWarning, match="lightgbm"):
        load_bundle(tmp_path / "old.joblib")


def test_range_is_widened_to_contain_the_estimate(bundle, full_form):
    # A calibration cutoff of -5 shrinks (and flips) the raw range so it can't contain the
    # estimate; predict must still return low <= salary <= high.
    squeezed = {**bundle, "cqr_cut": -5.0}
    out = predict(squeezed, full_form)
    assert out["low"] <= out["salary"] <= out["high"]
