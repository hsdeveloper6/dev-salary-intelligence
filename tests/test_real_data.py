"""Checks on the real data and model. Skipped where they don't exist (e.g. GitHub's machines)."""
import pytest

from salary_intel.serve import DEFAULT_BUNDLE, as_form, form_differences, load_bundle, predict
from salary_intel.train_final import CSV

pytestmark = pytest.mark.skipif(not (CSV.exists() and DEFAULT_BUNDLE.exists()),
                                reason="needs combined/all_years_fixed.csv and results/deploy/model.joblib")


@pytest.fixture(scope="module")
def real():
    from salary_intel.salary_pipeline import load_csv, phase3
    X, _ = phase3(load_csv(CSV))
    return load_bundle(), X[X.survey_year == 2026].sample(100, random_state=1)


def test_form_reproduces_real_2026_answers(real):
    bundle, rows = real
    assert form_differences(bundle, rows) == []


def test_typical_us_backend_developer(real):
    bundle, rows = real
    out = predict(bundle, {"Country_grouped": "United States", "Age": 30, "YearsCode": 8,
                           "WorkExp": 5, "DevType": ["Developer, back-end"],
                           "Employment": ["Employed, full-time"]})
    assert 50_000 <= out["salary"] <= 250_000
    assert out["low"] <= out["salary"] <= out["high"]


def test_every_real_row_predicts(real):
    bundle, rows = real
    for _, r in rows.iloc[:20].iterrows():
        out = predict(bundle, as_form(r))
        assert out["low"] <= out["salary"] <= out["high"]
