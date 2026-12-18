"""Phase 3 and Phase 5 building blocks (salary_pipeline.py)."""
import numpy as np
import pandas as pd
import pytest

from salary_intel.salary_pipeline import fit_ycp, label_blanks, phase3

from conftest import fake_survey


def test_blank_is_not_asked_only_in_years_the_question_was_missing():
    X, _ = phase3(fake_survey(n=50))
    rows = X.iloc[:2].copy()
    rows["survey_year"] = [2015, 2024]     # EdLevel wasn't asked 2011-2016
    rows["EdLevel"] = np.nan
    out = label_blanks(rows)
    assert out["EdLevel"].tolist() == ["Not asked", "No answer"]


def test_phase3_rejects_unexpected_columns():
    df = fake_survey(n=20)
    df["Shoe size"] = 42
    with pytest.raises(ValueError, match="Shoe size"):
        phase3(df)


def test_phase3_log_target():
    df = fake_survey(n=20)
    _, y = phase3(df)
    assert np.allclose(np.exp(y), df["Comp_USD_Annual"])


def test_recent_model_optional_but_backup_required():
    X, _ = phase3(fake_survey(n=600))
    before_2022 = X[X.survey_year < 2022]          # like an early drift fold: no WorkExp rows
    models = fit_ycp(before_2022)
    assert models["recent"] is None and models["backup"] is not None

    no_pro_years = X.assign(YearsCodePro=np.nan)    # nothing to learn from at all
    with pytest.raises(ValueError, match="backup"):
        fit_ycp(no_pro_years)


def test_label_blanks_keeps_real_answers():
    X, _ = phase3(fake_survey(n=50))
    answered = X["Country_grouped"].iloc[:5]
    assert (label_blanks(X)["Country_grouped"].iloc[:5] == answered).all()
    assert not pd.isna(label_blanks(X)[["EdLevel", "Industry"]]).any().any()
