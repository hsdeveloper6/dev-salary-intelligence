"""Shared test setup ("fixtures").

GitHub's test machines have neither the survey data nor the model file (both are kept out of
git on purpose), so most tests run on a small FAKE survey: same 19 columns, made-up values,
years 2016-2026 so every pipeline step has the rows it needs:
  2016 + 2018   age donors (Age is filled for 2017 rows from these years)
  2017-2024     YearsCodePro answered (the professional-years regressions learn from these)
  2022-2026     WorkExp answered ("recent" regression; 2025-2026 YearsCodePro is estimated)
A tiny model bundle is built from it with the real build code (deploy_model.build_bundle),
just with small trees, so it takes seconds.
"""
import numpy as np
import pandas as pd
import pytest

from salary_intel.salary_pipeline import phase3

COUNTRIES = {"United States": 0.9, "Germany": 0.4, "India": -0.9, "Brazil": -0.5}
LANGS = ["Python", "SQL", "JavaScript", "C#", "C++", "Go"]   # C# / C++ test name cleaning
TINY_PARAMS = dict(num_leaves=7, min_child_samples=10, feature_fraction=0.9,
                   bagging_fraction=1.0, lambda_l2=1.0)
TINY_TREES = 30


def _pick_list(rng, vocab, p_blank=0.1):
    if rng.random() < p_blank:
        return np.nan
    k = rng.integers(1, min(3, len(vocab)) + 1)
    return ";".join(rng.choice(vocab, size=k, replace=False))


def fake_survey(n=1500, seed=0):
    """A raw-like table (blanks are NaN, as load_csv gives) with a salary column."""
    rng = np.random.default_rng(seed)
    years = rng.integers(2016, 2027, size=n)
    rows = []
    for yr in years:
        yc = float(rng.integers(1, 30))
        country = rng.choice(list(COUNTRIES))
        langs = _pick_list(rng, LANGS)
        row = {
            "survey_year": int(yr),
            "Age": np.nan if (yr == 2017 and rng.random() < 0.5) else float(18 + yc + rng.integers(0, 10)),
            "YearsCode": yc,
            "YearsCodePro": float(rng.integers(0, int(yc) + 1)) if 2017 <= yr <= 2024 else np.nan,
            "WorkExp": float(rng.integers(0, int(yc) + 1)) if yr >= 2022 else np.nan,
            "OrgSize": rng.choice([10.0, 60.0, 300.0, 3000.0, 15000.0, np.nan]),
            "LanguageHaveWorkedWith_count": np.nan if pd.isna(langs) else len(langs.split(";")),
            "EdLevel": rng.choice(["Bachelor's degree", "Master's degree", None]),
            "Employment": _pick_list(rng, ["Employed, full-time", "Employed, part-time"]),
            "Industry": rng.choice(["Software", "Finance", None]),
            "RemoteWork": rng.choice(["Remote", "Hybrid", "In-person"]),
            "LearnCode": _pick_list(rng, ["Books", "School", "Online courses"]),
            "OpSys": _pick_list(rng, ["Windows", "MacOS", "Linux"]),
            "MainBranch": rng.choice(["I am a developer by profession", None]),
            "LanguageWantToWorkWith": _pick_list(rng, LANGS),
            "PurchaseInfluence": rng.choice(["I have little influence", "I have a great deal of influence"]),
            "DevType": _pick_list(rng, ["Developer, back-end", "Developer, front-end", "Data scientist"]),
            "LanguageHaveWorkedWith": langs,
            "Country_grouped": country,
        }
        log_pay = 10.6 + COUNTRIES[country] + 0.03 * yc + 0.02 * (yr - 2016) + rng.normal(0, 0.5)
        row["Comp_USD_Annual"] = float(np.exp(log_pay))
        rows.append(row)
    df = pd.DataFrame(rows)
    text = df.columns.difference(["survey_year", "Age", "YearsCode", "YearsCodePro", "WorkExp",
                                  "OrgSize", "LanguageHaveWorkedWith_count", "Comp_USD_Annual"])
    df[text] = df[text].astype(object).where(df[text].notna(), np.nan)
    return df


@pytest.fixture(scope="session")
def survey():
    """The fake survey after phase3: (X, y) with blanks labelled."""
    return phase3(fake_survey())


@pytest.fixture(scope="session")
def bundle_path(survey, tmp_path_factory):
    """A tiny bundle built once per test run, with the same code as the real one."""
    from salary_intel.deploy_model import build_bundle
    X, y = survey
    return build_bundle(X, y, TINY_PARAMS, TINY_TREES, tmp_path_factory.mktemp("bundle"),
                        val_rmse=0.5)


@pytest.fixture(scope="session")
def bundle(bundle_path):
    from salary_intel.serve import load_bundle
    return load_bundle(bundle_path)


@pytest.fixture
def full_form():
    """A complete, valid profile, as the browser would send it."""
    return {"Country_grouped": "Germany", "Age": 30, "YearsCode": 8, "WorkExp": 5,
            "OrgSize": 300.0, "EdLevel": "Bachelor's degree", "Industry": "Software",
            "RemoteWork": "Remote", "MainBranch": "I am a developer by profession",
            "PurchaseInfluence": "I have little influence",
            "DevType": ["Developer, back-end"], "LearnCode": ["Books"],
            "LanguageHaveWorkedWith": ["Python", "SQL"], "LanguageWantToWorkWith": ["Go"],
            "Employment": ["Employed, full-time"]}
