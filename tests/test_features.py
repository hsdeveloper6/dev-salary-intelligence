"""Tree-model features (tree_features.py)."""
import pandas as pd

from salary_intel.tree_features import TreePreprocessor, groups


def fitted(X):
    pre = TreePreprocessor(drop=("OpSys",))
    F = pre.fit_transform(X.copy())
    return pre, F


def test_same_columns_at_fit_and_transform(survey):
    X, _ = survey
    pre, F = fitted(X[X.survey_year < 2026])
    G = pre.transform(X[X.survey_year == 2026].copy())
    assert G.columns.tolist() == F.columns.tolist()


def test_dropped_input_is_gone(survey):
    X, _ = survey
    pre, F = fitted(X)
    assert not any(c.startswith("OpSys") for c in pre.raw_names)


def test_unseen_country_becomes_missing_not_an_error(survey):
    X, _ = survey
    pre, _ = fitted(X)
    row = X.iloc[[0]].copy()
    row["Country_grouped"] = "Atlantis"
    assert pd.isna(pre.transform(row)["Country_grouped"].iloc[0])


def test_unseen_list_answer_is_ignored(survey):
    X, _ = survey
    pre, _ = fitted(X)
    row = X.iloc[[0]].copy()
    row["LanguageHaveWorkedWith"] = "Python;Klingon"
    out = pre.transform(row.copy())
    assert out.shape[1] == len(pre.columns)        # no new "Klingon" column
    assert out["LanguageHaveWorkedWith_Python"].iloc[0] == 1


def test_names_safe_for_lightgbm_and_unique(survey):
    X, _ = survey
    pre, F = fitted(X)
    assert len(set(F.columns)) == len(F.columns)   # C# and C++ both clean to "C": still unique
    assert all(c.replace("_", "").isalnum() for c in F.columns)


def test_groups_map_list_columns_to_their_question(survey):
    X, _ = survey
    pre, _ = fitted(X)
    g = groups(pre)
    lang_cols = [c for c, raw in zip(pre.columns, pre.raw_names)
                 if raw.startswith("LanguageHaveWorkedWith_") and raw != "LanguageHaveWorkedWith_count"]
    assert lang_cols and (g[lang_cols] == "LanguageHaveWorkedWith").all()
    assert g[pre.columns[pre.raw_names.index("Age_imputed")]] == "Age"
