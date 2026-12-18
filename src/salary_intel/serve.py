"""Step 6: model logic for the web server (no web code here, so tests can call it directly).

    python -m salary_intel.serve --check    # form round trip on real 2026 rows (~30 s)

The web server (app/main.py) calls three functions:
  load_bundle(path)        read results/deploy/model.joblib (built by deploy_model --build)
  check_answers(b, form)   answers that aren't on the form's option lists
  predict(b, form)         salary, 90% range, what moved the estimate, estimated pro years

How a prediction is made:
  1. build_row turns the form into a one-row table that looks like a 2026 survey answer
     (survey_year 2026; YearsCodePro blank, estimated from WorkExp like real 2026 rows).
  2. Point estimate: the all-years TreePreprocessor + LightGBM, then exp().
  3. 90% range (CQR): the 5% and 95% models (trained 2011-2025, own preprocessor), each
     moved out by the cutoff calibrated on 2026; widened if needed to contain the estimate.
  4. What moved it: LightGBM's built-in SHAP values (pred_contrib=True). They add up exactly
     to the prediction: base value (the average prediction) + one number per column. The
     columns are summed per question and shown as % vs the average.
"""
import argparse
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn

from salary_intel.salary_pipeline import CAT_COLS, FEATURES, GROUP_LABELS, LIST_COLS, label_blanks
from salary_intel.tree_features import groups

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUNDLE = ROOT / "results" / "deploy" / "model.joblib"
YEAR = 2026                              # predict at current pay levels
HIDDEN = {"No answer", "Not asked"}      # labels for blanks, never offered on the form
NUMBER_FIELDS = ["Age", "YearsCode", "WorkExp", "OrgSize"]
TOP_FACTORS = 8


def load_bundle(path=DEFAULT_BUNDLE):
    b = joblib.load(path)
    for name in ("point", "low", "high"):        # boosters are stored as LightGBM text
        b[name] = lgb.Booster(model_str=b[name])
    installed = {"pandas": pd.__version__, "numpy": np.__version__,
                 "scikit-learn": sklearn.__version__, "lightgbm": lgb.__version__}
    for lib, built in b["meta"]["versions"].items():
        if lib in installed and installed[lib] != built:
            warnings.warn(f"{lib} {installed[lib]} installed, bundle built with {built}")
    grp = groups(b["pre_point"]).replace({"LanguageHaveWorkedWith_count": "LanguageHaveWorkedWith"})
    b["groups"] = grp.to_numpy()
    return b


def build_row(form):
    """The form as a one-row 2026 survey answer, blanks labelled like the training data."""
    def num(key):
        v = form.get(key)
        return np.nan if v in (None, "") else float(v)

    langs = form.get("LanguageHaveWorkedWith") or []
    row = {"survey_year": YEAR, **{k: num(k) for k in NUMBER_FIELDS},
           "YearsCodePro": np.nan,              # 2026 didn't ask it: estimated from WorkExp
           "LanguageHaveWorkedWith_count": len(langs) if langs else np.nan}
    for c in CAT_COLS:
        row[c] = form.get(c) or np.nan
    for c in LIST_COLS:
        picks = form.get(c) or []
        row[c] = ";".join(picks) if picks else np.nan
    df = pd.DataFrame([row])[FEATURES]
    df[CAT_COLS + LIST_COLS] = df[CAT_COLS + LIST_COLS].astype(object)   # blanks stay text
    return label_blanks(df)


def check_answers(b, form):
    """Messages for answers that aren't options on the form (e.g. a misspelled country)."""
    bad = []
    for c in CAT_COLS + ["OrgSize"]:
        v = form.get(c)
        if v not in (None, "") and v not in b["options"][c]:
            bad.append(f"{c}: unknown answer {v!r}")
    for c in LIST_COLS:
        if c not in b["options"]:                # dropped input (OpSys)
            if form.get(c):
                bad.append(f"{c}: not used by this model")
            continue
        unknown = [v for v in form.get(c) or [] if v not in b["options"][c]]
        if unknown:
            bad.append(f"{c}: unknown answer(s) {unknown}")
    return bad


def explain(b, F):
    """Per-question contributions (log scale) and the base value, for one row."""
    contrib = b["point"].predict(F, pred_contrib=True)[0]
    base, cols = float(contrib[-1]), contrib[:-1]
    per_question = pd.Series(cols).groupby(b["groups"]).sum()
    return per_question, base


def predict(b, form):
    X = build_row(form)
    F = b["pre_point"].transform(X.copy())
    log_pred = float(b["point"].predict(F)[0])

    G = b["pre_range"].transform(X.copy())
    cut = b["cqr_cut"]
    lo = float(b["low"].predict(G)[0]) - cut
    hi = float(b["high"].predict(G)[0]) + cut
    lo, hi = min(lo, hi, log_pred), max(lo, hi, log_pred)   # always contains the estimate

    per_question, base = explain(b, F)
    assert abs(base + per_question.sum() - log_pred) < 1e-6, "SHAP values must add up"
    top = per_question[per_question.abs() > 1e-4].sort_values(key=abs, ascending=False)
    factors = [{"label": GROUP_LABELS.get(k, k), "pct": round(float(np.expm1(v)) * 100, 1)}
               for k, v in top.head(TOP_FACTORS).items()]

    ycp = float(b["pre_point"]._phase5(X)["YearsCodePro"].iloc[0])
    return {"salary": round(float(np.exp(log_pred)), -2),
            "low": round(float(np.exp(lo)), -2), "high": round(float(np.exp(hi)), -2),
            "level": b["level"], "average": round(float(np.exp(base)), -2),
            "yearsCodePro": None if np.isnan(ycp) else round(ycp, 1),
            "factors": factors}


# ---------------------------------------------------------------- round-trip check
def as_form(row):
    """A real survey row as the dict the browser would send."""
    form = {}
    for c in NUMBER_FIELDS:
        v = row[c]
        form[c] = None if pd.isna(v) else float(v)
    for c in CAT_COLS:
        form[c] = None if row[c] in HIDDEN else row[c]
    for c in LIST_COLS:
        form[c] = [] if row[c] in HIDDEN else str(row[c]).split(";")
    return form


def form_differences(b, real):
    """Model features that differ between real rows and the same rows sent through the form.

    Returns [(column, rows that differ)]; empty means the form reproduces the real rows.
    """
    pre = b["pre_point"]
    direct = pre.transform(real.copy())
    via_form = pd.concat([pre.transform(build_row(as_form(r))) for _, r in real.iterrows()])
    via_form.index = direct.index
    diff = []
    for c in direct.columns:
        a, f = direct[c], via_form[c]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(f):
            # Numbers computed by a regression (estimated professional years) can differ in
            # the ~16th digit between one row and a batch on some CPUs: compare to 1e-9.
            a, f = a.to_numpy(float), f.to_numpy(float)
            same = np.isclose(a, f, rtol=1e-9, atol=1e-9, equal_nan=True)
        else:                                       # text / categories: exact
            a, f = a.astype(object), f.astype(object)
            same = (a.isna() & f.isna()) | (a == f)    # blank == blank (pandas says NaN != NaN)
            same = same.to_numpy()
        if not same.all():
            diff.append((c, int((~same).sum())))
    return diff


def shap_gap(b, F):
    """Largest |base + contributions - prediction| over the rows of F (should be ~0)."""
    return max(abs(sum(explain(b, F.iloc[[i]])[0]) + explain(b, F.iloc[[i]])[1]
                   - b["point"].predict(F.iloc[[i]])[0]) for i in range(len(F)))


def round_trip(n=500, seed=0):
    from salary_intel.salary_pipeline import load_csv, phase3
    from salary_intel.train_final import CSV
    b = load_bundle()
    X, _ = phase3(load_csv(CSV))
    real = X[X.survey_year == YEAR].sample(n, random_state=seed)
    diff = form_differences(b, real)
    print(f"round trip on {n} real {YEAR} rows: {len(diff)} features differ {diff[:10]}")
    if diff:
        raise SystemExit("check failed: the form does not reproduce real rows")
    gap = shap_gap(b, b["pre_point"].transform(real.iloc[:20].copy()))
    print(f"SHAP values add up to the prediction: largest gap {gap:.1e}")
    print("example:", predict(b, as_form(real.iloc[0])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="form round trip on real rows")
    if ap.parse_args().check:
        round_trip()
    else:
        ap.print_help()
