"""Step 6: the model that gets deployed (LightGBM plain + 90% ranges).

    python -m salary_intel.deploy_model --tune     # part 1: pick settings (~30 min, resumable)
    python -m salary_intel.deploy_model --build    # part 2: fit and save the bundle (~5 min)

Part 1 tunes the settings the way a "fold 2027" in drift.py would: train on 2011-2025,
early-stop and score on 2026, the newest year.

Part 2 builds results/deploy/model.joblib, everything the web server needs:
  point model   TreePreprocessor + LightGBM refit on ALL years (2011-2026) with the tuned
                settings and the tree count frozen in part 1 (same convention as
                train_trees --test). The newest data matters: drift showed each extra year of
                age costs about 0.011 RMSE.
  90% range     CQR as in step 4, set up like a drift fold: quantile models (5% and 95%) are
                trained on 2011-2025 with their own preprocessor; 2026 is split in half
                (intervals.split_validation), one half for early stopping, the other half
                only for calibration. The calibration half is never trained on, which keeps
                the coverage promise honest. Drift showed this "calibrate on last year"
                recipe covers 88-91% of the following year.

Only the plain variant is tuned: across the 7 drift years, picking plain vs detrended on
validation gave no gain over always using plain (0.6455 vs 0.6463 average test RMSE).

Every finished trial is appended to results/deploy/lgbm_trials.csv, so a rerun skips what
is done. The draws are seeded (42 x 30, then 43 x 30, as in Run A), so a resumed run gives
the same result as an uninterrupted one.
"""
import argparse
import datetime
import json
import platform
import time

import joblib
import lightgbm as lgb
import sklearn

import numpy as np
import pandas as pd

from salary_intel.evaluate import DROP
from salary_intel.intervals import build_intervals, check, quantile_model, split_validation
from salary_intel.salary_pipeline import load_csv, phase3
from salary_intel.train_final import CSV, ui_options
from salary_intel.train_trees import LGBM, RESULTS, YearTrend, best_settings, draw_params, run_trials
from salary_intel.tree_features import TreePreprocessor

OUT = RESULTS / "deploy"
VAL_YEAR = 2026                       # newest year: picks the settings, never trained on here
SEARCHES = [(1, 30, 42), (2, 30, 43)]  # (search id, trials, seed): Run A's 60 LightGBM draws
VARIANTS = ["plain"]
LEVEL, QUANTILES = 90, (0.05, 0.95)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def tune():
    params_path = OUT / "lgbm_params.json"
    if params_path.exists():
        log(f"settings already saved in {params_path}")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    X, y = phase3(load_csv(CSV))
    tr, va = X["survey_year"] < VAL_YEAR, X["survey_year"] == VAL_YEAR
    assert not (tr & va).any() and X.loc[tr, "survey_year"].max() == VAL_YEAR - 1
    pre = TreePreprocessor(drop=DROP)                 # fit on 2011-2025 only: no 2026 leakage
    F_tr = pre.fit_transform(X[tr].copy())
    F_va = pre.transform(X[va].copy())
    y_tr, y_va = np.asarray(y[tr], float), np.asarray(y[va], float)
    trend = YearTrend().fit(F_tr["survey_year"], y_tr)  # unused by plain; run_trials expects it
    log(f"train {len(y_tr):,} rows (2011-{VAL_YEAR - 1}), validate {len(y_va):,} ({VAL_YEAR}); "
        f"{F_tr.shape[1]} features ({time.time() - t0:.0f}s)")

    trials_path = OUT / "lgbm_trials.csv"
    prev = pd.read_csv(trials_path) if trials_path.exists() else pd.DataFrame()
    done = set(zip(prev.variant, prev.search, prev.trial)) if len(prev) else set()
    if done:
        log(f"resuming: {len(done)} trials already saved")

    def save(row):                                    # one line per finished trial
        pd.DataFrame([row]).to_csv(trials_path, mode="a", index=False,
                                   header=not trials_path.exists())

    for search, n, seed in SEARCHES:
        run_trials(LGBM, F_tr, y_tr, F_va, y_va, trend, draw_params(LGBM.SPACE, n, seed),
                   search, f"deploy s{search}", done, save, variants=VARIANTS)

    hist = pd.read_csv(trials_path)
    best = best_settings(hist, LGBM.SPACE, VARIANTS)["plain"]
    frozen = {"model": "lgbm", "variant": "plain", "train_years": [2011, VAL_YEAR - 1],
              "val_year": VAL_YEAR, "trials": len(hist), "fixed": LGBM.FIXED, **best}
    params_path.write_text(json.dumps(frozen, indent=2))
    log(f"done in {(time.time() - t0) / 60:.1f} min: val RMSE {best['val_rmse']:.4f} on "
        f"{VAL_YEAR}, {best['n_trees']} trees, {best['params']} -> {params_path}")


def build():
    """Load the data and the part-1 settings, then build results/deploy/model.joblib."""
    params_path = OUT / "lgbm_params.json"
    if not params_path.exists():
        raise SystemExit("run --tune first (needs results/deploy/lgbm_params.json)")
    tuned = json.loads(params_path.read_text())
    X, y = phase3(load_csv(CSV))
    build_bundle(X, y, tuned["params"], tuned["n_trees"], OUT, val_rmse=tuned["val_rmse"])


def build_bundle(X, y, params, n_trees, out_dir, val_rmse=None, val_year=VAL_YEAR):
    """Fit the point model and the 90% range on X/y; save out_dir/model.joblib; return its path.

    Takes the data as arguments (instead of loading the CSV) so tests can run it on a small
    fake survey. val_rmse is only recorded in the metadata.
    """
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = out_dir / "model.joblib"
    for old in out_dir.glob("lgbm_q*_deploy.txt"):   # quantile_model reuses saved files: start fresh
        old.unlink()
    y = np.asarray(y, float)
    years = X["survey_year"].to_numpy()

    # 1. Point model: every year.
    pre_point = TreePreprocessor(drop=DROP)
    F_all = pre_point.fit_transform(X.copy())
    point, _ = LGBM.fit(params, F_all, y, n_trees=n_trees)
    log(f"point model: {len(y):,} rows ({years.min()}-{years.max()}), {F_all.shape[1]} features, "
        f"{n_trees} trees ({time.time() - t0:.0f}s)")

    # 2. 90% range: train 2011-2025, stop on half of 2026, calibrate on the other half.
    tr, va = years < val_year, years == val_year
    pre_range = TreePreprocessor(drop=DROP)
    F_tr = pre_range.fit_transform(X[tr].copy())
    F_va = pre_range.transform(X[va].copy())
    y_va = y[va]
    stop, cal = split_validation(len(y_va))
    lo_m, hi_m = (quantile_model("deploy", q, params, F_tr, y[tr], F_va.iloc[stop], y_va[stop],
                                 out_dir=out_dir) for q in QUANTILES)
    F_cal, y_cal = F_va.iloc[cal], y_va[cal]
    lo_cal, hi_cal = lo_m.predict(F_cal), hi_m.predict(F_cal)
    p_cal = point.predict(pre_point.transform(X[va].iloc[cal].copy()))
    iv, cuts = build_intervals(LEVEL, lo_cal, hi_cal, p_cal, y_cal, lo_cal, hi_cal, p_cal)
    low, high = iv["cqr"]
    coverage = float(np.mean((y_cal >= low) & (y_cal <= high)))
    raw = float(np.mean((y_cal >= lo_cal) & (y_cal <= hi_cal)))
    inside = float(np.mean((p_cal >= low) & (p_cal <= high)))
    check(f"calibration coverage >= {LEVEL}% (true by construction)", coverage >= LEVEL / 100,
          f"({coverage:.3f}; raw quantiles {raw:.3f}, correction {cuts['cqr']:+.3f} log)")
    check("range low <= high", bool(np.all(low <= high)))
    log(f"range: {len(stop):,} rows to stop, {len(cal):,} to calibrate; mean width "
        f"{np.mean(high - low):.3f} log (x{np.exp(np.median(high - low)):.1f} typical); "
        f"point estimate inside the range for {inside:.1%} of calibration rows")

    # 3. Save. Boosters go in as text (LightGBM's own format), so loading needs no pickle
    #    of LightGBM internals. The preprocessors are pickled, so the server should use the
    #    same pandas / scikit-learn versions (recorded below).
    bundle = {
        "pre_point": pre_point, "point": point.model_to_string(),
        "pre_range": pre_range, "low": lo_m.model_to_string(), "high": hi_m.model_to_string(),
        "cqr_cut": float(cuts["cqr"]), "level": LEVEL,
        "options": ui_options(X, pre_point),
        "defaults": {"Country_grouped": X["Country_grouped"].mode()[0]},
        "y_mean": float(np.mean(y)),
        "meta": {"model": "LightGBM plain", "params": params, "n_trees": n_trees,
                 "point_years": [int(years.min()), int(years.max())],
                 "range_train_years": [int(years.min()), val_year - 1],
                 "val_year": val_year, "val_rmse": val_rmse,
                 "calibration_coverage": coverage, "calibration_rows": len(cal),
                 "built": datetime.date.today().isoformat(),
                 "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                              "numpy": np.__version__, "scikit-learn": sklearn.__version__,
                              "lightgbm": lgb.__version__}},
    }
    joblib.dump(bundle, bundle_path, compress=3)

    # 4. Reload and replay: the saved file must give the same numbers as the objects above.
    b = joblib.load(bundle_path)
    rows = X[va].iloc[cal[:200]].copy()          # (fewer if the calibration half is small)
    again = lgb.Booster(model_str=b["point"]).predict(b["pre_point"].transform(rows.copy()))
    lo2 = lgb.Booster(model_str=b["low"]).predict(b["pre_range"].transform(rows.copy()))
    check("reloaded bundle reproduces predictions",
          np.allclose(again, p_cal[:200]) and np.allclose(lo2, lo_cal[:200]))
    log(f"saved {bundle_path} ({bundle_path.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f}s")
    return bundle_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true", help="pick settings on 2026 (resumable)")
    ap.add_argument("--build", action="store_true", help="fit on all years, save the bundle")
    args = ap.parse_args()
    if args.tune:
        tune()
    if args.build:
        build()
    if not (args.tune or args.build):
        ap.print_help()


if __name__ == "__main__":
    main()
