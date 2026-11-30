"""Step 6: the model that gets deployed (LightGBM plain + 90% ranges).

    python -m salary_intel.deploy_model --tune     # part 1: pick settings (~25-40 min, resumable)

Part 1 (this file so far) tunes the settings the way a "fold 2027" in drift.py would:
train on 2011-2025, early-stop and score on 2026, the newest year. A later part refits on
all years with these settings and adds the 90% range models.

Only the plain variant is tuned: across the 7 drift years, picking plain vs detrended on
validation gave no gain over always using plain (0.6455 vs 0.6463 average test RMSE).

Every finished trial is appended to results/deploy/lgbm_trials.csv, so a rerun skips what
is done. The draws are seeded (42 x 30, then 43 x 30, as in Run A), so a resumed run gives
the same result as an uninterrupted one.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from salary_intel.evaluate import DROP
from salary_intel.salary_pipeline import load_csv, phase3
from salary_intel.train_final import CSV
from salary_intel.train_trees import LGBM, RESULTS, YearTrend, best_settings, draw_params, run_trials
from salary_intel.tree_features import TreePreprocessor

OUT = RESULTS / "deploy"
VAL_YEAR = 2026                       # newest year: picks the settings, never trained on here
SEARCHES = [(1, 30, 42), (2, 30, 43)]  # (search id, trials, seed): Run A's 60 LightGBM draws
VARIANTS = ["plain"]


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true", help="pick settings on 2026 (resumable)")
    args = ap.parse_args()
    if args.tune:
        tune()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
