"""Shared evaluation code: the two splits, the metrics, and the elastic net.

Every model (elastic net, LightGBM, CatBoost) is scored with these same
functions, so comparisons are fair:
  * make_splits() reproduces the notebooks' Run A / Run B rows exactly.
  * metrics() is phase9.ipynb's scoring (cell 5), plus a mean-error column.
  * DROP lists inputs every model leaves out (see below).
  * elastic_net_search() searches alpha and l1_ratio on validation;
    elastic_net_reference() refits the chosen elastic net on all training rows.

    python -m salary_intel.evaluate --csv combined/all_years_fixed_original.csv
        phase9 reproduction: the notebooks' frozen settings on the original data.
    python -m salary_intel.evaluate --search --run A [--csv ...] [--keep-all] [--sample 50000]
        validation search -> results/enet_params_A.json (test set not touched).
        Default: full training set. --sample 50000 is the notebooks' faster
        procedure, kept because it reproduces their frozen settings exactly.
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_squared_error, median_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from salary_intel.salary_pipeline import SalaryPreprocessor, rescale

# Frozen Phase 7 choices (enet_rescaled). Both alphas are points on the
# notebooks' grid np.logspace(0, -4, 15); use the exact values, not rounded ones.
ENET = {
    "A": dict(alpha=float(np.logspace(0, -4, 15)[10]), l1_ratio=0.95, max_iter=5000),   # 0.00139
    "B": dict(alpha=float(np.logspace(0, -4, 15)[11]), l1_ratio=0.99, max_iter=10000),  # 0.00072
}
# Inputs every model leaves out. The OS question wasn't asked in 2026, so
# "OpSys = Not asked" is true only for 2017 and 2026: models treated every 2026
# respondent like a 2017 one (SHAP: about -9% on every 2026 prediction).
DROP = ("OpSys",)
RESULTS = Path(__file__).resolve().parents[2] / "results"
# Search grid. CURRENTmodeling.ipynb began a full-data search over it (cells 54-55) but
# its extension below 1e-4 never finished, so the team switched to a 50k-row sample
# (V2_CURRENTmodeling-Copy1 = Run A, V3_RUNB_CURRENTmodeling = Run B, cell 55), which
# produced the frozen settings. The search here does the full-data version by default.
L1_RATIOS = [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99]
ALPHAS = np.concatenate([np.logspace(0, -4, 15), np.logspace(-4, -6, 9)[1:]])  # 1 -> 1e-6
# phase9.ipynb test results, which elastic_net_reference() must reproduce
PHASE9_TEST = {"A": dict(rmse=0.78228, r2=0.41942, median_abs_err=28563.53),
               "B": dict(rmse=0.65379, r2=0.61326, median_abs_err=14103.88)}


def make_splits(X, y, run):
    """Return (X_train, X_val, X_test, y_train, y_val, y_test), as in the notebooks.

    Run A: train 2011-2024, validate 2025, test 2026 (CURRENTmodeling.ipynb).
    Run B: random 70/15/15, stratified by year, random_state=42
           (V3_RUNB_CURRENTmodeling.ipynb cell 22: test split first, then validation).
    """
    if run == "A":
        tr, va, te = (X["survey_year"] <= 2024, X["survey_year"] == 2025,
                      X["survey_year"] == 2026)
        return X[tr].copy(), X[va].copy(), X[te].copy(), y[tr], y[va], y[te]
    if run == "B":
        X_tmp, X_test, y_tmp, y_test = train_test_split(
            X, y, test_size=0.15, random_state=42, stratify=X["survey_year"])
        X_train, X_val, y_train, y_val = train_test_split(
            X_tmp, y_tmp, test_size=0.15 / 0.85, random_state=42,
            stratify=X_tmp["survey_year"])
        return X_train, X_val, X_test, y_train, y_val, y_test
    raise ValueError(f"run must be 'A' or 'B', got {run!r}")


def metrics(y_true_log, y_pred_log):
    """phase9's metrics, plus mean error (predicted - actual, in log units).

    A negative mean error means the model guesses too low on average. That is
    how missing wage growth (the tree year trap) shows up.
    """
    t = np.asarray(y_true_log, dtype=float).ravel()
    p = np.asarray(y_pred_log, dtype=float).ravel()
    return {
        "rmse_log": float(np.sqrt(mean_squared_error(t, p))),
        "r2_log": float(r2_score(t, p)),
        "median_abs_err_usd": float(median_absolute_error(np.exp(t), np.exp(p))),
        "mean_err_log": float(np.mean(p - t)),
    }


def enet_settings(run):
    """Settings chosen by elastic_net_search() if saved, else the notebooks' frozen ones."""
    p = RESULTS / f"enet_params_{run}.json"
    if p.exists():
        d = json.loads(p.read_text())
        return dict(alpha=d["alpha"], l1_ratio=d["l1_ratio"],
                    max_iter=d.get("max_iter") or ENET[run]["max_iter"])
    return ENET[run]


def elastic_net_reference(X_train, X_val, X_test, y_train, run, cfg=None, drop=()):
    """Refit an elastic net (default: the frozen Phase 7 one); return (val, test) log predictions.

    The preprocessor is fit on training rows only, then applied to validation
    and then test, in that order (the order matters: 2017 age imputation draws
    from one random-number stream).
    """
    cfg = cfg or ENET[run]
    pre = SalaryPreprocessor(drop=drop)
    Xt_tr = pre.fit_transform(X_train.copy())
    Xt_va = pre.transform(X_val.copy())
    Xt_te = pre.transform(X_test.copy())
    model = ElasticNet(alpha=cfg["alpha"], l1_ratio=cfg["l1_ratio"],
                       max_iter=cfg["max_iter"], tol=1e-4)
    model.fit(sparse.csc_matrix(Xt_tr), y_train)
    coef, b0, _ = rescale(model, Xt_tr, y_train)
    return np.asarray(Xt_va @ coef).ravel() + b0, np.asarray(Xt_te @ coef).ravel() + b0


FULL_MAX_ITER = 10000   # full-data fits at tiny alphas need more passes than 5000
# Full-data early stop. Alphas below 1e-4 are slow (the fit is nearly unpenalized and
# coordinate descent crawls) and can barely help: as alpha -> 0 the model becomes plain
# least squares. So every path always fits the first 15 alphas (1 -> 1e-4), then keeps
# going toward 1e-6 until PATIENCE alphas in a row fail to beat that path's best.
MIN_FITS, PATIENCE = 15, 3


def _path(l1_ratio, Xs, ys, Xt_va, y_va, xbar, ybar, sampled, ckpt=None):
    """One warm-started path over the alpha grid (largest alpha first), as in the notebooks.

    Returns (rows, stop): the rescaled validation RMSE for every alpha fitted, and why
    the path ended. Rescaled (Zou & Hastie): coef * (1 + lambda2), intercept
    recomputed from the training means. The sampled search fits every alpha, as the
    notebooks did; the full-data one uses the MIN_FITS / PATIENCE early stop.

    ckpt (a folder) makes the path resumable: after every fit its row is appended to
    l1_<ratio>.csv and its coefficients saved to l1_<ratio>.npy. On a rerun the saved
    rows are reused and the path continues from the last coefficients (a warm start
    from the same point, so the result is the same as an uninterrupted run).
    """
    import time
    import pandas as pd
    if sampled:   # V2/V3 notebooks: looser tolerance, random coordinate order
        m = ElasticNet(l1_ratio=l1_ratio, warm_start=True, max_iter=5000, tol=1e-3,
                       selection="random", random_state=0)
    else:         # CURRENTmodeling: default tolerance and cyclic order, more iterations
        m = ElasticNet(l1_ratio=l1_ratio, warm_start=True, max_iter=FULL_MAX_ITER)
    rows, best, since_best, stop = [], np.inf, 0, "end of grid"
    if ckpt is not None:
        rows_f, coef_f = ckpt / f"l1_{l1_ratio}.csv", ckpt / f"l1_{l1_ratio}.npy"
        if rows_f.exists() and coef_f.exists():
            rows = pd.read_csv(rows_f).to_dict("records")
            m.coef_ = np.load(coef_f)       # warm start continues from here
            for r in rows:
                best, since_best = ((r["val_rmse"], 0) if r["val_rmse"] < best
                                    else (best, since_best + 1))
            print(f"  l1_ratio {l1_ratio}: resumed, {len(rows)} fits already saved", flush=True)
    for i, a in enumerate(ALPHAS):
        if i < len(rows):
            continue
        if not sampled and i >= MIN_FITS and since_best >= PATIENCE:
            stop = f"early stop before alpha {a:.1e}: {PATIENCE} alphas without improvement"
            break
        t0 = time.time()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            m.set_params(alpha=a).fit(Xs, ys)
        c = (1 + a * (1 - l1_ratio)) * m.coef_
        p = np.asarray(Xt_va @ c).ravel() + (ybar - xbar @ c)
        rows.append(dict(l1_ratio=l1_ratio, alpha_index=i, alpha=float(a),
                         val_rmse=float(np.sqrt(np.mean((y_va - p) ** 2))),
                         converged=not any(issubclass(w.category, ConvergenceWarning)
                                           for w in caught)))
        r = rows[-1]
        if ckpt is not None:   # save the fit before moving on (coefficients first)
            np.save(coef_f, m.coef_)
            pd.DataFrame(rows).to_csv(rows_f, index=False)
        best, since_best = (r["val_rmse"], 0) if r["val_rmse"] < best else (best, since_best + 1)
        print(f"  l1_ratio {l1_ratio}: alpha {i:2d} ({a:.1e}) val {r['val_rmse']:.5f}"
              f"{'' if r['converged'] else ' (not converged)'} {time.time() - t0:.0f}s", flush=True)
    return rows, stop


def elastic_net_search(X_train, X_val, y_train, y_val, drop=(), sample=None, ckpt=None):
    """Phase 7's search for enet_rescaled, on validation only.

    sample=None fits every alpha on the full training set. sample=50_000 fits on a
    random 50,000-row subset (rng seed 42), as the V2/V3 notebooks did to save time.
    Either way elastic_net_reference() refits the winner on all training rows.
    The 7 l1_ratio paths run in parallel threads (the solver releases the GIL).
    Lowest rescaled validation RMSE wins. ckpt: folder for resumable progress (see _path).
    """
    import pandas as pd
    pre = SalaryPreprocessor(drop=drop)
    Xt_tr = sparse.csc_matrix(pre.fit_transform(X_train.copy()))
    Xt_va = pre.transform(X_val.copy())
    y_tr, y_va = np.asarray(y_train), np.asarray(y_val)
    if sample:
        idx = np.sort(np.random.default_rng(42).choice(Xt_tr.shape[0], sample, replace=False))
        Xs, ys = Xt_tr.tocsr()[idx].tocsc(), y_tr[idx]
    else:
        Xs, ys = Xt_tr, y_tr
    xbar, ybar = np.asarray(Xs.mean(axis=0)).ravel(), float(ys.mean())
    if ckpt is not None:   # refuse to mix progress from a different setup
        ckpt = Path(ckpt)
        ckpt.mkdir(parents=True, exist_ok=True)
        meta = dict(n_train=int(Xs.shape[0]), columns=int(Xs.shape[1]), drop=list(drop),
                    sample=sample, y_sum=round(float(ys.sum()), 6), alphas=len(ALPHAS),
                    min_fits=MIN_FITS, patience=PATIENCE, max_iter=FULL_MAX_ITER)
        mf = ckpt / "meta.json"
        if mf.exists() and json.loads(mf.read_text()) != meta:
            raise SystemExit(f"{ckpt} holds progress from a different setup; delete it to start over")
        mf.write_text(json.dumps(meta, indent=2))
    paths = Parallel(n_jobs=len(L1_RATIOS), prefer="threads")(
        delayed(_path)(r, Xs, ys, Xt_va, y_va, xbar, ybar, bool(sample), ckpt)
        for r in L1_RATIOS)
    grid = pd.DataFrame([row for rows, _ in paths for row in rows])
    stops = {r: stop for r, (_, stop) in zip(L1_RATIOS, paths)}
    best = grid.sort_values("val_rmse").iloc[0]
    return grid, dict(alpha=float(best.alpha), alpha_index=int(best.alpha_index),
                      l1_ratio=float(best.l1_ratio), val_rmse=float(best.val_rmse),
                      columns=int(Xt_tr.shape[1]), drop=list(drop), sample=sample,
                      max_iter=None if sample else FULL_MAX_ITER,
                      not_converged=int((~grid.converged).sum()),
                      fits=len(grid), stops=stops,
                      best_at_grid_bottom=bool(best.alpha_index == len(ALPHAS) - 1))


def main():
    """Default: check the reference against phase9 (~30 s). Needs the ORIGINAL data
    (--csv combined/all_years_fixed_original.csv); the corrected data changes 2025-2026.

    Test RMSE should match to 5 decimals. The median $ error can differ by a few
    dollars: the notebook refit with warm_start, this refits from scratch, and
    the two stop at slightly different points within the solver's tolerance.
    """
    from salary_intel.salary_pipeline import load_csv, phase3
    from salary_intel.train_final import CSV

    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=CSV)
    ap.add_argument("--search", action="store_true", help="validation search for --run")
    ap.add_argument("--run", choices=["A", "B"])
    ap.add_argument("--keep-all", action="store_true",
                    help="with --search: use every input (the notebooks' pipeline), not DROP")
    ap.add_argument("--sample", type=int, help="with --search: tune on this many training rows")
    ap.add_argument("--out", help="with --search: JSON path (default results/enet_params_RUN.json)")
    args = ap.parse_args()
    X, y = phase3(load_csv(args.csv))
    if args.search:
        drop = () if args.keep_all else DROP
        X_tr, X_va, _, y_tr, y_va, _ = make_splits(X, y, args.run)
        out = Path(args.out) if args.out else RESULTS / f"enet_params_{args.run}.json"
        out.parent.mkdir(exist_ok=True)
        ckpt = out.with_name(out.stem + "_progress")   # rerun the same command to resume
        grid, best = elastic_net_search(X_tr, X_va, y_tr, y_va, drop, args.sample, ckpt)
        print(grid.pivot(index="alpha_index", columns="l1_ratio", values="val_rmse").round(4))
        print("best:", best)
        out.write_text(json.dumps(dict(run=args.run, csv=str(args.csv), **best), indent=2))
        print("saved", out)
        return
    for run in ("A", "B"):
        X_tr, X_va, X_te, y_tr, y_va, y_te = make_splits(X, y, run)
        p_va, p_te = elastic_net_reference(X_tr, X_va, X_te, y_tr, run)
        v, t, ref = metrics(y_va, p_va), metrics(y_te, p_te), PHASE9_TEST[run]
        print(f"Run {run}: val RMSE {v['rmse_log']:.4f} | test RMSE {t['rmse_log']:.5f} "
              f"(phase9 {ref['rmse']}) | R2 {t['r2_log']:.5f} (phase9 {ref['r2']}) | "
              f"median $ {t['median_abs_err_usd']:,.0f} (phase9 {ref['median_abs_err']:,.0f}) | "
              f"mean err {t['mean_err_log']:+.4f}")


if __name__ == "__main__":
    main()
