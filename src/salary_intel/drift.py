"""Roadmap step 5: drift analysis. Train up to year N, test on N+1, for many years.

    python -m salary_intel.drift [--folds 2026 2020 ...] [--phase lgbm|enet|catboost|score|all]

Each fold copies Run A's setup with every year shifted back:
    train  = years <= N-1
    valid  = year N      (early stopping, settings choice, interval calibration)
    test   = year N+1
The fold for test year 2026 *is* Run A, so it must reproduce step 2 and step 4.
Test years run 2020-2026: the YearsCodePro imputation for 2011-2016 rows is fit on
2018+ rows, so the earliest training window that works is 2011-2018.

Everything is re-tuned in every fold, on that fold's validation year only:
  lgbm      LightGBM plain + detrended, 60 random-search trials each (seeds 42 + 43,
            the same draws as step 2), trees early-stopped on year N
  catboost  CatBoost plain + detrended, 14 trials each (8 + 6, as in step 2)
  enet      the full-training-set elastic-net search (evaluate.elastic_net_search)
  score     refit every tuned model on the fold's training rows, predict year N and
            every later year (staleness), fit the CQR 90% intervals, write metrics
            and figures

Every step saves its work as it goes (results/drift/, ignored by git): one row per
tuning trial, a resumable progress folder per elastic-net search, one prediction
file per model and fold. Rerunning the same command continues where it stopped.
"""
import argparse
import json
import shutil
import time

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")                       # draw to files, no window
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402  (axis formatters)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from salary_intel.evaluate import DROP, elastic_net_reference, elastic_net_search, metrics  # noqa: E402
from salary_intel.intervals import build_intervals, split_validation  # noqa: E402
from salary_intel.salary_pipeline import load_csv, phase3  # noqa: E402
from salary_intel.train_final import CSV  # noqa: E402
from salary_intel.train_trees import (BACKENDS, LGBM, RESULTS, ROOT, VARIANTS, YearTrend,  # noqa: E402
                                      best_settings, draw_params, offsets, run_trials)
from salary_intel.tree_features import TreePreprocessor  # noqa: E402

OUT = RESULTS / "drift"
FIGURES = ROOT / "docs" / "figures"
FOLDS = list(range(2020, 2027))             # test years
LAST_YEAR = 2026
SEARCHES = {"lgbm": [(1, 30, 42), (2, 30, 43)],        # (search, trials, seed), as in step 2
            "catboost": [(1, 8, 42), (2, 6, 43)]}
LEVEL = 90                                   # interval coverage (%)
# Step 2 / step 4 numbers that fold 2026 (= Run A) must reproduce.
RUN_A = {"lgbm_plain": 0.67042, "lgbm_detrended": 0.68459, "catboost_plain": 0.68274,
         "catboost_detrended": 0.69625, "elastic_net": 0.70187, "cqr_coverage": 0.90030}
# Chart colors (dataviz reference palette, validated): one hue per model family.
FAMILY = {"lgbm": "#257de0", "catboost": "#f47230", "elastic_net": "#00b894"}
MARKER = {"lgbm": "o", "catboost": "s", "elastic_net": "D"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
LABEL = {"lgbm_plain": "LightGBM, plain", "lgbm_detrended": "LightGBM, detrended",
         "catboost_plain": "CatBoost, plain", "catboost_detrended": "CatBoost, detrended",
         "elastic_net": "Elastic net"}


# ------------------------------------------------------------------ folds
class Fold:
    """Rows and (lazily) tree features for one test year T: train <= T-2, valid T-1, later >= T."""

    def __init__(self, X, y, T):
        self.T, self.N = T, T - 1
        year = X["survey_year"]
        tr, va, later = year <= self.N - 1, year == self.N, year >= T
        assert year[tr].max() == self.N - 1 and not (tr & (va | later)).any()
        self.X_tr, self.X_va, self.X_later = X[tr].copy(), X[va].copy(), X[later].copy()
        self.y_tr, self.y_va, self.y_later = (np.asarray(v, float) for v in (y[tr], y[va], y[later]))
        self.years_later = self.X_later["survey_year"].to_numpy()
        self._features = None

    def features(self):
        """Tree features, preprocessor fit on this fold's training rows only."""
        if self._features is None:
            pre = TreePreprocessor(drop=DROP)
            F_tr = pre.fit_transform(self.X_tr.copy())
            self._features = (F_tr, pre.transform(self.X_va.copy()),
                              pre.transform(self.X_later.copy()))
        return self._features

    def trend(self):
        return YearTrend().fit(self.features()[0]["survey_year"], self.y_tr)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ tuning phases
def tune_trees(fold, name):
    """Re-run step 2's random search for one model on this fold; save the frozen settings."""
    backend = BACKENDS[name]
    params_path = OUT / f"{name}_params_T{fold.T}.json"
    if params_path.exists():
        log(f"{name} T{fold.T}: settings already saved")
        return
    t0 = time.time()
    F_tr, F_va, _ = fold.features()
    trend = fold.trend()
    G_tr, G_va = backend.prepare(F_tr), backend.prepare(F_va)
    trials_path = OUT / f"{name}_trials_T{fold.T}.csv"
    prev = pd.read_csv(trials_path) if trials_path.exists() else pd.DataFrame()
    done = set(zip(prev.variant, prev.search, prev.trial)) if len(prev) else set()
    if done:
        log(f"{name} T{fold.T}: resuming, {len(done)} trials already saved")

    def save(row):                          # one line per finished trial
        pd.DataFrame([row]).to_csv(trials_path, mode="a", index=False,
                                   header=not trials_path.exists())

    for search, n, seed in SEARCHES[name]:
        run_trials(backend, G_tr, fold.y_tr, G_va, fold.y_va, trend,
                   draw_params(backend.SPACE, n, seed), search, f"T{fold.T}", done, save)
    hist = pd.read_csv(trials_path)
    frozen = {"test_year": fold.T, "model": name,
              "trend": {"intercept": float(trend.lr.intercept_),
                        "slope_per_year": float(trend.lr.coef_[0])},
              "variants": best_settings(hist, backend.SPACE)}
    params_path.write_text(json.dumps(frozen, indent=2))
    log(f"{name} T{fold.T}: done in {(time.time() - t0) / 60:.1f} min; " +
        ", ".join(f"{v} val {b['val_rmse']:.4f} ({b['n_trees']} trees)"
                  for v, b in frozen["variants"].items()))
    if fold.T == LAST_YEAR:                  # Run A check: same search, same rows
        ref = json.loads((RESULTS / f"{name}_params_A.json").read_text())["variants"]
        same = all(ref[v]["params"] == frozen["variants"][v]["params"] and
                   ref[v]["n_trees"] == frozen["variants"][v]["n_trees"] for v in VARIANTS)
        check(f"{name} T2026 settings match results/{name}_params_A.json", same)


def tune_enet(fold):
    """Full-training-set elastic-net search on this fold's validation year."""
    out = OUT / f"enet_T{fold.T}.json"
    if out.exists():
        log(f"enet T{fold.T}: settings already saved")
        return
    t0 = time.time()
    ckpt = OUT / f"enet_T{fold.T}_progress"
    run_a = RESULTS / "enet_params_A_progress"
    if fold.T == LAST_YEAR and not ckpt.exists() and run_a.exists():
        # Same rows and settings as the corrected Run A search: reuse its saved fits. The
        # progress folder's setup check refuses them if this fold's inputs differ.
        shutil.copytree(run_a, ckpt)
        log("enet T2026: reusing the Run A search progress (inputs are checked)")
    _, best = elastic_net_search(fold.X_tr, fold.X_va, fold.y_tr, fold.y_va, DROP, None, ckpt)
    out.write_text(json.dumps(dict(test_year=fold.T, **best), indent=2))
    log(f"enet T{fold.T}: done in {(time.time() - t0) / 60:.1f} min; alpha {best['alpha']:.2e}, "
        f"l1_ratio {best['l1_ratio']}, val {best['val_rmse']:.5f}, "
        f"best at grid bottom: {best['best_at_grid_bottom']}")


# ------------------------------------------------------------------ scoring
def save_preds(path, fold, p_va, p_later, extra=None):
    df = pd.DataFrame({"year": np.r_[np.full(len(p_va), fold.N), fold.years_later],
                       "split": ["valid"] * len(p_va) + ["later"] * len(p_later),
                       "actual": np.r_[fold.y_va, fold.y_later], "pred": np.r_[p_va, p_later]})
    for k, v in (extra or {}).items():
        df[k] = v
    df.to_csv(path, index=False)


def score_fold(fold):
    """Refit every tuned model on the training rows; predict validation + all later years."""
    F_tr, F_va, F_later = fold.features()
    trend = fold.trend()
    for name in ("lgbm", "catboost"):
        params_path = OUT / f"{name}_params_T{fold.T}.json"
        if not params_path.exists():
            log(f"score T{fold.T}: {name} not tuned yet, skipped")
            continue
        frozen, b = json.loads(params_path.read_text()), BACKENDS[name]
        G_tr, G_va, G_later = b.prepare(F_tr), b.prepare(F_va), b.prepare(F_later)
        for variant in VARIANTS:
            path = OUT / f"{name}_{variant}_T{fold.T}.csv"
            if path.exists():
                continue
            t0 = time.time()
            cfg = frozen["variants"][variant]
            off_tr, off_va, off_later = offsets(variant, trend, [G_tr, G_va, G_later])
            m, n = b.fit(cfg["params"], G_tr, fold.y_tr - off_tr, n_trees=cfg["n_trees"])
            save_preds(path, fold, b.predict(m, G_va, n) + off_va, b.predict(m, G_later, n) + off_later)
            log(f"score T{fold.T}: {name} {variant} refit + predict in {time.time() - t0:.0f}s")

    path = OUT / f"enet_T{fold.T}.csv"
    if (OUT / f"enet_T{fold.T}.json").exists() and not path.exists():
        t0 = time.time()
        p = json.loads((OUT / f"enet_T{fold.T}.json").read_text())
        cfg = dict(alpha=p["alpha"], l1_ratio=p["l1_ratio"], max_iter=p["max_iter"])
        p_va, p_later = elastic_net_reference(fold.X_tr, fold.X_va, fold.X_later, fold.y_tr, "A",
                                              cfg, DROP)
        save_preds(path, fold, p_va, p_later)
        log(f"score T{fold.T}: elastic net refit + predict in {time.time() - t0:.0f}s")

    point = OUT / f"lgbm_plain_T{fold.T}.csv"
    path = OUT / f"cqr_T{fold.T}.csv"
    if point.exists() and not path.exists():
        score_intervals(fold, point, path)


def score_intervals(fold, point_path, path):
    """CQR 90% ranges around this fold's LightGBM plain, calibrated on half of year N."""
    t0 = time.time()
    F_tr, F_va, F_later = fold.features()
    params = json.loads((OUT / f"lgbm_params_T{fold.T}.json").read_text())["variants"]["plain"]["params"]
    stop, cal = split_validation(len(fold.y_va))
    pts = pd.read_csv(point_path)
    p_va, p_later = pts.pred[pts.split == "valid"].to_numpy(), pts.pred[pts.split == "later"].to_numpy()
    lo_hi = {}
    for q in (0.05, 0.95):
        mpath = OUT / f"lgbm_q{round(q * 100):02d}_T{fold.T}.txt"
        if not mpath.exists():
            m, n = LGBM.fit({**params, "objective": "quantile", "alpha": q}, F_tr, fold.y_tr,
                            F_va.iloc[stop], fold.y_va[stop])
            m.save_model(str(mpath), num_iteration=n)
        m = lgb.Booster(model_file=str(mpath))
        lo_hi[q] = (m.predict(F_va.iloc[cal]), m.predict(F_later))
    (lo_cal, lo_later), (hi_cal, hi_later) = lo_hi[0.05], lo_hi[0.95]
    iv, _ = build_intervals(LEVEL, lo_cal, hi_cal, p_va[cal], fold.y_va[cal], lo_later, hi_later, p_later)
    lo, hi = iv["cqr"]
    pd.DataFrame({"year": fold.years_later, "actual": fold.y_later, "pred": p_later,
                  "low": lo, "high": hi}).to_csv(path, index=False)
    log(f"score T{fold.T}: CQR {LEVEL}% intervals in {time.time() - t0:.0f}s")


# ------------------------------------------------------------------ metrics + checks
def collect():
    """Metrics for every model, fold and scored year, from the saved prediction files."""
    rows = []
    for T in FOLDS:
        for model in list(LABEL):
            f = OUT / (f"enet_T{T}.csv" if model == "elastic_net" else f"{model}_T{T}.csv")
            if not f.exists():
                continue
            d = pd.read_csv(f)
            for (split, year), g in d.groupby(["split", "year"]):
                rows.append(dict(model=model, test_year=T, year=int(year), split=split,
                                 years_ahead=int(year) - (T - 1), n=len(g),
                                 **metrics(g.actual, g.pred)))
        f = OUT / f"cqr_T{T}.csv"
        if f.exists():
            d = pd.read_csv(f)
            for year, g in d.groupby("year"):
                rows.append(dict(model="cqr90", test_year=T, year=int(year), split="later",
                                 years_ahead=int(year) - (T - 1), n=len(g),
                                 coverage=float(np.mean((g.actual >= g.low) & (g.actual <= g.high))),
                                 mean_width_log=float(np.mean(g.high - g.low))))
    return pd.DataFrame(rows)


def check(name, ok, detail=""):
    print(f"check {name}: {'ok' if ok else 'FAILED'} {detail}", flush=True)
    if not ok:
        raise SystemExit(f"check failed: {name}")


def check_run_a(m):
    """Fold 2026 is Run A: its test scores must equal step 2 / step 4."""
    t = m[(m.test_year == LAST_YEAR) & (m.year == LAST_YEAR)].set_index("model")
    for model, ref in RUN_A.items():
        key, col = ("cqr90", "coverage") if model == "cqr_coverage" else (model, "rmse_log")
        if key in t.index:
            got = t.loc[key, col]
            check(f"T2026 {model} reproduces Run A", abs(got - ref) < 6e-4 if key == "cqr90"
                  else abs(got - ref) < 1e-4, f"({got:.5f} vs {ref})")


# ------------------------------------------------------------------ figures
def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def line(ax, x, y, model):
    family = model.split("_")[0] if model != "elastic_net" else "elastic_net"
    ax.plot(x, y, color=FAMILY[family], lw=2, ls=(0, (3, 2)) if "detrended" in model else "-",
            marker=MARKER[family], ms=6, mec="white", mew=1.5, label=LABEL[model])


def plot_next_year(m, path):
    nxt = m[(m.years_ahead == 1) & (m.model.isin(LABEL))]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    for model in LABEL:
        g = nxt[nxt.model == model].sort_values("year")
        if len(g):
            line(a, g.year, g.rmse_log, model)
            line(b, g.year, g.mean_err_log, model)
    a.set_title("Error on the next year (RMSE, log salary)", color=INK, fontsize=11, loc="left")
    b.set_title("Average bias on the next year (predicted − actual)", color=INK, fontsize=11,
                loc="left")
    b.axhline(0, color=MUTED, lw=1)
    for ax in (a, b):
        ax.set_xlabel("Test year (trained on all earlier years but one)", color=INK)
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1))
        style(ax)
    a.legend(frameon=False, fontsize=8, handlelength=4)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def extra_error(m):
    """RMSE of a k-years-old model minus the fresh (1 year ahead) model's RMSE on the SAME year.

    Comparing on the same year cancels out how hard each year is (2023 is easy, 2026 hard),
    so what is left is the cost of the model's age alone.
    """
    later = m[m.split == "later"]
    fresh = later[later.years_ahead == 1].set_index(["model", "year"]).rmse_log
    out = later.join(fresh.rename("fresh"), on=["model", "year"])
    out["extra"] = out.rmse_log - out.fresh
    return out


def plot_staleness(m, path):
    later = extra_error(m)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    for model in LABEL:
        g = later[later.model == model].groupby("years_ahead").extra.mean()
        if len(g):
            line(a, g.index, g.values, model)
    a.axhline(0, color=MUTED, lw=1)
    c = later[later.model == "cqr90"].groupby("years_ahead").coverage.mean()
    if len(c):
        b.plot(c.index, c.values, color=FAMILY["lgbm"], lw=2, marker="o", ms=6, mec="white",
               mew=1.5, label="LightGBM plain, CQR 90% ranges")
        b.axhline(LEVEL / 100, color=MUTED, lw=1, ls="--")
        b.text(c.index.max(), LEVEL / 100, "target 90%", color=MUTED, fontsize=8, va="bottom",
               ha="right")
        b.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=1))
        b.legend(frameon=False, fontsize=8, loc="lower left")
    counts = later[later.model == "lgbm_plain"].groupby("years_ahead").test_year.nunique()
    a.set_title("Extra error from using an older model (RMSE vs a fresh model, same year)",
                color=INK, fontsize=10, loc="left")
    b.set_title("Share of real salaries inside the 90% range", color=INK, fontsize=10, loc="left")
    note = "folds per point: " + ", ".join(str(n) for n in counts.values)
    for ax in (a, b):
        ax.set_xlabel("Years after the last year the model saw", color=INK)
        ax.text(1, -0.2, note, transform=ax.transAxes, ha="right", va="top", color=MUTED, fontsize=7)
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1))
        style(ax)
    a.legend(frameon=False, fontsize=8, handlelength=4)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def report(m):
    nxt = m[(m.years_ahead == 1)]
    table = nxt[nxt.model.isin(LABEL)].pivot(index="year", columns="model", values="rmse_log")
    cov = nxt[nxt.model == "cqr90"].set_index("year").coverage.rename("cqr90_coverage")
    table = table.reindex(columns=[c for c in LABEL if c in table]).join(cov)
    table.to_csv(OUT / "next_year_rmse.csv")
    print("\nnext-year test RMSE by test year (and CQR 90% coverage):")
    print(table.round(4).to_string())
    picks = []
    for T in FOLDS:
        for name in ("lgbm", "catboost"):
            p = OUT / f"{name}_params_T{T}.json"
            if p.exists():
                v = json.loads(p.read_text())["variants"]
                picks.append(dict(test_year=T, model=name,
                                  val_plain=v["plain"]["val_rmse"],
                                  val_detrended=v["detrended"]["val_rmse"]))
    if picks:
        picks = pd.DataFrame(picks)
        picks["validation_picks"] = np.where(picks.val_plain <= picks.val_detrended,
                                             "plain", "detrended")
        t = nxt.set_index(["year", "model"]).rmse_log
        picks["test_winner"] = [
            ("plain" if t.get((r.test_year, f"{r.model}_plain"), np.inf)
             <= t.get((r.test_year, f"{r.model}_detrended"), np.inf) else "detrended")
            if (r.test_year, f"{r.model}_plain") in t.index else "" for r in picks.itertuples()]
        picks.to_csv(OUT / "variant_choice.csv", index=False)
        print("\nplain vs detrended: what validation picks, and what wins on test:")
        print(picks.round(4).to_string(index=False))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[LAST_YEAR] + FOLDS[:-1],
                    help="test years (default: 2026 first, as the Run A check, then 2020-2025)")
    ap.add_argument("--phase", choices=["lgbm", "enet", "catboost", "score", "report", "all"],
                    default="all", help="report = only rebuild metrics, tables, figures from saved predictions")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    phases = ["lgbm", "enet", "catboost", "score"] if args.phase == "all" else [args.phase]
    t0 = time.time()
    fit_phases = [ph for ph in phases if ph != "report"]
    X, y = phase3(load_csv(CSV)) if fit_phases else (None, None)
    if fit_phases:
        log(f"data loaded ({time.time() - t0:.0f}s); phases {phases}; folds {args.folds}")
    for phase in fit_phases:
        for T in args.folds:
            fold = Fold(X, y, T)
            log(f"--- {phase} T{T}: train {len(fold.y_tr):,} rows (<= {T - 2}), "
                f"valid {len(fold.y_va):,} ({T - 1}), later {len(fold.y_later):,} ({T}-{LAST_YEAR})")
            if phase in ("lgbm", "catboost"):
                tune_trees(fold, phase)
            elif phase == "enet":
                tune_enet(fold)
            else:
                score_fold(fold)
    if "score" in phases or "report" in phases:
        m = collect()
        m.to_csv(OUT / "metrics.csv", index=False)
        check_run_a(m)
        report(m)
        for name, plot in (("drift_next_year", plot_next_year), ("drift_staleness", plot_staleness)):
            plot(m, OUT / f"{name}.png")
            FIGURES.mkdir(parents=True, exist_ok=True)
            shutil.copy(OUT / f"{name}.png", FIGURES / f"{name}.png")
    log(f"finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
