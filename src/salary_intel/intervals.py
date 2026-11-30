"""Roadmap step 4: prediction intervals for the best model (LightGBM plain).

    python -m salary_intel.intervals --run A      (then --run B)

A point prediction ("$90k") hides how unsure the model is. An interval gives a range
with a stated hit rate ("90% chance the salary is between $62k and $131k"). This
module builds intervals three ways and checks how often the real salary lands
inside on the test set:

  cqr     Conformalized quantile regression (Romano et al. 2019). Two extra
          LightGBM models predict a low and a high quantile (e.g. the 5th and 95th
          percentile of salary for someone like this), so the range is wider for
          people whose pay varies more. A calibration set then measures how far
          outside its range each person falls, and every range is widened (or
          narrowed) by the amount that puts 90% of calibration people inside.
  fixed   Split conformal with one width for everyone: point prediction +- the
          90th percentile of the calibration errors. The simple baseline.
  raw     The two quantile models with no calibration, to show why the
          calibration step is needed.

The guarantee holds if test people look like calibration people. Run B's test is
the same kind of data as its calibration set; Run A's (2026) is a new year, so its
coverage is the real check.

Data use: the validation set is split 50/50 at random (seed 42). The "stop" half is
for the quantile models' early stopping; the "calibration" half is for the conformal
step. The quantile models reuse plain LightGBM's tuned settings
(results/lgbm_params_{run}.json), changing only the objective; they are not re-tuned
per quantile. The fixed method's point model (results/lgbm_plain_{run}.txt) chose its
number of trees on the whole validation set, so its calibration is very slightly
optimistic.

Progress: one line per model fit. Each quantile model is saved to
results/lgbm_q{05,10,90,95}_{run}.txt as soon as it is fit, and a rerun loads it
instead of refitting.

Outputs: results/intervals/ (summary, by-group and per-person CSVs, plots, ignored by
git); Run A's two plots are copied to docs/figures/ for the README.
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

from salary_intel.evaluate import metrics  # noqa: E402
from salary_intel.train_trees import LGBM, RESULTS, ROOT, load_run  # noqa: E402

OUT = RESULTS / "intervals"
FIGURES = ROOT / "docs" / "figures"
LEVELS = {90: (0.05, 0.95), 80: (0.10, 0.90)}   # coverage % -> (low, high) quantile
SEED = 42
EXPECTED_TEST_RMSE = {"A": 0.67042, "B": 0.62347}   # model_comparison_{run}.csv, lgbm_plain
# Chart colors (dataviz reference palette, validated): series 1 / 2, text, grid.
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def check(name, ok, detail=""):
    print(f"check {name}: {'ok' if ok else 'FAILED'} {detail}")
    if not ok:
        raise SystemExit(f"check failed: {name}")


def split_validation(n):
    """Indices of the stop half and the calibration half of the validation set."""
    perm = np.random.default_rng(SEED).permutation(n)
    return np.sort(perm[: n // 2]), np.sort(perm[n // 2:])


def quantile_model(run, q, params, F_tr, y_tr, F_stop, y_stop, out_dir=RESULTS):
    """Load the saved quantile model, or fit it (early stopping on the stop half) and save it."""
    path = out_dir / f"lgbm_q{round(q * 100):02d}_{run}.txt"
    if path.exists():
        print(f"  quantile {q:.2f}: loaded {path.name}", flush=True)
        return lgb.Booster(model_file=str(path))
    t0 = time.time()
    m, n = LGBM.fit({**params, "objective": "quantile", "alpha": q}, F_tr, y_tr, F_stop, y_stop)
    m.save_model(str(path), num_iteration=n)       # keep only the trees early stopping chose
    print(f"  quantile {q:.2f}: fit {n} trees in {time.time() - t0:.0f}s -> {path.name}", flush=True)
    return lgb.Booster(model_file=str(path))


def conformal_quantile(scores, level):
    """The ceil((n+1) * level)-th smallest score: the finite-sample conformal cutoff."""
    s = np.sort(np.asarray(scores))
    k = int(np.ceil((len(s) + 1) * level))
    return s[min(k, len(s)) - 1]


def build_intervals(level, lo_cal, hi_cal, p_cal, y_cal, lo, hi, p):
    """Return {method: (low, high)} on the rows given by lo/hi/p, calibrated on *_cal."""
    a = level / 100
    q_cqr = conformal_quantile(np.maximum(lo_cal - y_cal, y_cal - hi_cal), a)
    q_fix = conformal_quantile(np.abs(y_cal - p_cal), a)
    cqr_lo, cqr_hi = lo - q_cqr, hi + q_cqr
    return {"cqr": (np.minimum(cqr_lo, cqr_hi), np.maximum(cqr_lo, cqr_hi)),
            "fixed": (p - q_fix, p + q_fix),
            "raw": (np.minimum(lo, hi), np.maximum(lo, hi))}, dict(cqr=q_cqr, fixed=q_fix)


def summarize(y, p, bounds):
    """Coverage, width, and the range around a typical (median) prediction in dollars."""
    lo, hi = bounds
    y = np.asarray(y)
    mid = np.exp(np.median(p))
    return dict(coverage=float(np.mean((y >= lo) & (y <= hi))),
                mean_width_log=float(np.mean(hi - lo)),
                median_low_factor=float(np.exp(np.median(lo - p))),
                median_high_factor=float(np.exp(np.median(hi - p))),
                typical_usd=f"${mid / 1e3:,.0f}k -> ${mid * np.exp(np.median(lo - p)) / 1e3:,.0f}k"
                            f"-${mid * np.exp(np.median(hi - p)) / 1e3:,.0f}k")


def by_group(y, F, intervals, run):
    """Coverage and width of the 90% intervals for each country, experience band (and year)."""
    y = np.asarray(y)
    keys = {"country": F["Country_grouped"].astype(object).fillna("unseen in training").to_numpy(),
            "years_pro": pd.cut(F["YearsCodePro"].to_numpy(), [-np.inf, 2, 5, 10, 20, np.inf],
                                labels=["0-2", "3-5", "6-10", "11-20", "21+"]).astype(str)}
    if run == "B":
        keys["survey_year"] = F["survey_year"].astype(int).astype(str).to_numpy()
    rows = []
    for kind, k in keys.items():
        values = pd.Series(k).value_counts()
        values = values.head(15) if kind == "country" else values
        for v, n in values.items():
            m = k == v
            row = dict(group=kind, value=v, n=int(n))
            for method in ("cqr", "fixed"):
                lo, hi = intervals[method]
                row[f"{method}_coverage"] = float(np.mean((y[m] >= lo[m]) & (y[m] <= hi[m])))
                row[f"{method}_mean_width_log"] = float(np.mean(hi[m] - lo[m]))
            rows.append(row)
    return pd.DataFrame(rows)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=9)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def plot_coverage(groups, run, path):
    """90% coverage per country: adaptive (CQR) vs fixed width, against the 90% target."""
    g = groups[groups.group == "country"].sort_values("n")
    fig, ax = plt.subplots(figsize=(7.5, 6))
    y = np.arange(len(g))
    ax.axvline(0.9, color=MUTED, lw=1, ls="--")
    ax.text(0.9, -0.7, " target 90%", color=MUTED, fontsize=8, va="top")
    ax.set_ylim(-1.3, len(g) - 0.5)
    ax.hlines(y, g.cqr_coverage, g.fixed_coverage, color=GRID, lw=2)
    ax.plot(g.fixed_coverage, y, "o", ms=8, color=ORANGE, mec="white", mew=2, label="Fixed width")
    ax.plot(g.cqr_coverage, y, "o", ms=8, color=BLUE, mec="white", mew=2, label="Adaptive (CQR)")
    ax.set_yticks(y, [f"{v} (n={n:,})" for v, n in zip(g.value, g.n)])
    ax.set_xlabel("Share of people whose real salary is inside their 90% range", color=INK)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    test = "2026 test set" if run == "A" else "Run B test set"
    ax.set_title(f"90% ranges, coverage by country ({test}, 15 most common)", color=INK,
                 fontsize=11, loc="left")
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    style(ax)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_examples(y, p, bounds, run, path, n=60):
    """n random test people, sorted by prediction: their 90% CQR range and real salary."""
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(p), n, replace=False)
    idx = idx[np.argsort(p[idx])]
    lo, hi = bounds[0][idx], bounds[1][idx]
    actual, pred = np.asarray(y)[idx], p[idx]
    inside = (actual >= lo) & (actual <= hi)
    x = np.arange(n)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.vlines(x, np.exp(lo), np.exp(hi), color=BLUE, lw=2, alpha=0.45, label="90% range (CQR)")
    ax.plot(x, np.exp(pred), "_", ms=5, mew=2, color=BLUE, label="Prediction")
    ax.plot(x[inside], np.exp(actual[inside]), "o", ms=5, color=ORANGE, mec="white", mew=1,
            label="Real salary, inside")
    ax.plot(x[~inside], np.exp(actual[~inside]), "x", ms=7, mew=2, color=ORANGE,
            label="Real salary, outside")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1e3:,.0f}k"))
    ax.set_xticks([])
    ax.set_xlabel(f"{n} random people, sorted by predicted salary", color=INK)
    test = "2026 test set" if run == "A" else "Run B test set"
    ax.set_title(f"Predicted salary with its 90% range ({test}; {inside.sum()} of {n} inside)",
                 color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")
    style(ax)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.grid(axis="x", visible=False)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=["A", "B"], required=True)
    run = ap.parse_args().run
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    d = load_run(run)
    (F_tr, F_va, F_te), (y_tr, y_va, y_te) = d["F"], d["y"]
    y_tr, y_va, y_te = (np.asarray(v, float) for v in (y_tr, y_va, y_te))
    stop, cal = split_validation(len(y_va))
    F_stop, F_cal = F_va.iloc[stop], F_va.iloc[cal]
    print(f"Run {run}: {len(y_tr):,} train, {len(stop):,} stop, {len(cal):,} calibration, "
          f"{len(y_te):,} test ({time.time() - t0:.0f}s to build features)", flush=True)

    # Point model from step 2: is it the one that was scored?
    point = lgb.Booster(model_file=str(RESULTS / f"lgbm_plain_{run}.txt"))
    p_cal, p_te = point.predict(F_cal), point.predict(F_te)
    rmse = metrics(y_te, p_te)["rmse_log"]
    check("point model reproduces step 2 test RMSE", abs(rmse - EXPECTED_TEST_RMSE[run]) < 1e-5,
          f"({rmse:.5f})")

    params = json.loads((RESULTS / f"lgbm_params_{run}.json").read_text())["variants"]["plain"]["params"]
    qs = sorted({q for pair in LEVELS.values() for q in pair})
    models = {q: quantile_model(run, q, params, F_tr, y_tr, F_stop, y_va[stop]) for q in qs}
    pred = {q: (m.predict(F_cal), m.predict(F_te)) for q, m in models.items()}

    rows, intervals90 = [], None
    for level, (ql, qh) in LEVELS.items():
        (lo_cal, lo_te), (hi_cal, hi_te) = pred[ql], pred[qh]
        print(f"  {level}%: raw quantiles cross (low > high) for "
              f"{np.mean(lo_te > hi_te):.2%} of test rows", flush=True)
        cal_iv, cut = build_intervals(level, lo_cal, hi_cal, p_cal, y_va[cal],
                                      lo_cal, hi_cal, p_cal)
        te_iv, _ = build_intervals(level, lo_cal, hi_cal, p_cal, y_va[cal], lo_te, hi_te, p_te)
        for method in ("cqr", "fixed", "raw"):
            c = summarize(y_va[cal], p_cal, cal_iv[method])["coverage"]
            if method != "raw":   # conformal: at least the level on calibration, by construction
                check(f"{method} {level}% calibration coverage >= {level}%", c >= level / 100,
                      f"({c:.3f})")
            check(f"{method} {level}% low <= high", bool(np.all(te_iv[method][0] <= te_iv[method][1])))
            rows.append(dict(run=run, level=level, method=method, calibration_coverage=c,
                             correction_log=cut.get(method, 0.0),
                             **{f"test_{k}": v for k, v in summarize(y_te, p_te, te_iv[method]).items()}))
        if level == 90:
            intervals90 = te_iv

    table = pd.DataFrame(rows)
    table.to_csv(OUT / f"intervals_{run}.csv", index=False)
    groups = by_group(y_te, F_te, intervals90, run)
    groups.to_csv(OUT / f"intervals_by_group_{run}.csv", index=False)
    pd.DataFrame({"actual_log": y_te, "pred_log": p_te,
                  "cqr90_low_log": intervals90["cqr"][0], "cqr90_high_log": intervals90["cqr"][1]}
                 ).to_csv(OUT / f"test_intervals_{run}.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.drop(columns="run").round(3).to_string(index=False))
        g = groups[groups.group != "country"]
        print(g.round(3).to_string(index=False))
        worst = groups[groups.group == "country"].sort_values("cqr_coverage").head(3)
        print("lowest country coverage (CQR 90%):\n", worst.round(3).to_string(index=False))

    for name, plot in (("intervals_coverage", lambda pth: plot_coverage(groups, run, pth)),
                       ("intervals_examples", lambda pth: plot_examples(y_te, p_te, intervals90["cqr"],
                                                                        run, pth))):
        path = OUT / f"{name}_{run}.png"
        plot(path)
        if run == "A":
            FIGURES.mkdir(parents=True, exist_ok=True)
            shutil.copy(path, FIGURES / path.name)
    print(f"saved {OUT} ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
