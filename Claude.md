# Developer Salary Intelligence

## What this is
A portfolio project: predicting developer salaries from 16 years (2011-2026) of
Stack Overflow Developer Survey data. It extends a 3-person UC Davis ECS 171
(Fall 2026) team project that I led; I'm now continuing it independently to put
on my resume and talk about in interviews.

## How to work with me
- I'm a CS student still learning. Explain what you're doing and why, in plain
  language, especially for anything ML or deployment related.
- Work in small steps. Plan big changes before making them.
- I need to understand every line I keep (interviewers will ask), so explain
  non-obvious code and point out trade-offs.
- After any change to the pipeline, run (from the repo root)
  `python -m salary_intel.train_final --check` and confirm it still gives 522
  columns and validation RMSE ~0.6779 (0.6783 on the original data in
  `combined/all_years_fixed_original.csv`). (Needs `pip install -e .` once.)
- Commit after each working step with a clear message.

## Data
- The modeling dataset is `combined/all_years_fixed.csv` (386,701 rows), with the
  2025-2026 fixes (MainBranch/CodeMain, new job-type and industry wordings; see
  README "Data fixes"). The pre-fix table is `combined/all_years_fixed_original.csv`.
  Both are on my machine only, NOT in git. Never commit data files or `results/*.joblib`.
  No CSVs are tracked: the three merge inputs are rebuilt from the raw files
  with `python -m salary_intel.build_premerge` (2011-2016),
  `build_harmonized` (2017-2021) and `build_cleaned_v2` (2022-2026).
- Load it with `pd.read_csv(path, keep_default_na=False, na_values=[""])` so real
  answers like "None"/"NA" stay as text.
- Raw survey: 803,388 responses; cleaning removed students/unemployed/hobbyists
  and salaries outside $1,000-$1,000,000.

## Current pipeline (src/salary_intel/salary_pipeline.py is the clean version)
- Target: `y = log(Comp_USD_Annual)`.
- 19 input features; categories use "Not asked" (question absent that year) or
  "No answer" (skipped).
- `survey_year` is a plain number, never one-hot.
- Phase 5 imputation: Age for 2017 (donor from 2016/2018), YearsCodePro via
  regression (missing 2011-2016 and 2025-2026). WorkExp dropped after.
- Phase 6: squared terms, log10 OrgSize, 0/1 columns for multi-answer lists,
  one-hot for single-answer categories, StandardScaler -> 522 columns.
- Everything that learns is fit on training data only (no leakage).
- Splits: Run A (time-based) train 2011-2024, validate 2025, test 2026.
  Run B (random 70/15/15, stratified by year, random_state=42).
- Every model drops the OpSys input (`DROP` in evaluate.py): OS wasn't asked in 2026.
- Results below are on the corrected data, all models re-tuned on validation, test
  scored once. Original-data results are in README (collapsed) and results/original_data/.
- Elastic net (rescaled per Zou & Hastie 2005; settings from
  `python -m salary_intel.evaluate --search`, full training set, resumable; `--sample 50000`
  is the class notebooks' time-saving search and reproduces their frozen choices):
  alpha ~0.00072, l1_ratio 0.5 (A); ~0.00019, 0.7 (B). Run A test RMSE 0.702, R^2 0.53,
  ~$21.8k, mean error +0.10 (original data, full-data tuning: 0.786, -0.36; notebook
  0.782); Run B RMSE 0.658, ~$14.3k.
- Best: LightGBM plain (`src/salary_intel/train_trees.py`, `results/lgbm_params_{A,B}.json`):
  Run A test RMSE 0.670, R^2 0.57, ~$19.3k, mean error +0.02 (detrended 0.685, +0.12).
  Run B RMSE 0.623-0.624, ~$13.3k (variants tie). Validation also picks plain on Run A.
- CatBoost (`--model catboost`): Run A plain 0.683, detrended 0.696; Run B 0.629.
  14 trials per variant at learning rate 0.15 (vs LightGBM 60 at 0.05).
- Web demo (`app/main.py`, FastAPI; logic in `serve.py`): LightGBM plain from
  `python -m salary_intel.deploy_model` (settings tuned on 2026: same as Run A's, 499 trees,
  val 0.663; refit on all years) + CQR 90% range calibrated on half of 2026.
  `python -m salary_intel.serve --check` = form round trip on real 2026 rows.
- Tree features drop the `YearsCodePro_imputed` flag: it is a pure era marker
  (1 for 2011-2016 and 2025-2026, ~0 otherwise).

## Roadmap (do in this order)
1. Restructure repo (src/, app/, notebooks/, archive/), stop tracking CSVs,
   write README with credit line: "Extends a team project from UC Davis ECS 171
   (Fall 2026), which I led."
1b. Make the merge inputs reproducible (after the restructure):
    - [done] 2011-2016: src/salary_intel/build_premerge.py runs the cleaning
      notebooks (raw -> data/clean/canonical_{year}.csv; matches
      archive/clean_dataset/ and regenerates the missing 2016 file), then a
      keep/rename table -> data/premerge_cleaned_dataset/. Byte-identical to the
      old tracked files; now untracked. The table was traced from the committed
      files, not built from the spreadsheet (its 2011-2016 columns hold raw
      headers, so it couldn't be cross-checked automatically).
    - [done] 2017-2021: src/salary_intel/build_harmonized.py (clean_survey ->
      data/clean/{year}_basic.csv -> harmonize -> data/harmonized/) reproduces
      the old tracked files byte for byte; data/harmonized/ is now untracked.
    - [done] 2022-2026: src/salary_intel/build_cleaned_v2.py (clean_survey ->
      data/clean/survey_{year}_cleaned.csv -> keep/rename table -> data/cleaned_v2/)
      reproduces the old tracked files byte for byte; data/cleaned_v2/ is now
      untracked. It keeps the old step's spreadsheet deviations on purpose
      (2023 AIAcc/AIBen swap, 11 unrenamed 2026 columns; marked "# sheet:").
      Fixing them is a later change, because it changes the merged data.
    Each is done when its output matches the tracked files exactly. Once a
    folder can be fully recreated by code, it can be untracked.
2. LightGBM (`train_trees.py`) on the same splits and metrics; CatBoost as a
   comparison. Compare against elastic net fairly.
   [done: LightGBM and CatBoost, plain + detrended variants, all beat the
   elastic net on both runs; LightGBM is best.]
3. SHAP explanations (global importance + per-prediction).
   [done: src/salary_intel/explain.py on LightGBM plain (the best model; VARIANT switch
   for detrended), Run A test. Country dominates (mean |SHAP| 0.47), then YearsCodePro
   (0.16), OrgSize (0.09); plain CatBoost agrees (Spearman 0.97). Originally run on
   detrended, where it found `OpSys_Not asked` = era marker (OS not asked in
   2017 + 2026). Fixed: audit of 2025-2026 format changes, data fixes, OS dropped,
   all models re-tuned and re-scored; old results kept as "original data".]
4. Prediction intervals: quantile regression and/or conformal prediction;
   check coverage on 2026.
   [done: src/salary_intel/intervals.py, CQR on LightGBM plain (quantile models reuse
   plain's settings; validation split 50/50 into early-stop and calibration halves).
   90% ranges cover 90.0% of 2026 (Run A) and 89.9% (Run B); typical range $81k ->
   $38k-$173k. Fixed-width baseline also ~90% overall but covers only 53% of Ukraine,
   81% of India, 80% of juniors on 2026; CQR covers 84-95% per country.]
5. Drift analysis: train up to year N, test on N+1, plot error by year.
   [done: src/salary_intel/drift.py, test years 2020-2026 (train <= N-2, validate N-1, test N),
   every model re-tuned per fold; fold 2026 reproduces Run A exactly. LightGBM plain best on
   average (0.646) and in 5/7 years (detrended wins 2020, 2022); trees beat the elastic net
   every year; CQR 90% coverage 88-91% each year. Staleness vs a fresh model on the same year:
   +0.011 RMSE after 1 extra year, ~+0.03 after 2-4. `--phase report` redraws from saved preds.]
6. Deploy: FastAPI + Docker, host publicly; add MLflow, tests, GitHub Actions.
   [done: deploy_model.py (settings tuned on 2026, refit on all years + CQR 90% range),
   FastAPI app (app/main.py, serve.py), 38 pytest tests (fake survey; real-data tests skip
   without data), Dockerfile + GitHub Actions CI, hosted on Render's free plan
   (render.yaml) at https://dev-salary-estimator.onrender.com. HF Docker Spaces now need PRO,
   so the model file lives in a public HF *model* repo (hsdeveloper/dev-salary-estimator-model)
   and the Docker build downloads it, pinned to a commit + SHA-256. After rebuilding the
   model: scripts/publish_model.py, then update MODEL_URL/MODEL_SHA256 in the Dockerfile.
   Still open: MLflow.]

## Traps for tree models
- Trees can't extrapolate `survey_year`: they treat 2026 like 2024 (no wage
  growth). Try inflation-adjusting salaries (CPI) or letting a linear model
  handle the year trend.
- Keep the Phase 5 YearsCodePro imputation. If left blank, trees learn
  "blank = 2011-2016 respondent" and apply it to all 2025-2026 rows.
- Trees don't need squared terms, scaling, or one-hot for single-answer
  categories (use pandas `category` dtype, with categories fixed from training).
  Multi-answer lists still need 0/1 columns.

## Known limitations
Nominal (not inflation-adjusted) salaries; salary bands 2011-2014; survey not a
random sample; new 2025-2026 job-type/industry answers without an older equivalent
grouped as "Other"; LearnCode wording changes left alone; OS dropped (costs ~0.003
RMSE on Run B); language count overlaps the language 0/1 columns.
