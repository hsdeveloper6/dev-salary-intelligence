# Developer Salary Intelligence

Predicting developer salaries from 16 years (2011-2026) of the
[Stack Overflow Developer Survey](https://survey.stackoverflow.co/).

Extends a team project from UC Davis ECS 171 (Fall 2026), which I led.

**Live demo:** https://dev-salary-estimator.onrender.com (API docs at
[/docs](https://dev-salary-estimator.onrender.com/docs); free hosting sleeps when idle, so the
first visit can take about a minute). Model:
[huggingface.co/hsdeveloper/dev-salary-estimator-model](https://huggingface.co/hsdeveloper/dev-salary-estimator-model).

## Results

Two splits:
- **Run A** (time-based) trains on 2011-2024, validates on 2025 and tests on 2026.
  This is the honest number for "predict a new year's salaries".
- **Run B** (random 70/15/15, stratified by year) is easier, because the test years
  were also seen in training.

Every model uses the same rows, the same metrics, and settings chosen on
validation only, then frozen before the test set was scored once
(`src/salary_intel/evaluate.py`, `train_trees.py`).

**Test results, Run A (2026), corrected data:**

| Model | RMSE (log) | R² | Median $ error | Mean error (log) |
|---|---|---|---|---|
| Elastic net | 0.702 | 0.53 | $21.8k | +0.10 |
| LightGBM, plain | **0.670** | **0.57** | **$19.3k** | +0.02 |
| LightGBM, detrended | 0.685 | 0.56 | $20.6k | +0.12 |
| CatBoost, plain | 0.683 | 0.56 | $19.7k | +0.02 |
| CatBoost, detrended | 0.696 | 0.54 | $21.3k | +0.13 |

**Test results, Run B, corrected data:**

| Model | RMSE (log) | R² | Median $ error | Mean error (log) |
|---|---|---|---|---|
| Elastic net | 0.658 | 0.61 | $14.3k | −0.01 |
| LightGBM, plain | 0.624 | 0.65 | $13.3k | −0.00 |
| LightGBM, detrended | **0.623** | 0.65 | $13.3k | −0.00 |
| CatBoost, plain | 0.629 | 0.64 | $13.4k | −0.01 |
| CatBoost, detrended | 0.629 | 0.64 | $13.4k | −0.01 |

"Corrected data" means the 2025-2026 fixes described in [Data fixes](#data-fixes-for-2025-2026):
the OS question is dropped for every model, and new 2025-2026 answer wordings are mapped to
older equivalents. Every model was re-tuned on validation after the fixes, and each test set
was scored once.

- **Models:**
  - The elastic net is rescaled per Zou & Hastie 2005. Its settings come from a validation
    search on the full training set (`python -m salary_intel.evaluate --search`): 7 l1 ratios,
    alpha from 1 down to 1e-4 always, then on toward 1e-6 until 3 alphas in a row stop
    improving. All fits converged and no pick sat at the bottom of the grid. Picks:
    alpha ≈ 0.00072, l1_ratio 0.5 (Run A); alpha ≈ 0.00019, l1_ratio 0.7 (Run B).
  - The class notebooks tuned on a 50,000-row sample to save time. `--sample 50000` repeats
    that and picks their frozen settings exactly. Sample tuning would have scored 0.699
    (Run A) and 0.658 (Run B) on test: within ±0.003 of the full-data search.
  - LightGBM was tuned with 60 random-search trials per variant (learning rate 0.05),
    with early stopping on validation.
  - CatBoost is 10-20x slower per fit here, so it got 14 trials per variant (learning
    rate 0.15): 8, then 6 more. On the original data a second round improved validation
    RMSE by at most 0.0002, so the gap to LightGBM isn't from too little tuning.
  - The *detrended* variant fits a straight line of log salary vs year on the training
    rows, and the trees learn what the line misses. Trees can't extrapolate a year they
    haven't seen, and the line carries wage growth into 2026.
- **What the fixes changed (Run A):** before them, every model guessed 2026 too low or
  needed the year line to make up for it (elastic net mean error −0.35, about 30% too low).
  The old 2026 rows looked different from training only because of how the survey asked
  things: every 2026 row was "MainBranch: Not asked", "OS: Not asked" (otherwise seen only
  in 2017), and 15% of 2026 respondents ticked only job titles that were new that year, so
  they looked as if they had ticked none. With those fixed, the elastic net's 2026 RMSE
  drops from 0.786 to 0.702 (both tuned on the full training set), and its mean error goes
  from −0.36 to +0.10. The fixes were made together, so this doesn't split the gain
  between them.
- **Plain now beats detrended on Run A.** The detrended variants guess about 12-13% too
  high on 2026, the plain ones about 2%. Validation agrees this time: plain is ahead on
  2025 for both models (LightGBM 0.6552 vs 0.6556, CatBoost 0.6646 vs 0.6658). On the
  original data, detrended won on 2026 partly because its year line offset the
  survey-format markers above.
- **Run B got slightly worse for every model (+0.003-0.004 RMSE).** Run B has no future
  year, so this is real information OS carried. It's the price of dropping a column that
  2026 didn't ask.
- **LightGBM beats CatBoost** on both runs, on validation and test.
- **Grid edges:** LightGBM's chosen `feature_fraction` (0.5) is the smallest value searched
  in every variant, and two detrended picks use the largest `lambda_l2` (100). The grid is
  kept the same as on the original data, so the two tables compare like for like.

<details>
<summary>Original data (before the 2025-2026 fixes, OS kept)</summary>

**Test results, Run A (2026):**

| Model | RMSE (log) | R² | Median $ error | Mean error (log) |
|---|---|---|---|---|
| Elastic net (notebook, sample-tuned) | 0.782 | 0.42 | $28.6k | −0.35 |
| Elastic net (full-data tuning) | 0.786 | 0.41 | $28.8k | −0.36 |
| LightGBM, plain | 0.693 | 0.54 | $21.0k | −0.13 |
| LightGBM, detrended | **0.683** | **0.56** | **$20.6k** | +0.06 |
| CatBoost, plain | 0.715 | 0.52 | $22.6k | −0.18 |
| CatBoost, detrended | 0.698 | 0.54 | $20.9k | +0.08 |

**Test results, Run B:**

| Model | RMSE (log) | R² | Median $ error | Mean error (log) |
|---|---|---|---|---|
| Elastic net (notebook, sample-tuned) | 0.654 | 0.61 | $14.1k | −0.01 |
| Elastic net (full-data tuning) | 0.654 | 0.61 | $14.2k | −0.01 |
| LightGBM, plain | 0.621 | 0.65 | $13.2k | −0.00 |
| LightGBM, detrended | 0.621 | 0.65 | $13.2k | −0.00 |
| CatBoost, plain | 0.626 | 0.65 | $13.4k | −0.01 |
| CatBoost, detrended | 0.626 | 0.65 | $13.4k | −0.00 |

Elastic net, notebook: alpha ≈ 0.00139, l1_ratio 0.95 (Run A); alpha ≈ 0.00072, l1_ratio 0.99
(Run B). Full-data tuning on the same data: alpha 0.0001, l1_ratio 0.7 (Run A, the choice
`CURRENTmodeling.ipynb` reached before its search was cut short); alpha ≈ 0.00019, l1_ratio 0.7
(Run B).
On 2025 validation the LightGBM variants tied (0.6507 vs 0.6508) and plain CatBoost was
ahead (0.6589 vs 0.6622); detrended won only on 2026. Results and models are kept in
`results/original_data/` (not in git).

</details>

## What drives the predictions (SHAP)

`python -m salary_intel.explain` explains the best model (LightGBM plain, Run A) on the 12,157
people in the 2026 test set. SHAP splits every prediction into one contribution per input, and
the contributions add up exactly to the prediction:

    predicted log salary = base value + sum of the contributions

The base value is the model's average prediction over the training rows (about $51.6k, low
because it includes 2011-2014 salaries).

The target is log salary, so a contribution of +0.69 doubles the predicted salary, and −0.69
halves it.

![Mean |SHAP| per input](docs/figures/importance_grouped.png)

- **Country dominates:** its average contribution is 0.47 log units, about ×1.6 either way.
  Next come years of professional coding (0.16) and company size (0.09).
- **Country effects on the 2026 test set, compared with the average person:**
  - the US ×2.0, Switzerland ×1.9, Australia ×1.5, the UK and Canada ×1.4, Germany ×1.2;
  - India ×0.34, Ukraine ×0.41, Brazil ×0.45.

  ![Country effects](docs/figures/effect_Country.png)
- **Experience pays off quickly, then flattens.** Going from 0 to about 10 years of professional
  coding raises the prediction by about 0.7 log units (×2). After about 12 years the curve is
  nearly flat.

  ![Years coding professionally](docs/figures/effect_YearsCodePro.png)
- **One person's prediction:** the waterfall below is the respondent whose prediction is the
  median, chosen by that rule rather than hand-picked. It starts at the base value and adds each
  input: a Dutch developer at a 7,500-person company, predicted $81k (actual $91k).

  ![One prediction explained](docs/figures/waterfall_p50.png)
- **Single columns:** the beeswarm shows the top 20 columns before grouping. Each dot is one
  person: [docs/figures/beeswarm_columns.png](docs/figures/beeswarm_columns.png).
- **Stability:**
  - The ranking of the 17 inputs is similar on a 10,000-row training sample (Spearman 0.90).
  - Plain CatBoost relies on almost the same inputs (Spearman 0.97), with the same top 3.
- **A leak found by SHAP, now fixed:** on the original data the 4th most important single
  column was `OpSys_Not asked`. The operating-system question was left out only in 2017 and 2026,
  so the model learned "not asked" from 2017 respondents and lowered every 2026 prediction by
  about 8%. Like the `YearsCodePro_imputed` flag dropped earlier, it marked the survey era, not
  salary. That led to an audit of every input for 2025-2026 format changes (see
  [Data fixes](#data-fixes-for-2025-2026)). After the fixes, no input moves every 2026 prediction
  the same way: the largest average shift is years of professional coding (+0.10, but in
  opposite directions for 19% of people), and `survey_year` adds only +0.02. MainBranch, which
  used to be "Not asked" for all of 2026, is no longer among the largest shifts.
- **Caveat:** SHAP shows what the model relies on, not what causes higher pay. Related inputs
  share credit: Age, years coding and professional years move together, and so do country and
  remote work.

Values come from `shap.TreeExplainer`, which uses LightGBM's own exact TreeSHAP. The script
checks that:
- the saved model reproduces the test RMSE;
- the contributions add up to every prediction;
- grouping the 0/1 columns into their questions keeps every total.

## How sure is each prediction (prediction intervals)

`python -m salary_intel.intervals --run A` (and `--run B`) turns the best model's single guess
into a range with a stated hit rate, e.g. "90% chance this person earns between $38k and $173k",
and checks that promise on the test set.

**Method: conformalized quantile regression (CQR, Romano et al. 2019).**
1. **Adaptive ranges:** two extra LightGBM models predict a low and a high salary (the 5th and
   95th percentile for a 90% range) for someone with these answers. They learn that pay varies
   more for some people than others. They reuse plain LightGBM's tuned settings, with only the
   objective changed.
2. **Calibration:** on held-out data, measure how often people fall outside their range, then
   widen every range by the amount that puts exactly 90% inside. This step is needed: the raw
   quantile models only reach about 86%.
3. **Baseline:** the prediction ± one fixed width for everyone, calibrated the same way.

The validation set is split in two: one half stops the quantile models' training, the other
calibrates. The test set is used once.

**Test results (90% ranges):**

| | Covered | Average width (log) | Range for a typical prediction |
|---|---|---|---|
| Run A (2026), adaptive (CQR) | **90.0%** | 1.76 | $81k → $38k-$173k |
| Run A (2026), fixed width | 89.8% | 1.84 | $81k → $32k-$204k |
| Run A (2026), raw quantiles, no calibration | 85.9% | 1.55 | $81k → $43k-$156k |
| Run B, adaptive (CQR) | **89.9%** | 1.73 | $64k → $31k-$136k |
| Run B, fixed width | 89.8% | 1.65 | $64k → $28k-$146k |

80% ranges behave the same way: 80.4% covered on 2026 (Run A, CQR), 79.8% on Run B.

- **The promise holds on a new year.** The ranges were calibrated on 2025 and cover 90.0% of 2026
  salaries. The guarantee assumes new people look like the calibration people; 2025 and 2026 are
  close enough here. Repeating this for every year from 2020 to 2026 gives 88-91% (see drift
  below).
- **Adaptive ranges are fair across groups; fixed ones aren't.** Both methods hit 90% overall,
  but a single width is too narrow where pay varies a lot and too wide where it doesn't:

  ![90% coverage by country](docs/figures/intervals_coverage_A.png)

  On 2026, the fixed width covers only 53% of Ukrainian, 76% of Brazilian and 81% of Indian
  respondents, and 80% of people with 0-2 years of professional experience, while covering
  95-97% in the US, UK and Switzerland. The adaptive ranges cover 90% of Ukrainians and Indians,
  87% of juniors, and are narrower for the US (worst country: Brazil at 84%). Run B shows the
  same pattern (worst country: 89% adaptive vs 68% fixed).
- **On 2026 the adaptive ranges are also narrower on average** (1.76 vs 1.84 log units). On
  Run B they are slightly wider (1.73 vs 1.65): the price of covering every group.
- **The ranges are wide.** A typical 90% range spans about ×4.5 (e.g. $38k to $173k). People with
  the same answers really do earn very different amounts, so this is the honest uncertainty, not
  a flaw in the method.

  ![Predictions with 90% ranges](docs/figures/intervals_examples_A.png)

**Caveats:**
- the quantile models aren't tuned separately;
- the fixed-width baseline's point model picked its number of trees on the whole validation set,
  so its calibration is very slightly optimistic. CQR's own models don't have this issue.

## How the models age (drift)

Run A tests on one year, 2026, and one year can be lucky or unlucky. `drift.py` repeats Run A
for every test year from 2020 to 2026:
- train on all years up to two years before the test year;
- use the year before for tuning, early stopping and calibrating the ranges;
- test on the year itself.

Every model is **re-tuned from scratch in every fold**, with the same searches as the main
results, so no fold sees its test year. The 2026 fold is exactly Run A and reproduces its numbers
(LightGBM 0.67042, CatBoost 0.68274, elastic net 0.70187, 90.0% coverage), which checks the fold
code. 2020 is the earliest possible test year: the professional-experience fill-in for 2011-2016
is learned from 2018+ rows.

Each fold's models are also scored on every later year (the 2020 fold on 2021-2026, and so on),
which shows how fast a model goes stale.

![Error and bias on the next year](docs/figures/drift_next_year.png)

**Next-year test RMSE (log salary)**, lowest per year in bold:

| Test year | LightGBM plain | LightGBM detrended | CatBoost plain | CatBoost detrended | Elastic net | 90% range coverage |
|---|---|---|---|---|---|---|
| 2020 | 0.685 | **0.676** | 0.691 | 0.681 | 0.728 | 91.2% |
| 2021 | **0.619** | 0.620 | 0.627 | 0.632 | 0.641 | 90.8% |
| 2022 | 0.650 | **0.645** | 0.653 | 0.651 | 0.674 | 89.8% |
| 2023 | **0.586** | 0.594 | 0.597 | 0.594 | 0.628 | 91.1% |
| 2024 | **0.650** | 0.667 | 0.662 | 0.679 | 0.682 | 89.2% |
| 2025 | **0.665** | 0.668 | 0.677 | 0.678 | 0.687 | 88.1% |
| 2026 | **0.670** | 0.685 | 0.683 | 0.696 | 0.702 | 90.0% |
| Average | **0.646** | 0.651 | 0.656 | 0.659 | 0.678 | 90.0% |

- **The ranking from Run A holds in every year.**
  - Every tree model beats the elastic net in all 7 years.
  - LightGBM beats CatBoost in all 7 years. The variant that wins differs: in 2020 and 2022
    the best LightGBM is detrended.
  - LightGBM plain is best overall and wins 5 of 7 years.
- **Year-to-year swings are bigger than the gaps between models.** LightGBM plain ranges from
  0.586 (2023) to 0.685 (2020). Some years are simply harder to predict; the differences
  between models are a few hundredths. So a single test year can't separate close models,
  and the 7-year average is the fairer comparison.
- **Plain vs detrended: the year line isn't a free win.** Detrended wins on test in 2020 and
  2022 and loses in the other five years. Its year line keeps adding about 4% a year, so it
  overshoots when the survey's pay stalls. 2024 is the clearest case: the median fell from
  $75k to $70k, and detrended LightGBM was +0.16 too high on average. Validation picked the
  test winner in 12 of 14 cases (LightGBM and CatBoost × 7 years). Letting validation choose
  each year gives LightGBM an average of 0.6455, the same as always using plain (0.6463).
  "Plain by default" is therefore a safe rule.
- **Plain models lean low in the earlier years** (−0.04 to −0.11 for 2020-2022): trees can't
  extrapolate pay growth. From 2023 on their bias stays within ±0.05.
- **The 90% ranges keep their promise.** Coverage on the next year is 88-91% in every year, 90.0%
  on average, with each year's ranges calibrated only on the year before.

![How models age](docs/figures/drift_staleness.png)

- **Models go stale slowly but steadily.** The left panel compares each old model with a fresh
  model on the same year, which cancels out how hard each year is. LightGBM plain loses about
  0.011 RMSE after one extra year, 0.03 after 2-4 extra years, and 0.05-0.07 after 5-6. The
  elastic net goes stale faster. The 6- and 7-year points rest on only 2 folds and 1 fold, so
  they're noisy.
- **Old ranges slowly lose coverage.** Coverage falls from 90% (next year) to 89% (3-4 years
  ahead) and 87% (7 years ahead). Retraining and recalibrating every year keeps it at 90%.

**Caveats:**
- Year-to-year differences also reflect survey changes: who answered, which questions were
  asked, and fill-ins like the 2025-2026 professional experience. They aren't pure salary drift.
- Salaries are nominal (not inflation-adjusted).
- CatBoost gets 14 tuning trials per variant (LightGBM gets 60), as in the main results.
- The earliest folds train on fewer years (the 2020 fold: 2011-2018, 119k rows). Folds before
  2022 have no WorkExp-based fill-in for professional experience, so their 2025-2026 rows use
  the backup fill-in (YearsCode only).

## Data

- **Source:** the official survey files (`python -m salary_intel.download_data`
  fetches them into `data/<year>/`).
- **Size:** 803,388 raw responses. Cleaning removed students, unemployed people
  and hobbyists, and salaries outside $1,000-$1,000,000. The modeling table is
  `combined/all_years_fixed.csv`, with 386,701 rows. It's not in git.
- **Schema mapping:** questions and answer options change from year to year.
  [`docs/SO_Survey_Schema_Harmonization_2011-2026.xlsx`](docs/SO_Survey_Schema_Harmonization_2011-2026.xlsx)
  maps every year's columns to one shared set of names.
  [`harmonize.py`](src/salary_intel/harmonize.py) puts that mapping into code.

### Data fixes for 2025-2026

The SHAP audit found inputs where 2025-2026 respondents looked different only because the
survey changed its questions. The fixes are in `notebooks/MASTERcleanfixMergedData_v2.ipynb`
(the original table is kept on disk as `combined/all_years_fixed_original.csv`, not in git):

- **MainBranch:** 2026 asked it as `CodeMain`, with new wordings. The schema spreadsheet maps
  CodeMain to MainBranch, but the merge skipped the rename, so every 2026 row was "Not asked".
  Now "I create code as a primary part of my job" maps to "I am a developer by profession", and
  the other wordings to "not primarily a developer".
- **OS:** not asked in 2026 at all, so there's nothing to map. The `OpSys` input is dropped for
  every model (`DROP` in `evaluate.py`).
- **Job type and industry:** 2025-2026 added new options. One rule: a new answer that means the
  same as an older one maps to it (e.g. "AI/ML engineer" → "Data scientist or machine learning
  specialist", "Broadcasting or publishing" → "Media & Advertising Services"); any other new
  answer maps to "Other", because people in that role in earlier years had to pick "Other".
- **Left as is:** LearnCode, a minor input.

Only 2025-2026 rows changed (14,534 rows, in MainBranch, DevType and Industry); the row count
stays 386,701. Training years are untouched, so the elastic-net pipeline still has 522 columns.

### Data flow

```
data/<year>/results.csv  (raw, downloaded)
  ├─ 2011-2016  python -m salary_intel.build_premerge
  │                 notebooks/cleaning/clean_20XX_canonical ──> data/clean/canonical_20XX.csv
  │                 keep + rename ──> data/premerge_cleaned_dataset/final_canonical_20XX.csv
  ├─ 2017-2021  python -m salary_intel.build_harmonized
  │                 clean_survey ──> data/clean/{year}_basic.csv
  │                 harmonize    ──> data/harmonized/{year}_droppedcols.csv
  └─ 2022-2026  python -m salary_intel.build_cleaned_v2
                    clean_survey      ──> data/clean/survey_{year}_cleaned.csv
                    keep + rename     ──> data/cleaned_v2/survey_{year}_v2.csv
                         │
        notebooks/combinemerge ──> combined/all_years.csv
        notebooks/MASTERcleanfixMergedData_v2 ──> combined/all_years_fixed.csv
                         │
        notebooks/CURRENTmodeling (Run A), V3_RUNB_CURRENTmodeling (Run B),
        phase8, phase9  ──>  src/salary_intel/salary_pipeline.py + train_final.py
```

### Rebuilding the merge inputs

No data is tracked in git. The three merge inputs that `combinemerge.ipynb`
reads are rebuilt from the raw survey files, each one byte for byte identical
to the files the team originally committed:

```bash
python -m salary_intel.download_data       # raw files -> data/<year>/
python -m salary_intel.build_premerge      # 2011-2016 -> data/premerge_cleaned_dataset/  (~1 min)
python -m salary_intel.build_harmonized    # 2017-2021 -> data/harmonized/
python -m salary_intel.build_cleaned_v2    # 2022-2026 -> data/cleaned_v2/
```

Then run `notebooks/combinemerge.ipynb` and
`notebooks/MASTERcleanfixMergedData_v2.ipynb` to make `combined/all_years_fixed.csv`.

`build_premerge` runs the 2011-2016 cleaning notebooks in order, in a temporary
folder: later notebooks read alias tables that earlier ones write.

`build_cleaned_v2` reproduces the old step exactly, including places where it
disagrees with the schema spreadsheet. In 2023, `AIAcc`/`AIBen` are swapped
compared with 2024 (Stack Overflow swapped the raw names that year). In 2026,
11 columns keep their raw names (e.g. `Education`, `LanguagesHaveWorkedWith`)
instead of the canonical ones. Each rule is marked `# sheet:` in the module.

## Pipeline

- **Target:** `log(Comp_USD_Annual)`. Using the log makes errors relative, so being
  $10k off matters more at $40k than at $400k.
- **19 inputs:**
  - Numbers: age, years coding, professional years, company size, language count, survey year.
  - Single-answer categories: country, industry, education, remote work, role,
    purchasing influence.
  - Multi-answer lists: job type, languages used/wanted, OS, employment, how you learned.
- **Missing answers:** a category is labelled "Not asked" if the question didn't
  exist that year, and "No answer" if the person skipped it.
- **Imputation, fit on training data only:**
  - Age for 2017 comes from similar 2016/2018 respondents.
  - Professional years (missing 2011-2016 and 2025-2026) come from a regression on
    years coding, age and work experience.
- **Features:**
  - Squared terms for age and experience, and log10 of company size.
  - 0/1 columns for multi-answer lists, and one-hot columns for single-answer categories.
  - Standard scaling. The result is 522 columns.

Every step that learns something (medians, regressions, encoders, scalers) is fit
on the training split only, then replayed unchanged on validation, test and the
web demo.

## Layout

```
src/salary_intel/   Python package
  salary_pipeline.py   preprocessing (Phases 3, 5, 6) as one SalaryPreprocessor object
  evaluate.py          shared splits, metrics, DROP list, elastic-net search and reference
  tree_features.py     features for tree models (TreePreprocessor)
  train_trees.py       LightGBM / CatBoost: --tune on validation, --test with frozen settings
  explain.py           SHAP explanations of the best model -> results/shap/, docs/figures/
  intervals.py         prediction intervals (CQR) for the best model -> results/intervals/
  drift.py             re-tunes every model per test year 2020-2026 -> results/drift/, docs/figures/
  deploy_model.py      the web demo's model: --tune on 2026, --build on all years -> results/deploy/
  serve.py             model logic for the web server (prediction, 90% range, SHAP factors)
  train_final.py       --check reproduces Run A (pipeline check)
  build_premerge.py    rebuilds data/premerge_cleaned_dataset/ (2011-2016) from the raw files
  build_harmonized.py  rebuilds data/harmonized/ (2017-2021) from the raw files
  build_cleaned_v2.py  rebuilds data/cleaned_v2/ (2022-2026) from the raw files
  clean_survey.py, harmonize.py, explore_survey.py, download_data.py
app/                FastAPI web demo (see app/README.md)
tests/              pytest suite (fake survey + tiny model, so it runs without the data)
scripts/            tiny_bundle.py (fake-data model for CI), publish_model.py / fetch_model.py (model on the HF Hub)
render.yaml         hosting on Render (free plan; builds the Dockerfile on every push)
Dockerfile          web demo image (pinned versions in requirements-serve.txt)
.github/workflows/  CI: tests + Docker build/smoke test on every push
notebooks/          modeling, merge and EDA notebooks; cleaning/ = per-year cleaning + EDA
docs/               schema mapping spreadsheet; figures/ = plots used in this README
data/               raw downloads and everything rebuilt from them (ignored)
archive/            superseded notebooks (plus ignored old CSV outputs on disk)
```

## Run it

```bash
pip install -e .                               # installs salary_intel and its dependencies
python -m salary_intel.train_final --check     # 522 columns, Run A validation RMSE 0.6779 (0.6783 on the original data)
python -m salary_intel.deploy_model --tune     # demo model settings: train 2011-2025, pick on 2026 (~30 min; resumable)
python -m salary_intel.deploy_model --build    # demo model on all years + 90% range -> results/deploy/model.joblib (~2 min)
python -m salary_intel.serve --check           # the web form reproduces real 2026 answers exactly
uvicorn app.main:app --reload                  # web demo at http://127.0.0.1:8000 (API docs at /docs)
pip install -e ".[dev]" && pytest               # 38 tests, ~15 s (real-data tests skip if data/model are missing)

# the web demo as a Docker container (image ~820 MB; first build ~8 min, then cached)
cp results/deploy/model.joblib model/          # optional: without it, the build downloads the pinned model
docker build -t salary-intel .                 #   from huggingface.co/hsdeveloper/dev-salary-estimator-model
docker run -p 7860:7860 salary-intel           # http://localhost:7860
python scripts/publish_model.py                # after rebuilding the model: upload it to the Hub, then paste
                                               #   the printed MODEL_URL / MODEL_SHA256 into the Dockerfile

python -m salary_intel.evaluate --search --run A   # elastic-net search on validation -> results/enet_params_A.json
                                                   #   (full training set: ~40 min Run A, ~1h45 Run B; resumable)
python -m salary_intel.evaluate --csv combined/all_years_fixed_original.csv   # reproduces phase9's test RMSE (original data)
python -m salary_intel.train_trees --run A --tune [--append]   # LightGBM search, validation only (~15-30 min)
python -m salary_intel.train_trees --run A --model catboost --tune --trials 8   # CatBoost search (~1 h per run)
python -m salary_intel.train_trees --run A --test              # every frozen model -> results/model_comparison_A.csv
python -m salary_intel.explain                 # SHAP for LightGBM plain, Run A (~10 min; needs --test first)
python -m salary_intel.intervals --run A       # 80%/90% prediction intervals (~3 min per run; needs --test first)
python -m salary_intel.drift                   # drift analysis, all models re-tuned per year (~10 h; resumable)
python -m salary_intel.drift --phase report    # rebuild drift tables and figures from saved predictions
```

The web demo uses LightGBM plain, refit on all years with settings picked on 2026, and a 90% range
calibrated on half of 2026 (see app/README.md).

You need `combined/all_years_fixed.csv` first (see Data flow). Notebooks can be
opened from any folder: their first cell changes to the repo root.

## Known limitations

- Salaries are nominal, not adjusted for inflation.
- 2011-2014 salaries come as bands, not exact numbers.
- The survey is not a random sample of developers.
- New 2025-2026 job-type and industry answers with no older equivalent are grouped as "Other",
  which loses detail (see Data fixes). LearnCode's wording changes were left as they are.
- The OS input is dropped because 2026 didn't ask it; that costs about 0.003 RMSE in Run B.
- Trees still treat 2026 like 2024 inside the model (`survey_year`); the detrended variant's
  year line makes up for it, but overshoots on 2026 (+0.12 mean error).
- The language count overlaps the language 0/1 columns.
