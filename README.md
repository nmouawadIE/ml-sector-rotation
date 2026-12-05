# ML Sector Rotation: Can Gradient Boosting Beat Momentum?
AI for Finance - Final Capstone (Type A: Free Application)

Every month, choose the 3 of 10 US industries to hold. Does a gradient-boosting model, trained only on information
available at the time, earn a higher **net-of-cost Sharpe ratio** than passive investing, momentum rules and linear
models? Out-of-sample window: **January 1950 - September 2026 (921 months)**, annual walk-forward retraining.

## Run it
* **Colab:** [open the notebook in Colab](https://colab.research.google.com/github/nmouawadIE/ml-sector-rotation/blob/main/capstone_sector_rotation.ipynb), then `Runtime > Run all` (about 1.5 minutes).
  If `data/` is not next to the notebook, it fetches the same pinned snapshot from this repository; only if that fails does it download the files from the Kenneth French Data Library (a different data vintage).
  The last cell has a switch (`DOWNLOAD_OUTPUTS_ZIP`) that downloads the whole `outputs` folder from Colab as one zip file.
* **Jupyter / local:** clone the repository (or download the zip) and run the notebook from the repository folder.
* **The files in `outputs/` were produced by running this notebook in Google Colab**; the library versions of that run are in `outputs/environment.txt`.
* **Local script:** `pip install -r requirements.txt && python capstone_sector_rotation.py`
* Outputs: `outputs/tables/*.csv`, `outputs/figures/*.png`, `outputs/results.json` (every number quoted in the manuscript).
* Checks (run from this folder after the pipeline): `python tests/verify_independent.py` rebuilds two strategies from the raw data with plain loops and compares
  them to the pipeline; `python tests/test_parser.py` tests the download parser. The notebook also contains a no-look-ahead unit test and leakage assertions.

## Data
Kenneth R. French Data Library (https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), CRSP 202609 vintage:
* *10 Industry Portfolios*, value-weighted monthly returns -> `data/ind10_vw_monthly.csv`
* *Fama/French 3 Factors* (monthly) -> `data/ff3_monthly.csv` (risk-free rate, market return, factor regressions)

Values are in percent, exactly as published. The library is revised monthly, so the results use this **pinned snapshot**; the sample is capped at 2026-09.
`refresh_from_web=True` re-downloads instead (results may then differ slightly).

## Method in one paragraph
Features (8, all known at month-end *t*): 1/3/6-month and 12-1 momentum, 12-month volatility, cross-sectional momentum rank, market 12-month return and volatility.
Target: next month's return relative to the cross-sectional average. Model: `HistGradientBoostingRegressor`, re-fit each January on all data with known outcomes
(expanding window); depth and number of trees chosen by time-series cross-validation inside the training window (`early_stopping=False`, so no random validation
split). Portfolio: equal-weight the top 3 predicted industries; 10 bps one-way costs on traded value. Benchmarks: ridge and OLS on the same features,
momentum 12-1, last-month winners, equal-weight, value-weighted market. Because the target is one month ahead and the training window ends at the last
*known* outcome, no training label overlaps a test label, so purging/embargo is satisfied by construction.

## Design log (researcher degrees of freedom, in order)
**Fixed before any out-of-sample result was seen:** data, OOS start (1950), top-3, 10 bps, the 8 features, the GBM tuning grid, the benchmarks
OLS / momentum 12-1 / equal-weight / market, the crisis windows, the bootstrap design. The main strategy was never changed after seeing results.
**Added after the first run** (diagnostics or *harder* benchmarks): last-month-winners benchmark, gross-return placebo, single-signal IC table, "excluding 2020s" row,
removal of the meaningless market-on-market alpha row.
**Added after reviewing the course lectures** (all additive): ridge benchmark with CV-chosen penalty (Session 2: correlated momentum signals -> ridge),
out-of-sample R-squared and Diebold-Mariano tests against the historical-mean forecast (Sessions 3 and 5), partial-dependence curves (Sessions 3 and 5).
The extra bootstrap row for ridge shifts the random-number stream, so bootstrap intervals moved by about 0.001; no strategy return changed.
**After running in Colab:** the GBM numbers reported here are those of the Colab run, which differ from my first local run (see "Reproducibility note"). No strategy, benchmark, feature or test was changed because of this.
**Number of strategy variants evaluated** (relevant to backtest overfitting, Session 5): 1 main ML strategy; top-N (2-5) and cost (0-150 bps) sensitivities are reported in full, not selected from.

## Headline results (net of 10 bps, 1950-01 to 2026-09; Google Colab run)
| | Sharpe | CAGR | Max drawdown | One-way turnover p.a. |
|---|---|---|---|---|
| GBM (ML) | 0.648 | 14.0% | -48% | 4.3x |
| Ridge (linear) | 0.657 | 14.1% | -44% | 2.8x |
| OLS (linear) | 0.643 | 13.9% | -45% | 3.1x |
| Momentum 12-1 | 0.650 | 13.8% | -42% | 2.6x |
| Last-month winners | 0.648 | 13.4% | -52% | 7.9x |
| Equal-weight | 0.601 | 12.1% | -48% | 0.1x |
| Market | 0.552 | 11.7% | -50% | 0x |

* **The GBM does not beat simple rules.** Its net Sharpe (0.648) is level with momentum 12-1 (0.650) and below ridge (0.657). The bootstrap 95% intervals for the Sharpe
  difference (GBM minus benchmark) contain zero for every benchmark: vs momentum -0.08 to +0.08, vs ridge -0.08 to +0.06, vs OLS -0.07 to +0.08,
  vs last-month winners -0.12 to +0.12, vs equal-weight -0.05 to +0.13 and, only just, vs the market -0.005 to +0.19.
* **A small gross edge is eaten by trading.** Before costs the GBM's Sharpe is 0.700 vs 0.682 for momentum and 0.692 for ridge, but it trades 4.3x per year against 2.6x and 2.8x,
  so at 10 bps it is already behind both. The GBM and momentum Sharpe ratios cross at about 8 bps, the GBM and ridge at about 4 bps (`table7`).
* **Forecast accuracy:** out-of-sample R-squared of next-month relative returns is 0.16% for the GBM vs 0.47% for ridge and 0.44% for OLS. Only ridge beats the historical-mean
  forecast at the 5% level (Diebold-Mariano t = 2.22; OLS 1.69, GBM 0.73). Against the GBM, the linear models score t = -1.54 (ridge) and -1.16 (OLS) on the loss difference
  (negative = GBM worse; not significant). The GBM's trading result does not come from better forecasts.
* **Where the GBM does better and worse.** It beats momentum in 4 of the 8 decades (1960s, 1970s, 2000s, 2020s) and trails in the other 4. Excluding the 2020s its Sharpe is
  0.611 vs 0.649 for momentum and 0.631 for ridge. Momentum and ridge are at least as good as the GBM at every portfolio size from 2 to 5 industries
  (top-2 net Sharpe: GBM 0.6050, momentum 0.6645, ridge 0.6434; `table8`).
* **Alpha is industry momentum.** Fama-French 3-factor alphas are significant for every strategy except equal-weight: GBM 2.2% p.a. (t = 3.1), ridge 2.7% (t = 3.6),
  momentum 2.5% (t = 3.4), equal-weight 0.4% (t = 1.2). The 3-factor model has no momentum factor, so this is momentum that the simple rules capture just as well.
* **Not luck.** The GBM's net Sharpe is above all 1,000 random top-3 portfolios (random mean 0.447, 95th percentile 0.515), so the signal is real; it is the one momentum already captures.
* **What the model learned** (permutation importance and partial dependence): the 12-month momentum rank (importance 0.027) and last month's return (0.024) dominate; no other
  feature exceeds about 0.005. The forecast rises with both, in steps and not strictly monotonically (flat stretches and small dips), and is steepest for the top-ranked industry
  (about +31 bps per month at rank 1.0).

## Reproducibility note: the GBM depends on the library version
All numbers in `outputs/` and in the manuscript come from one run of the notebook in Google Colab (see `outputs/environment.txt`: scikit-learn 1.6.1, pandas 2.2.3, numpy 2.4.6).
Every strategy except the GBM reproduces to four decimals across environments. The GBM does not: the same code under scikit-learn 1.9.1 / pandas 3.0.5 / numpy 2.5 gives a
net Sharpe of 0.678 instead of 0.648 (full output in `docs/results_sklearn-1.9.1_pandas-3.0.5.json`). The number of CPU threads makes no difference (1, 2 and 4 threads gave identical results).
I did not isolate which library causes the gap; since ridge and OLS (also scikit-learn and numpy) are unchanged, the likeliest cause is a change inside scikit-learn's histogram gradient boosting between versions.
I report the Colab numbers because Colab is the environment a reviewer is most likely to use. I saw both sets before deciding; the rule I applied was "use the environment a reviewer will run",
and it happens to be the less favourable one for the ML model. The gap between the two environments (0.030 in Sharpe) is as large as the GBM's apparent edge over momentum (0.028) or ridge (0.021) in the scikit-learn 1.9.1 run,
which is itself a finding: differences of this size are within implementation noise. `requirements-reference.txt` pins the Colab versions.

## Limitations
* French industry portfolios are frictionless research returns, not tradable funds; the flat 10 bps cost is an assumption (see the cost sensitivity).
* The 3-factor regressions contain no momentum factor, so momentum-type strategies are expected to show "alpha" there.
* The 10-industry download URL could not be verified from the build environment (the pinned snapshot is the default and is unaffected).
* Tested in two environments: Google Colab (Python 3.13, scikit-learn 1.6.1, pandas 2.2.3, numpy 2.4.6, matplotlib 3.10.0; the reported results) and a local run (scikit-learn 1.9.1,
  pandas 3.0.5, numpy 2.5.3, matplotlib 3.11.2; same results except for the GBM). `requirements.txt` lists older minimum versions the code is written to support but that were **not** tested;
  `requirements-reference.txt` pins the Colab versions.
* The GBM Sharpe ratio is only reproducible to within about 0.03 across library versions (see the Reproducibility note); every other number reproduces exactly.

## Use of generative AI
The pipeline code, this README and the first analysis were produced with Claude (Anthropic) under the author's direction. Per the course policy this must be acknowledged in the
manuscript (the syllabus provides a disclosure template), and the author remains responsible for understanding and defending every component.
