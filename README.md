# Freight Rate Prediction

Spotter Machine Learning Engineer take-home: predict `posted_rate` for truck loads.
The company's original instructions are kept unchanged in [docs/assessment_readme.md](docs/assessment_readme.md).

**Result:** gradient-boosted trees on log(rate) with 8 load features. On a time-based holdout
(train Jan-Aug 2025, test Sep-Oct 2025) the MAE is **$99.73 per load**, against $152.46 for the best
baseline. The full write-up is in [reports/freight_rate_report.docx](reports/freight_rate_report.docx).

## Setup

Tested with Python 3.12 on Windows. `requirements.txt` (the scorer's, unchanged) pins `pandas<3`,
which has no wheel for Python 3.15 yet, so use Python 3.10-3.13.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt -r src/requirements.txt
```

## One command

```bash
python src/run_pipeline.py
```

This runs every step from the raw CSVs in `data/` (about 1-2 minutes) and rewrites all outputs. The seed is fixed
(`SEED = 0` in `src/features.py`), so reruns produce the same files. Each step can also be run on its own:

| Step | Command | Writes |
|---|---|---|
| 1 | `python src/prepare_data.py` | `data/parquet/*.parquet`, `reports/io_timing.json` |
| 2 | `python src/explore.py` | `reports/eda_summary.json`, `reports/figures/eda_*.png` |
| 3 | `python src/evaluate.py` | `reports/metrics.json`, `reports/figures/holdout_*.png` |
| 4 | `python src/predict.py` | `validation_predictions.csv`, `data/december_chart_inputs.csv` (filled), `models/final_model.pkl`, `reports/predict_stats.json` |
| 5 | `python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv` | `scorer_results/candidate_december.png` |
| 6 | `python src/report.py` | `reports/freight_rate_report.docx` |

## Folder layout

```
data/                      input CSVs (train_test, validation, template, December chart rows)
data/parquet/              typed copies written by step 1 (not committed)
src/features.py            cleaning, features, model settings: shared by every step
src/prepare_data.py        CSV -> parquet
src/explore.py             data exploration facts and figures
src/evaluate.py            time-based holdout, baselines, rolling origins, ablations, seeds
src/predict.py             final fit on all labeled data, writes the submission files
src/report.py              builds the DOCX report from the JSON outputs
src/run_pipeline.py        runs all of the above plus score.py
src/utils.py               metrics and memory helper
src/requirements.txt       pipeline packages (polars, scikit-learn, python-docx)
reports/                   JSON results, figures, report
scorer_results/            chart created by score.py
score.py, requirements.txt company scorer and its dependencies (unchanged)
validation_predictions.csv the submission: load_id,predicted_rate for 12,000 loads
```

## Approach

**Split.** validation.csv covers Nov-Dec 2025, the two months after the labeled data ends. The holdout mirrors that:
train on loads before 2025-09-01, test on Sep-Oct. The same split is repeated with cut-offs of Jul 1 and Aug 1, and every
modelling choice had to win on the average of all three. On a random split, market_index and quote_signal both look
useful; on the time split, both make the model worse.

**Data-quality fixes**
- 677 labels (1.4%) are corrupted rates: x0.17-0.47 or x2.2-5.3 of the median rate per mile for the same equipment and 100-mile band,
  with an empty gap between them and all other loads. They are dropped from training only; test scores keep them.
- 292 negative weights have the same magnitudes as positive ones (sign error): absolute value. 300 missing weights stay missing (handled by the model).
- `quote_signal` is a near-copy of the label whose sign flips by month (correlation +0.996 in Jan/Feb/Mar/Jun/Sep, -0.99 in Apr/May/Jul/Oct, ~0 in Aug): excluded.
- `market_index` tracks prices within a period, but the mapping drifts (similar index, -5.3% prices in January vs +0.4% in September): excluded.

**Features** (each is known when a rate is quoted):

| Feature | Why it is available at quote time |
|---|---|
| `distance` | Trip miles are part of the load request. |
| `equipment_code` | Trailer type is specified by the shipper in the request. |
| `weight` | Declared cargo weight is part of the load request. |
| `pickup_lat`, `pickup_lon` | Fixed coordinates of the pickup city. |
| `delivery_lat`, `delivery_lon` | Fixed coordinates of the delivery city. |
| `day_of_week` | From the load date, known when quoting. |

Coordinates are used instead of city names because 8 validation cities never appear in training.

**Model.** scikit-learn `HistGradientBoostingRegressor` on log(rate), squared-error loss, learning rate 0.05,
up to 600 trees with early stopping, 31 leaves, 20 loads per leaf.

## Results

Metric: MAE in dollars (the average amount a quote is off per load). RMSE is about $630 for every model because the
1.5% corrupted labels dominate it.

| Sep-Oct 2025 holdout (9,523 loads) | MAE | MAE, normal labels | MAPE | RMSE |
|---|---|---|---|---|
| Baseline 1: lane median rate | $197.83 | $143.52 | 8.46% | $659.62 |
| Baseline 2: lane x equipment median rate/mile x distance | $152.46 | $96.76 | 6.66% | $674.22 |
| **Final model** | **$99.73** | **$43.72** | **4.43%** | $631.28 |

| Training cut-off (test = next 2 months) | Baseline 2 MAE | Model MAE |
|---|---|---|
| 2025-07-01 | $176.85 | $105.06 |
| 2025-08-01 | $158.33 | $93.86 |
| 2025-09-01 | $152.46 | $99.73 |

Five seeds: MAE $99.45-$99.86. Loads touching 8 held-out cities score about the same as loads between known cities
(three random draws). The December chart is a flat level with a weekly cycle ($811-$832): the model has no
December-specific information.

All numbers above are in `reports/metrics.json` and `reports/predict_stats.json`.
