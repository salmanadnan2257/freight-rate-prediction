# Freight rate prediction

Predicts the posted rate of 12,000 loads dated November and December 2025, learning from 48,000 loads dated January to October 2025.

## Result

Rolling-origin validation (train on the past, score the next two months), corrupted labels excluded from scoring:

| Test months | MAE ($) | Median error | Baseline MAE ($) |
|---|---|---|---|
| May to June | 40 | 1.34% | 149 |
| July to August | 33 | 1.18% | 82 |
| September to October | 39 | 1.43% | 77 |

The baseline is the median rate per mile by distance band and equipment. The full comparison and reasoning are in `reports/freight_rate_report.pdf`.

## Model

1. A ridge regression on log rate per mile: distance, equipment, weight, city, the day's market level, weekday, a steady drift and a quarter-end ramp.
2. LightGBM on what the ridge misses. It never sees the date, so it cannot freeze the price level at the last training day.

## Run it

The assessment data is not included. Put these files in `data/` (underscores in the names):

    train_test.csv  validation.csv  validation_predictions_template.csv  december_chart_inputs.csv

Python 3.12:

```bash
python -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements.txt
python src/predict.py          # writes validation_predictions.csv and fills the December file
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

To reproduce the validation:

```bash
python src/validate.py May-Jun,Jul-Aug,Sep-Oct
python src/unseen_cities.py
python src/figures.py
```

## Layout

| File | Purpose |
|---|---|
| `src/data.py` | loading, cleaning, features |
| `src/models.py` | baseline and candidate models |
| `src/validate.py` | rolling-origin comparison |
| `src/unseen_cities.py` | accuracy on cities absent from training |
| `src/predict.py` | final fit and both prediction files |
| `src/figures.py` | exploration figure |
| `score.py` | scorer supplied with the assessment |
