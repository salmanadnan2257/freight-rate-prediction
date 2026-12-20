"""Rolling-origin validation: always train on the past and score the following two months."""
import sys

import numpy as np
import pandas as pd

from data import corrupted_rates, daily_market, load
from models import blend, boosted, median_baseline, ridge, two_stage

FOLDS = {"May-Jun": ("2025-05-01", "2025-07-01"), "Jul-Aug": ("2025-07-01", "2025-09-01"),
         "Sep-Oct": ("2025-09-01", "2025-11-01")}
MODELS = {
    "median baseline": median_baseline,
    "ridge": ridge,
    "ridge + quote_signal": lambda a, b, m: ridge(a, b, m, extra=("quote_signal",)),
    "lightgbm": boosted,
    "lightgbm + quote_signal": lambda a, b, m: boosted(a, b, m, extra=("quote_signal",)),
    "lightgbm + city flags": lambda a, b, m: boosted(a, b, m, city_dummies=True),
    "lightgbm + day of year": lambda a, b, m: boosted(a, b, m, month=True),
    "ridge + lightgbm blend": blend,
    "linear + drift": lambda a, b, m: two_stage(a, b, m, time_terms=("days",), trees=False),
    "linear + drift + quarter end": lambda a, b, m: two_stage(a, b, m, trees=False),
    "two stage (no time terms)": lambda a, b, m: two_stage(a, b, m, time_terms=()),
    "two stage (final)": two_stage,
}


def score(actual, predicted):
    err = np.abs(predicted - actual)
    return {"MAE": err.mean(), "RMSE": np.sqrt((err ** 2).mean()),
            "MAPE%": (err / actual).mean() * 100, "MedAPE%": np.median(err / actual) * 100}


def run(names, folds):
    data, market = load("train_test.csv"), daily_market(load("train_test.csv"), load("validation.csv"))
    rows = []
    for fold in folds:
        start, end = (pd.Timestamp(x) for x in FOLDS[fold])
        train, test = data[data.date < start], data[(data.date >= start) & (data.date < end)]
        train = train[~corrupted_rates(train)]  # thresholds come from the past only
        ok = ~corrupted_rates(test)
        for name in names:
            p = MODELS[name](train, test, market)
            rows.append({"model": name, "fold": fold, "rows": "clean", **score(test.posted_rate[ok], p[ok.to_numpy()])})
            rows.append({"model": name, "fold": fold, "rows": "all", **score(test.posted_rate, p)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    names = [n for n in MODELS if n in sys.argv[2:]] or list(MODELS)
    out = run(names, sys.argv[1].split(","))
    print(out.groupby(["rows", "model", "fold"], sort=False)[["MAE", "RMSE", "MAPE%", "MedAPE%"]].mean().round(2).to_string())
    out.to_csv(f"reports/validation_{sys.argv[1].replace(',', '_')}.csv", index=False)
