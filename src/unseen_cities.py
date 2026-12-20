"""Validation data has 8 cities the training data lacks. Simulate that: hide 8 cities, then score on them."""
import numpy as np
import pandas as pd

from data import corrupted_rates, daily_market, load
from models import two_stage
from validate import score

data, market = load("train_test.csv"), daily_market(load("train_test.csv"), load("validation.csv"))
train, test = data[data.date < "2025-09-01"], data[data.date >= "2025-09-01"]
train, test = train[~corrupted_rates(train)], test[~corrupted_rates(test)]
cities = sorted(set(train.pickup))
rows = []
for seed in (1, 2, 3):
    hidden = set(np.random.default_rng(seed).choice(cities, 8, replace=False))
    touches = lambda f: f.pickup.isin(hidden) | f.delivery.isin(hidden)
    seen_train, unseen_test = train[~touches(train)], test[touches(test)]
    rows.append({"seed": seed, "test rows": len(unseen_test),
                 **score(unseen_test.posted_rate, two_stage(seen_train, unseen_test, market))})
out = pd.DataFrame(rows)
out.to_csv("reports/validation_unseen_cities.csv", index=False)
print(out.round(2).to_string(index=False))
