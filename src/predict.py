"""Fit on all clean January to October loads, then write both required prediction files."""
import pandas as pd

from data import DATA, corrupted_rates, daily_market, load
from models import two_stage

train, valid = load("train_test.csv"), load("validation.csv")
market = daily_market(train, valid)
clean = train[~corrupted_rates(train)]
print(f"training on {len(clean):,} of {len(train):,} rows")

template = pd.read_csv(DATA / "validation_predictions_template.csv")
rates = pd.Series(two_stage(clean, valid, market), index=valid.load_id)
template["predicted_rate"] = template.load_id.map(rates).round(2)
template.to_csv("validation_predictions.csv", index=False)

# The December file has no coordinates or market reading: take coordinates from the city names and
# the market level from that day's loads in validation.csv.
coords = pd.concat([f[[side, f"{side}_lat", f"{side}_lon"]].set_axis(["city", "lat", "lon"], axis=1)
                    for f in (train, valid) for side in ("pickup", "delivery")]).drop_duplicates("city").set_index("city")
december = load("december_chart_inputs.csv")
full = december.drop(columns="predicted_rate").assign(market_index=float("nan"))
for side in ("pickup", "delivery"):
    full[f"{side}_lat"] = full[side].map(coords.lat)
    full[f"{side}_lon"] = full[side].map(coords.lon)
missing = set(full.date) - set(market.index)
assert not missing, f"no market reading for {missing}"
raw = pd.read_csv(DATA / "december_chart_inputs.csv")
raw["predicted_rate"] = two_stage(clean, full, market).round(2)
raw.to_csv(DATA / "december_chart_inputs.csv", index=False)
print(raw[["date", "predicted_rate"]].to_string(index=False))
