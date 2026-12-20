"""The one exploration figure used in the report: how the price level moves, and why quote_signal is left out."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from data import corrupted_rates, daily_market, load, time_level
from models import _linear, target

data = load("train_test.csv")
market = daily_market(data, load("validation.csv"))
data = data[~corrupted_rates(data)]
cities = sorted(set(data.pickup) | set(data.delivery))

# Price level per day with lane, truck type and weight held fixed: one indicator per date.
X = _linear(data, market, cities, ()).drop(columns=["market_day"] + [f"wd_{i}" for i in range(7)])
dates = pd.get_dummies(data.date, dtype=float)
model = Ridge(alpha=0.01).fit(pd.concat([X.set_axis(X.columns, axis=1), dates.set_axis(dates.columns.astype(str), axis=1)], axis=1), target(data))
level = pd.Series(model.coef_[X.shape[1]:], index=dates.columns)
level = (np.exp(level - level.mean()) - 1) * 100
rate = data.posted_rate / data.distance
typical = rate / rate.groupby([pd.qcut(data.distance, 20, labels=False), data.equipment]).transform("median")
link = pd.Series({m: data.quote_signal[g.index].corr(g) for m, g in typical.groupby(data.date.dt.strftime("%b"), sort=False)})

fig, (top, mid, low) = plt.subplots(3, 1, figsize=(8, 7.2), dpi=170, height_ratios=[1.3, 1, 1])
top.plot(level.index, level.values, color="#064A56", linewidth=1.6)
top.set_title("Price level by day, lane and truck held fixed (% from average)", loc="left", fontsize=10)
for end in ("2025-03-31", "2025-06-30", "2025-09-30"):
    for axis in (top, mid):
        axis.axvline(pd.Timestamp(end), color="#C0504D", linewidth=0.8, linestyle="--")
daily = market[market.index < "2026-01-01"]
mid.plot(daily.index, daily.values, color="#7A9E9F", linewidth=1.2)
mid.axvspan(pd.Timestamp("2025-11-01"), pd.Timestamp("2025-12-31"), color="#064A56", alpha=0.07)
mid.set_title("Daily mean market_index (shaded: months to predict). Dashed: quarter ends", loc="left", fontsize=10)
low.bar(link.index, link.values, color=["#064A56" if v > 0 else "#C0504D" for v in link.values])
low.axhline(0, color="black", linewidth=0.8)
low.set_title("Correlation of quote_signal with rate, by month: it changes sign", loc="left", fontsize=10)
for axis in (top, mid, low):
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(labelsize=8)
fig.tight_layout()
fig.savefig("reports/exploration.png")
