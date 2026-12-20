"""Loading, cleaning and feature building. Every rule here comes from the exploration in the report."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name, parse_dates=["date"])


def daily_market(*frames: pd.DataFrame) -> pd.Series:
    """Mean market_index per date. The column is a noisy per-load reading of one daily level."""
    return pd.concat([f[["date", "market_index"]] for f in frames]).groupby("date").market_index.mean()


def corrupted_rates(train: pd.DataFrame, low: float = 0.6, high: float = 1.8) -> pd.Series:
    """Flag labels far from the typical rate per mile for their distance band and equipment."""
    rpm = train.posted_rate / train.distance
    band = pd.qcut(train.distance, 20, labels=False, duplicates="drop")
    ratio = rpm / rpm.groupby([band, train.equipment]).transform("median")
    return (ratio < low) | (ratio > high)


def time_level(date: pd.Series) -> pd.DataFrame:
    """The two calendar terms behind the price level: a steady drift and a quarter-end ramp.

    quarter_end is 0 for the first two months of a quarter and climbs to 1 over the last one.
    """
    day_of_quarter = (date - date.dt.to_period("Q").dt.start_time).dt.days
    return pd.DataFrame({"days": (date - pd.Timestamp("2025-01-01")).dt.days,
                         "quarter_end": np.clip((day_of_quarter - 60) / 30, 0, 1)}, index=date.index)


def straight_miles(f: pd.DataFrame) -> np.ndarray:
    a, b, c, d = (np.radians(f[k]) for k in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"])
    h = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(h))


def features(f: pd.DataFrame, market: pd.Series) -> pd.DataFrame:
    weight = f.weight.abs()  # negative weights are sign errors: their sizes sit in the normal range
    X = pd.DataFrame(index=f.index)
    X["distance"] = f.distance
    X["log_distance"] = np.log(f.distance)
    X["inverse_distance"] = 1.0 / f.distance
    X["road_ratio"] = f.distance / straight_miles(f)
    X["weight"] = weight.fillna(31_400)  # training median
    X["weight_missing"] = weight.isna().astype(int)
    for name in EQUIPMENT:
        X["equip_" + name.split()[0].lower()] = (f.equipment == name).astype(int)
    X["market_day"] = f.date.map(market)
    X["market_load"] = f.market_index.fillna(X["market_day"])
    X["weekday"] = f.date.dt.dayofweek
    for k in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
        X[k] = f[k]
    return X
