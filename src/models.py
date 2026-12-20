"""Candidate models. All of them predict log(rate per mile) and return dollars."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from data import features, time_level

LGB = dict(objective="huber", alpha=0.02, learning_rate=0.03, num_leaves=31, min_child_samples=80,
           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbosity=-1,
           seed=7, deterministic=True, force_row_wise=True, num_threads=4)
ROUNDS = 1500


def target(train):
    return np.log(train.posted_rate / train.distance)


def median_baseline(train, test, market):
    """Median rate per mile by distance band and equipment. The bar every model must clear."""
    edges = np.quantile(train.distance, np.linspace(0, 1, 21))
    band = lambda f: np.clip(np.searchsorted(edges, f.distance, side="right") - 1, 0, 19)
    rpm = train.posted_rate / train.distance
    table = rpm.groupby([band(train), train.equipment]).median()
    keys = pd.MultiIndex.from_arrays([band(test), test.equipment])
    return table.reindex(keys).fillna(rpm.median()).to_numpy() * test.distance.to_numpy()


def _design(f, market, cities, extra):
    X = features(f, market)
    added = {f"{side}={c}": (f[side] == c).astype(int) for side in ("pickup", "delivery") for c in cities}
    added.update({name: f[name] for name in extra})
    return pd.concat([X, pd.DataFrame(added, index=f.index)], axis=1)


def ridge(train, test, market, extra=(), city_dummies=True):
    cities = sorted(set(train.pickup) | set(train.delivery)) if city_dummies else []
    A, B = _design(train, market, cities, extra), _design(test, market, cities, extra)
    scaler = StandardScaler().fit(A)
    model = Ridge(alpha=10.0).fit(scaler.transform(A), target(train))
    return np.exp(model.predict(scaler.transform(B))) * test.distance.to_numpy()


def boosted(train, test, market, extra=(), city_dummies=False, month=False):
    cities = sorted(set(train.pickup) | set(train.delivery)) if city_dummies else []
    A, B = _design(train, market, cities, extra), _design(test, market, cities, extra)
    if month:
        A["day_of_year"], B["day_of_year"] = train.date.dt.dayofyear, test.date.dt.dayofyear
    model = lgb.train(LGB, lgb.Dataset(A, target(train)), ROUNDS)
    return np.exp(model.predict(B)) * test.distance.to_numpy()


def _linear(f, market, cities, time_terms):
    """Design for the linear stage: everything that has to carry forward past the training dates."""
    X = _design(f, market, cities, ()).drop(columns=["market_load", "weekday", "pickup_lat", "pickup_lon",
                                                      "delivery_lat", "delivery_lon"])
    days = pd.get_dummies(pd.Categorical(f.date.dt.dayofweek, categories=range(7)), prefix="wd", dtype=int)
    X = pd.concat([X, days.set_index(f.index), f[["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]]], axis=1)
    return pd.concat([X, time_level(f.date)[list(time_terms)]], axis=1) if time_terms else X


def two_stage(train, test, market, time_terms=("days", "quarter_end"), trees=True):
    """Linear model for level and lane, then trees on what it misses. Trees never see the date."""
    cities = sorted(set(train.pickup) | set(train.delivery))
    A, B = _linear(train, market, cities, time_terms), _linear(test, market, cities, time_terms)
    scaler = StandardScaler().fit(A)
    linear = Ridge(alpha=1.0).fit(scaler.transform(A), target(train))
    log_rate = linear.predict(scaler.transform(B))
    if trees:
        drop = ["market_day", "market_load", "weekday"]
        residual = target(train) - linear.predict(scaler.transform(A))
        stage2 = lgb.train(LGB, lgb.Dataset(features(train, market).drop(columns=drop), residual), 600)
        log_rate = log_rate + stage2.predict(features(test, market).drop(columns=drop))
    return np.exp(log_rate) * test.distance.to_numpy()


def blend(train, test, market):
    return 0.5 * boosted(train, test, market) + 0.5 * ridge(train, test, market)
