"""Module 1: daily crowd forecasting with a single global LightGBM model.

Features are all known in advance, so the model can forecast any future date:
calendar (holidays, long weekends, school vacations), place profile,
rainfall climatology and the place's historical week-of-year crowd profile.

Usage:
    python -m src.crowd_model train
    python -m src.crowd_model forecast coorg 2026-12-24 2026-12-31
"""
import sys

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, mean_absolute_error

from .calendar_features import build_calendar
from .config import CROWD_CSV, MODEL_PATH, PLACES_CSV, TEST_START, crowd_label

FEATURES = [
    "place_code", "region_code", "popularity", "dow", "month", "doy_sin", "doy_cos",
    "is_weekend", "is_holiday", "is_long_weekend", "is_school_vac", "rain_clim", "woy_profile",
]


def _place_table() -> pd.DataFrame:
    places = pd.read_csv(PLACES_CSV)
    places["place_code"] = places["place_id"].astype("category").cat.codes
    places["region_code"] = places["region_type"].astype("category").cat.codes
    return places


def _profiles(hist: pd.DataFrame):
    hist = hist.assign(woy=hist["date"].dt.isocalendar().week.astype(int).clip(upper=52),
                       month=hist["date"].dt.month)
    woy = hist.groupby(["place_id", "woy"])["crowd"].mean().rename("woy_profile").reset_index()
    rain = hist.groupby(["place_id", "month"])["rain_mm"].mean().rename("rain_clim").reset_index()
    return woy, rain


def make_features(place_ids, dates, woy, rain) -> pd.DataFrame:
    places = _place_table().set_index("place_id")
    cal = build_calendar(pd.DatetimeIndex(dates))
    grid = pd.MultiIndex.from_product([list(place_ids), cal["date"]], names=["place_id", "date"]).to_frame(index=False)
    df = grid.merge(cal, on="date")
    df = df.join(places[["place_code", "region_code", "popularity"]], on="place_id")
    df["woy"] = df["date"].dt.isocalendar().week.astype(int).clip(upper=52)
    df = df.merge(woy, on=["place_id", "woy"], how="left").merge(rain, on=["place_id", "month"], how="left")
    return df


def train():
    hist = pd.read_csv(CROWD_CSV, parse_dates=["date"])
    train_df, test_df = hist[hist["date"] < TEST_START], hist[hist["date"] >= TEST_START]
    woy, rain = _profiles(train_df)  # profiles from training data only (no leakage)

    def xy(part):
        feats = make_features(part["place_id"].unique(), part["date"].unique(), woy, rain)
        merged = feats.merge(part[["place_id", "date", "crowd"]], on=["place_id", "date"])
        return merged[FEATURES], merged["crowd"]

    X_tr, y_tr = xy(train_df)
    X_te, y_te = xy(test_df)

    model = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.9, verbose=-1)
    model.fit(X_tr, y_tr, categorical_feature=["place_code", "region_code"])

    pred = np.clip(model.predict(X_te), 0, 100)
    mask = y_te > 5
    mae = mean_absolute_error(y_te, pred)
    mape = np.mean(np.abs((y_te[mask] - pred[mask]) / y_te[mask])) * 100
    acc = accuracy_score([crowd_label(v) for v in y_te], [crowd_label(v) for v in pred])

    # Naive baseline: same week-of-year profile
    base = X_te["woy_profile"].values
    base_mae = mean_absolute_error(y_te, base)

    joblib.dump({"model": model, "woy": woy, "rain": rain}, MODEL_PATH)
    print(f"Test period from {TEST_START}: {len(y_te):,} place-days")
    print(f"  LightGBM  MAE {mae:.2f}  MAPE {mape:.1f}%  label accuracy {acc:.1%}")
    print(f"  Seasonal-profile baseline MAE {base_mae:.2f}")
    print(f"Saved model to {MODEL_PATH}")
    return {"mae": mae, "mape": mape, "label_acc": acc, "baseline_mae": base_mae}


class CrowdForecaster:
    def __init__(self, path=MODEL_PATH):
        bundle = joblib.load(path)
        self.model, self.woy, self.rain = bundle["model"], bundle["woy"], bundle["rain"]

    def predict(self, place_ids, start, end) -> pd.DataFrame:
        dates = pd.date_range(start, end)
        feats = make_features(place_ids, dates, self.woy, self.rain)
        feats["crowd"] = np.clip(self.model.predict(feats[FEATURES]), 0, 100).round(1)
        feats["label"] = feats["crowd"].map(crowd_label)
        return feats[["place_id", "date", "crowd", "label", "is_long_weekend", "is_holiday"]]

    def mean_crowd(self, place_ids, start, end) -> pd.Series:
        return self.predict(place_ids, start, end).groupby("place_id")["crowd"].mean()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "forecast":
        pid, s, e = sys.argv[2:5]
        print(CrowdForecaster().predict([pid], s, e).to_string(index=False))
    else:
        train()
