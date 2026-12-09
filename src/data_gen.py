"""Generate a realistic synthetic daily crowd-index history for every place.

Real footfall data in India is mostly monthly, so this generator stands in until
real data (tourism dept. stats x Google Trends) is plugged in. Swap it out by
writing a CSV with the same columns: place_id, date, crowd.
"""
import numpy as np
import pandas as pd

from .calendar_features import build_calendar
from .config import CROWD_CSV, HISTORY_END, HISTORY_START, PLACES_CSV

# Monthly seasonality multipliers (Jan..Dec) per region type
SEASON = {
    "hill":         [0.75, 0.8, 0.9, 1.2, 1.45, 1.0, 0.6, 0.6, 0.7, 1.0, 1.1, 1.35],
    "monsoon_hill": [0.7, 0.7, 0.6, 0.6, 0.7, 1.1, 1.3, 1.3, 1.1, 0.9, 0.8, 0.9],
    "beach":        [1.3, 1.2, 1.0, 0.8, 0.7, 0.4, 0.4, 0.5, 0.6, 0.9, 1.2, 1.45],
    "heritage":     [1.3, 1.2, 1.0, 0.7, 0.6, 0.5, 0.5, 0.6, 0.8, 1.15, 1.3, 1.4],
    "backwater":    [1.3, 1.2, 1.0, 0.8, 0.7, 0.6, 0.6, 0.9, 0.9, 1.0, 1.2, 1.45],
    "wildlife":     [1.1, 1.1, 1.2, 1.2, 1.1, 0.6, 0.5, 0.5, 0.6, 1.0, 1.1, 1.2],
}
# Rough rainfall climatology (mm/day) for the South-West monsoon belt
RAIN = [1, 1, 2, 4, 6, 20, 28, 22, 12, 9, 5, 2]


def generate(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    places = pd.read_csv(PLACES_CSV)
    dates = pd.date_range(HISTORY_START, HISTORY_END)
    cal = build_calendar(dates)
    years_in = (cal["date"] - cal["date"].min()).dt.days / 365.25
    covid_dip = np.where(cal["date"] < "2021-10-01", 0.5, 1.0)

    frames = []
    for p in places.itertuples():
        season = np.array(SEASON[p.region_type])[cal["month"] - 1]
        load = (
            p.popularity
            * season
            * np.where(cal["is_weekend"] == 1, 1.35, 1.0)
            * np.where(cal["is_long_weekend"] == 1, 1.5, 1.0)
            * np.where(cal["is_holiday"] == 1, 1.15, 1.0)
            * np.where(cal["is_school_vac"] == 1, 1.15, 1.0)
            * (1 + 0.05 * years_in)                      # tourism growth
            * covid_dip
            * rng.lognormal(0, 0.12, len(cal))
        )
        crowd = 100 * (1 - np.exp(-load))                # saturates near 100
        rain = np.array(RAIN)[cal["month"] - 1] * rng.lognormal(0, 0.5, len(cal))
        frames.append(pd.DataFrame({
            "place_id": p.place_id, "date": cal["date"], "crowd": crowd.round(1), "rain_mm": rain.round(1),
        }))
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(CROWD_CSV, index=False)
    return df


if __name__ == "__main__":
    out = generate()
    print(f"Wrote {len(out):,} rows to {CROWD_CSV}")
    print(out.groupby("place_id")["crowd"].mean().sort_values(ascending=False).round(1).head(10))
