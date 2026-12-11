"""Calendar features: Indian holidays, long weekends, school vacations."""
import numpy as np
import pandas as pd
import holidays


def build_calendar(dates: pd.DatetimeIndex) -> pd.DataFrame:
    dates = pd.DatetimeIndex(dates).normalize()
    years = sorted(set(dates.year) | {dates.year.min() - 1, dates.year.max() + 1})
    india = holidays.India(years=years)
    # State holidays for every state the places cover; add the big ones if supported
    for sub in ("KA", "KL", "TN", "AP", "MH", "GA"):
        try:
            india.update(holidays.India(subdiv=sub, years=years))
        except Exception:
            pass

    # Work on a padded continuous range so long-weekend runs are correct at the edges
    full = pd.date_range(dates.min() - pd.Timedelta(days=7), dates.max() + pd.Timedelta(days=7))
    is_hol = np.array([d in india for d in full.date])
    is_wkend = full.dayofweek >= 5
    off = is_hol | is_wkend

    # A day belongs to a long weekend if it sits in a run of >= 3 consecutive off days
    run_id = np.cumsum(np.r_[1, np.diff(off.astype(int)) != 0])
    run_len = pd.Series(run_id).map(pd.Series(run_id).value_counts()).values
    long_wk = off & (run_len >= 3)

    m, d = full.month, full.day
    school_vac = (m == 4) | (m == 5) | ((m == 10) & (d <= 15)) | ((m == 12) & (d >= 22)) | ((m == 1) & (d <= 2))

    cal = pd.DataFrame({
        "date": full,
        "dow": full.dayofweek,
        "month": m,
        "doy_sin": np.sin(2 * np.pi * full.dayofyear / 365.25),
        "doy_cos": np.cos(2 * np.pi * full.dayofyear / 365.25),
        "is_weekend": is_wkend.astype(int),
        "is_holiday": is_hol.astype(int),
        "is_long_weekend": long_wk.astype(int),
        "is_school_vac": school_vac.astype(int),
    })
    return cal[cal["date"].isin(dates)].reset_index(drop=True)
