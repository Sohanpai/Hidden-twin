"""Evaluation: twin retrieval quality and load-balancing effect.

Usage: python -m src.evaluate --start 2026-12-24 --end 2026-12-31
"""
import argparse

import numpy as np
import pandas as pd

from .config import PLACES_CSV
from .ranker import HiddenTwin

# Hand-labelled "feels similar" pairs (extend this with a survey of classmates)
GOLD = {
    "coorg": {"sakleshpur", "chikmagalur", "wayanad", "kemmangundi"},
    "ooty": {"kotagiri", "coonoor", "kodaikanal", "yercaud", "valparai", "munnar"},
    "munnar": {"vagamon", "valparai", "meghamalai", "ponmudi", "ooty"},
    "kodaikanal": {"yercaud", "kolli_hills", "yelagiri", "ooty", "meghamalai"},
    "chikmagalur": {"kemmangundi", "sakleshpur", "coorg", "kudremukh"},
    "hampi": {"badami", "belur_halebidu", "gandikota", "lepakshi"},
    "gokarna": {"honnavar", "varkala", "bekal"},
    "varkala": {"gokarna", "marari", "poovar", "bekal"},
    "alleppey": {"kumarakom", "poovar", "marari", "munroe_island", "kavvayi"},
    "pondicherry": {"tranquebar"},
    "wayanad": {"coorg", "sakleshpur", "br_hills", "valparai"},
    # Added with the expanded place list (Dec 2026)
    "mahabaleshwar": {"panchgani", "matheran", "amboli", "bhandardara"},
    "lonavala": {"matheran", "bhandardara", "amboli", "panchgani"},
    "goa_north": {"agonda", "tarkarli", "ganpatipule", "gokarna"},
    "kovalam": {"poovar", "varkala", "marari", "agonda"},
    "thekkady": {"gavi", "parambikulam", "valparai", "kabini"},
    "bandipur": {"kabini", "br_hills", "parambikulam"},
    "nandi_hills": {"skandagiri", "makalidurga", "horsley_hills"},
    "madurai": {"chettinad", "thanjavur", "gangaikonda_cholapuram"},
    "thanjavur": {"gangaikonda_cholapuram", "chettinad"},
    "jog_falls": {"shivanasamudra", "athirapally", "amboli", "agumbe"},
    "athirapally": {"shivanasamudra", "jog_falls", "valparai"},
    "kanyakumari": {"manapad", "dhanushkodi"},
    "rameswaram": {"dhanushkodi", "manapad"},
    "malpe": {"kapu", "murudeshwar", "honnavar"},
}


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    return (2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum())


def route(before, options, accept_rate, rng, spread):
    """Move accept_rate of each place's tourists to its twins.

    spread=False: everyone goes to the single top twin.
    spread=True : split across the top twins in proportion to their spare capacity (100 - crowd),
                  so one small twin is not turned into the next hotspot.
    """
    after = before.copy().astype(float)
    for q, n in before.items():
        if q not in options or not n:
            continue
        moved = rng.binomial(n, accept_rate)
        twins = options[q] if spread else options[q].head(1)
        share = (100 - twins["crowd"]).clip(lower=1)
        share = share / share.sum()
        after[q] -= moved
        for pid, frac in zip(twins["place_id"], share):
            after[pid] += moved * frac
    return after


def main(start, end, accept_rate=0.4, n_tourists=5000, seed=0):
    ht = HiddenTwin()
    places = pd.read_csv(PLACES_CSV)

    # 1. Retrieval: precision@3 against gold twins (similarity only, before crowd re-ranking)
    p_at_3 = []
    for q, gold in GOLD.items():
        top = [pid for pid, _ in ht.index.search(q, 3)]
        p_at_3.append(len(set(top) & gold) / 3)
    print(f"Retrieval precision@3 ({ht.index.backend}): {np.mean(p_at_3):.2f}")

    # 2. Load balancing: simulate tourists choosing destinations by popularity
    rng = np.random.default_rng(seed)
    pop = places.set_index("place_id")["popularity"]
    probs = pop ** 3 / (pop ** 3).sum()                     # demand is heavily skewed to famous places
    picks = rng.choice(pop.index, size=n_tourists, p=probs)
    before = pd.Series(picks).value_counts().reindex(pop.index, fill_value=0)

    options, drops = {}, []
    for q in before[before > 0].index:
        res = ht.find(q, start, end, k=3)
        if len(res["twins"]):
            options[q] = res["twins"]
            drops.append(res["query"]["crowd"] - res["twins"].iloc[0]["crowd"])

    after = route(before, options, accept_rate, np.random.default_rng(seed + 1), spread=False)
    after_spread = route(before, options, accept_rate, np.random.default_rng(seed + 1), spread=True)
    hidden = places.set_index("place_id")["famous"] == 0
    twin_peak = lambda a: (a - before)[hidden].max()

    print(f"Average crowd-index drop, query -> top twin: {np.mean(drops):.1f} points")
    print(f"Gini of visits: before {gini(before):.3f}  top-twin {gini(after):.3f}  "
          f"spread {gini(after_spread):.3f}  (accept rate {accept_rate:.0%})")
    print(f"Busiest place share: before {before.max() / n_tourists:.1%}  top-twin {after.max() / n_tourists:.1%}  "
          f"spread {after_spread.max() / n_tourists:.1%}")
    print(f"Most extra tourists sent to one hidden place: top-twin {twin_peak(after):.0f}  "
          f"spread {twin_peak(after_spread):.0f}")
    return {"p_at_3": float(np.mean(p_at_3)), "drop": float(np.mean(drops)), "gini_before": gini(before),
            "gini_after": gini(after), "gini_spread": gini(after_spread)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-12-24")
    ap.add_argument("--end", default="2026-12-31")
    ap.add_argument("--accept-rate", type=float, default=0.4)
    a = ap.parse_args()
    main(a.start, a.end, a.accept_rate)
