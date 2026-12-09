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
    "ooty": {"kotagiri", "kodaikanal", "yercaud", "valparai", "munnar"},
    "munnar": {"vagamon", "valparai", "meghamalai", "ponmudi", "ooty"},
    "kodaikanal": {"yercaud", "kolli_hills", "yelagiri", "ooty", "meghamalai"},
    "chikmagalur": {"kemmangundi", "sakleshpur", "coorg", "kudremukh"},
    "hampi": {"badami", "belur_halebidu"},
    "gokarna": {"honnavar", "varkala", "bekal"},
    "varkala": {"gokarna", "marari", "poovar", "bekal"},
    "alleppey": {"kumarakom", "poovar", "marari"},
    "pondicherry": {"tranquebar"},
    "wayanad": {"coorg", "sakleshpur", "br_hills", "valparai"},
}


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    return (2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum())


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

    top_twin, drops = {}, []
    for q in before[before > 0].index:
        res = ht.find(q, start, end, k=1)
        if len(res["twins"]):
            top_twin[q] = res["twins"].iloc[0]
            drops.append(res["query"]["crowd"] - res["twins"].iloc[0]["crowd"])

    after = before.copy().astype(float)
    for q, n in before.items():
        if q in top_twin and n:
            moved = rng.binomial(n, accept_rate)
            after[q] -= moved
            after[top_twin[q]["place_id"]] += moved

    print(f"Average crowd-index drop, query -> top twin: {np.mean(drops):.1f} points")
    print(f"Gini of visits: before {gini(before):.3f}  after {gini(after):.3f}  (accept rate {accept_rate:.0%})")
    print(f"Busiest place share: before {before.max() / n_tourists:.1%}  after {after.max() / n_tourists:.1%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-12-24")
    ap.add_argument("--end", default="2026-12-31")
    ap.add_argument("--accept-rate", type=float, default=0.4)
    a = ap.parse_args()
    main(a.start, a.end, a.accept_rate)
