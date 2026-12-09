"""Module 3 + 4: load-aware re-ranking and explanations.

score(q, c) = w_s * sim(q, c) + w_r * (C_q - C_c) / 100 - w_d * d(q, c) / d_max
Candidates that are themselves 'overloaded' on the chosen dates are dropped.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import CANDIDATES, MAX_DIST_KM, PLACES_CSV, W_DIST, W_RELIEF, W_SIM, crowd_label
from .crowd_model import CrowdForecaster
from .index import PlaceIndex

ROAD_FACTOR = 1.3  # straight-line km -> rough road km
MIN_REL_SIM = 0.4  # drop candidates less than 40% as similar as the best match


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dlmb = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


@dataclass
class Weights:
    sim: float = W_SIM
    relief: float = W_RELIEF
    dist: float = W_DIST


class HiddenTwin:
    def __init__(self):
        self.places = pd.read_csv(PLACES_CSV).set_index("place_id")
        self.index = PlaceIndex()
        self.forecaster = CrowdForecaster()

    def find(self, query_id: str, start, end, k: int = 5, weights: Weights = Weights()) -> dict:
        q = self.places.loc[query_id]
        cands = self.index.search(query_id, CANDIDATES)
        ids = [query_id] + [c for c, _ in cands]
        crowd = self.forecaster.mean_crowd(ids, start, end)
        cq = crowd[query_id]
        q_tags = set(q.tags.split("|"))

        best_sim = max(s for _, s in cands)
        rows = []
        for cid, sim in cands:
            if sim < MIN_REL_SIM * best_sim:
                continue
            c = self.places.loc[cid]
            cc = crowd[cid]
            if crowd_label(cc) == "overloaded":
                continue
            dist = haversine_km(q.lat, q.lon, c.lat, c.lon) * ROAD_FACTOR
            score = weights.sim * sim + weights.relief * (cq - cc) / 100 - weights.dist * min(dist, MAX_DIST_KM) / MAX_DIST_KM
            rows.append({
                "place_id": cid, "name": c["name"], "state": c.state, "score": round(score, 3),
                "similarity": round(sim, 3), "crowd": round(cc, 1), "label": crowd_label(cc),
                "crowd_drop_pct": round(100 * (cq - cc) / max(cq, 1), 1), "distance_km": round(dist),
                "shared_tags": sorted(q_tags & set(c.tags.split("|"))), "lat": c.lat, "lon": c.lon,
                "description": c.description,
            })
        twins = pd.DataFrame(rows).sort_values("score", ascending=False).head(k).reset_index(drop=True)
        return {"query": {"place_id": query_id, "name": q["name"], "crowd": round(cq, 1), "label": crowd_label(cq)},
                "twins": twins}


if __name__ == "__main__":
    import sys
    pid, s, e = (sys.argv[1:4] + ["coorg", "2026-12-24", "2026-12-31"][len(sys.argv[1:4]):])
    res = HiddenTwin().find(pid, s, e)
    print(f"{res['query']['name']}: crowd {res['query']['crowd']} ({res['query']['label']})")
    print(res["twins"][["name", "score", "similarity", "crowd", "crowd_drop_pct", "distance_km", "shared_tags"]].to_string())
