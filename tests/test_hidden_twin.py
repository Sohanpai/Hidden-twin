"""Basic checks for data integrity and ranking behaviour.  Run: python -m pytest -q

Needs the artifacts from `python run_all.py --lite` (or the full run).
"""
import pandas as pd
import pytest

from src.config import PLACES_CSV, crowd_label
from src.data_gen import SEASON
from src.ranker import HiddenTwin, Weights, haversine_km

START, END = "2026-12-24", "2026-12-31"


@pytest.fixture(scope="module")
def places():
    return pd.read_csv(PLACES_CSV)


@pytest.fixture(scope="module")
def ht():
    return HiddenTwin()


# ---------------------------------------------------------------- data
def test_place_ids_unique(places):
    assert places["place_id"].is_unique


def test_region_types_known(places):
    assert set(places["region_type"]) <= set(SEASON)


def test_coordinates_in_india(places):
    assert places["lat"].between(6, 24).all() and places["lon"].between(68, 90).all()


def test_every_place_has_tags_and_description(places):
    assert (places["tags"].str.count(r"\|") >= 3).all()
    assert places["description"].str.len().gt(30).all()


def test_popularity_matches_famous_flag(places):
    famous = places[places["famous"] == 1]["popularity"]
    hidden = places[places["famous"] == 0]["popularity"]
    assert famous.min() > hidden.median()


# ---------------------------------------------------------------- helpers
def test_haversine_known_distance():
    # Bengaluru -> Mysuru is roughly 125-130 km in a straight line
    assert 115 < haversine_km(12.97, 77.59, 12.30, 76.65) < 140


@pytest.mark.parametrize("value,label", [(10, "low"), (50, "moderate"), (70, "high"), (95, "overloaded")])
def test_crowd_labels(value, label):
    assert crowd_label(value) == label


# ---------------------------------------------------------------- ranking
def test_twins_are_never_overloaded(ht, places):
    for pid in places[places["famous"] == 1]["place_id"]:
        twins = ht.find(pid, START, END, k=5)["twins"]
        assert (twins["label"] != "overloaded").all(), pid


def test_query_not_its_own_twin(ht):
    twins = ht.find("coorg", START, END, k=8)["twins"]
    assert "coorg" not in set(twins["place_id"])


def test_twins_sorted_by_score(ht):
    twins = ht.find("ooty", START, END, k=6)["twins"]
    assert twins["score"].is_monotonic_decreasing


def test_max_km_filter(ht):
    twins = ht.find("coorg", START, END, k=8, max_km=150)["twins"]
    assert (twins["distance_km"] <= 150).all()


def test_relief_weight_lowers_crowd(ht):
    sim_only = ht.find("munnar", START, END, k=3, weights=Weights(1, 0, 0))["twins"]
    relief_only = ht.find("munnar", START, END, k=3, weights=Weights(0, 1, 0))["twins"]
    assert relief_only["crowd"].mean() <= sim_only["crowd"].mean()


def test_coorg_finds_a_coffee_country_twin(ht):
    top = ht.find("coorg", START, END, k=3)["twins"]["place_id"]
    assert {"sakleshpur", "chikmagalur", "kemmangundi"} & set(top)


def test_quieter_dates_shape(ht):
    res = ht.quieter_dates("coorg", START, END)
    if res is not None:
        assert (pd.Timestamp(res["end"]) - pd.Timestamp(res["start"])).days == 7
        assert res["crowd"] < res["current"]
