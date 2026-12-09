"""Hidden Twin: Streamlit front end.  Run: streamlit run app.py"""
import datetime as dt

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import PLACES_CSV
from src.ranker import HiddenTwin, Weights

st.set_page_config(page_title="Hidden Twin", page_icon="🧭", layout="wide")


@st.cache_resource
def load():
    return HiddenTwin()


ht = load()
places = pd.read_csv(PLACES_CSV).sort_values(["famous", "name"], ascending=[False, True])

st.title("Hidden Twin")
st.caption("Find a place that feels like the one you want, without the crowd.")

with st.sidebar:
    st.header("Your trip")
    names = dict(zip(places["name"], places["place_id"]))
    choice = st.selectbox("Where do you want to go?", list(names), index=list(names).index("Coorg (Madikeri)"))
    today = dt.date.today()
    dates = st.date_input("Travel dates", (today + dt.timedelta(days=30), today + dt.timedelta(days=33)))
    start, end = (dates if isinstance(dates, tuple) and len(dates) == 2 else (dates, dates))
    k = st.slider("How many alternatives", 1, 8, 4)
    with st.expander("Ranking weights"):
        w = Weights(st.slider("Similarity", 0.0, 1.0, 0.6), st.slider("Crowd relief", 0.0, 1.0, 0.3),
                    st.slider("Distance penalty", 0.0, 1.0, 0.1))

qid = names[choice]
res = ht.find(qid, start, end, k=k, weights=w)
q, twins = res["query"], res["twins"]

# Forecast for query + twins around the chosen window
win_s, win_e = pd.Timestamp(start) - pd.Timedelta(days=14), pd.Timestamp(end) + pd.Timedelta(days=14)
fc = ht.forecaster.predict([qid] + twins["place_id"].tolist(), win_s, win_e)

c1, c2, c3 = st.columns(3)
c1.metric(f"{q['name']} crowd index", f"{q['crowd']:.0f} / 100", q["label"], delta_color="off")
if len(twins):
    c2.metric("Best twin", twins.iloc[0]["name"], f"-{twins.iloc[0]['crowd_drop_pct']:.0f}% crowd")
    c3.metric("Distance to best twin", f"{twins.iloc[0]['distance_km']} km")

fig = go.Figure()
for pid, grp in fc.groupby("place_id", sort=False):
    nm = ht.places.loc[pid, "name"]
    fig.add_trace(go.Scatter(x=grp["date"], y=grp["crowd"], name=nm, mode="lines",
                             line=dict(width=3 if pid == qid else 1.5)))
fig.add_vrect(x0=pd.Timestamp(start), x1=pd.Timestamp(end) + pd.Timedelta(hours=23), opacity=0.12, line_width=0,
              annotation_text="your dates")
fig.add_hline(y=80, line_dash="dot", annotation_text="overloaded")
fig.update_layout(height=340, yaxis_title="Crowd index (0-100)", margin=dict(t=20, b=20), legend_orientation="h")
st.plotly_chart(fig, width="stretch")

st.subheader(f"Hidden twins for {q['name']}")
if twins.empty:
    st.info("Every similar place is also overloaded on these dates. Try shifting your dates by a week.")
for t in twins.itertuples():
    with st.container(border=True):
        a, b = st.columns([3, 1])
        a.markdown(f"**{t.name}**, {t.state}  \n{t.description}")
        a.caption("Shares: " + (", ".join(t.shared_tags) or "overall feel"))
        b.metric("Crowd", f"{t.crowd:.0f}", f"-{t.crowd_drop_pct:.0f}%", delta_color="inverse")
        b.caption(f"{t.distance_km} km away · similarity {t.similarity:.2f}")

if len(twins):
    pts = pd.concat([pd.DataFrame([{"lat": ht.places.loc[qid, "lat"], "lon": ht.places.loc[qid, "lon"], "size": 400, "color": "#d62728"}]),
                     twins.assign(size=250, color="#2ca02c")[["lat", "lon", "size", "color"]]])
    st.map(pts, latitude="lat", longitude="lon", size="size", color="color")
