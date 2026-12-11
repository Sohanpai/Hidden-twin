"""Hidden Twin: Streamlit front end.  Run: streamlit run app.py"""
import base64
import datetime as dt
import html

import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

from src.config import IMAGE_DIR, PLACES_CSV
from src.ranker import HiddenTwin, Weights

st.set_page_config(page_title="Hidden Twin", page_icon="🧭", layout="wide")

# ---------------------------------------------------------------- palette
WINE = "#7B1E2B"        # burgundy, the brand colour
WINE_DEEP = "#3E0D16"
BLACK = "#111111"
GOLD = "#C9A96E"        # champagne accent
INK = "#1A1416"
IVORY = "#FAF7F4"
LINE = "#ECE3E0"
MUTED = "#6F6567"
LABEL_COLORS = {"low": "#5E8C6A", "moderate": "#C9A96E", "high": "#C2703D", "overloaded": "#9E1B32"}
TWIN_COLORS = ["#C9A96E", "#5E8C6A", "#4C6A92", "#8C6A9E", "#B5835A", "#3F8A8C", "#A0526B", "#6B7B3A"]
REGION_GRADIENTS = {
    "hill": ("#22080D", "#8A2E3B"), "monsoon_hill": ("#121212", "#6E2A35"), "beach": ("#1A1A1A", "#A0525E"),
    "heritage": ("#2E140B", "#B08A57"), "backwater": ("#141414", "#5C3A44"), "wildlife": ("#1B1710", "#7A6A45"),
}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Inter:wght@400;500;600&display=swap');
:root {{ --ease: cubic-bezier(.22,.8,.24,1); }}
html, body, [class*="css"], .stMarkdown, .stText, label, input, button {{ font-family: 'Inter', sans-serif; }}
.stApp {{ background: {IVORY}; }}
.block-container {{ padding-top: 3.2rem; max-width: 1250px; }}
#MainMenu, footer, [data-testid="stToolbar"] {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent; }}

/* ---------- motion ---------- */
@keyframes rise   {{ from {{ opacity: 0; transform: translateY(14px); }} to {{ opacity: 1; transform: none; }} }}
@keyframes fade   {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}
@keyframes grow   {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}
@keyframes drift  {{ 0% {{ background-position: 0% 50%; }} 50% {{ background-position: 100% 50%; }} 100% {{ background-position: 0% 50%; }} }}
@keyframes float  {{ 0%,100% {{ transform: translate(0,0); }} 50% {{ transform: translate(-18px,14px); }} }}
@keyframes ring   {{ 0% {{ box-shadow: 0 0 0 0 rgba(158,27,50,.45); }} 70% {{ box-shadow: 0 0 0 7px rgba(158,27,50,0); }}
                     100% {{ box-shadow: 0 0 0 0 rgba(158,27,50,0); }} }}
@keyframes sheen  {{ from {{ transform: translateX(-120%) skewX(-18deg); }} to {{ transform: translateX(260%) skewX(-18deg); }} }}
.rise {{ opacity: 0; animation: rise .7s var(--ease) forwards; }}
@media (prefers-reduced-motion: reduce) {{ *, *:before, *:after {{ animation: none !important; transition: none !important;
  opacity: 1 !important; }} }}

[data-testid="stPlotlyChart"], [data-testid="stDeckGlJsonChart"] {{ background: white; border: 1px solid {LINE};
  border-radius: 18px; padding: 6px; overflow: hidden; animation: fade .9s ease both; }}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {{ background: {BLACK}; border-right: 1px solid #2A1A1D; }}
section[data-testid="stSidebar"] * {{ color: #EFE7E4 !important; }}
section[data-testid="stSidebar"] [data-baseweb="select"] > div,
section[data-testid="stSidebar"] [data-baseweb="input"],
section[data-testid="stSidebar"] [data-baseweb="input"] > div,
section[data-testid="stSidebar"] input {{ background: rgba(255,255,255,.06) !important;
  border-color: rgba(201,169,110,.35) !important; -webkit-text-fill-color: #FFFFFF !important; }}
section[data-testid="stSidebar"] [data-baseweb="select"] > div *,
section[data-testid="stSidebar"] [data-baseweb="input"] > div * {{ background-color: transparent !important; }}
section[data-testid="stSidebar"] [data-testid="stDateInput"] > div > div,
section[data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div {{ background: rgba(255,255,255,.06) !important;
  border-radius: 10px; transition: border-color .25s ease; }}
section[data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div:hover,
section[data-testid="stSidebar"] [data-testid="stDateInput"] > div > div:hover {{ border-color: {GOLD} !important; }}
section[data-testid="stSidebar"] svg {{ fill: #EFE7E4 !important; }}
section[data-testid="stSidebar"] h2 {{ font-family: 'Playfair Display', serif; font-weight: 600; color: {GOLD} !important; }}

/* ---------- hero ---------- */
.hero {{ background: linear-gradient(120deg, {BLACK} 0%, {WINE_DEEP} 45%, {WINE} 100%); background-size: 220% 220%;
         animation: drift 16s ease infinite, rise .8s var(--ease) both; border-radius: 22px;
         padding: 32px 38px; color: white; margin-bottom: 22px; position: relative; overflow: hidden; }}
.hero:before {{ content: ""; position: absolute; right: -40px; top: -70px; width: 280px; height: 280px; border-radius: 50%;
                background: radial-gradient(circle, rgba(201,169,110,.28), rgba(201,169,110,0) 70%);
                animation: float 9s ease-in-out infinite; }}
.hero h1 {{ font-family: 'Playfair Display', serif; font-size: 2.8rem; margin: 0; color: white; letter-spacing: -.3px; }}
.hero .rule {{ width: 72px; height: 2px; background: {GOLD}; margin: 12px 0 10px; transform-origin: left;
               animation: grow .9s .25s var(--ease) both; }}
.hero p {{ margin: 0; font-size: 1.05rem; opacity: .88; animation: fade 1s .35s ease both; }}
.pill {{ display: inline-block; border: 1px solid rgba(201,169,110,.45); color: #F3E6CF; border-radius: 999px;
         padding: 4px 12px; font-size: .78rem; margin-top: 16px; margin-right: 6px; animation: fade .8s ease both; }}

/* ---------- cards ---------- */
.stat {{ background: white; border: 1px solid {LINE}; border-radius: 18px; padding: 18px 20px; min-height: 142px;
         transition: transform .35s var(--ease), box-shadow .35s var(--ease), border-color .35s; }}
.stat:hover {{ transform: translateY(-3px); box-shadow: 0 14px 30px rgba(62,13,22,.08); border-color: #DCC9C4; }}
.stat .k {{ color: {MUTED}; font-size: .76rem; text-transform: uppercase; letter-spacing: .1em; }}
.stat .v {{ font-family: 'Playfair Display', serif; font-size: 2.15rem; color: {INK}; line-height: 1.15; margin-top: 4px; }}
.stat .s {{ color: {MUTED}; font-size: .9rem; margin-top: 2px; }}
.badge {{ display: inline-block; border-radius: 999px; padding: 2px 10px; font-size: .72rem; font-weight: 600;
          color: white; vertical-align: middle; letter-spacing: .02em; }}
.badge.overloaded {{ animation: ring 2.2s ease-out infinite; }}
.bar {{ height: 6px; border-radius: 99px; background: #F1EAE8; overflow: hidden; margin-top: 12px; }}
.bar > div {{ height: 100%; border-radius: 99px; transform-origin: left; animation: grow 1.1s .2s var(--ease) both; }}

.section {{ font-family: 'Playfair Display', serif; font-size: 1.5rem; color: {INK}; margin: 30px 0 12px; }}
.section:after {{ content: ""; display: block; width: 36px; height: 2px; background: {WINE}; margin-top: 8px;
                  transform-origin: left; animation: grow .8s .15s var(--ease) both; }}

.twin {{ background: white; border: 1px solid {LINE}; border-radius: 18px; overflow: hidden; margin-bottom: 18px;
         transition: transform .4s var(--ease), box-shadow .4s var(--ease); }}
.twin:hover {{ transform: translateY(-4px); box-shadow: 0 18px 38px rgba(62,13,22,.12); }}
.twin .img {{ height: 150px; position: relative; overflow: hidden; }}
.twin .ph {{ position: absolute; inset: 0; background-size: cover; background-position: center;
             transition: transform 1.2s var(--ease); }}
.twin:hover .ph {{ transform: scale(1.06); }}
.twin .img:after {{ content: ""; position: absolute; top: 0; left: 0; width: 40%; height: 100%;
                    background: linear-gradient(90deg, rgba(255,255,255,0), rgba(255,255,255,.14), rgba(255,255,255,0));
                    transform: translateX(-120%) skewX(-18deg); }}
.twin:hover .img:after {{ animation: sheen 1.1s var(--ease); }}
.twin .rank {{ position: absolute; left: 14px; top: 14px; background: rgba(17,17,17,.55); color: {GOLD};
               border: 1px solid rgba(201,169,110,.6); border-radius: 999px; padding: 3px 11px; font-weight: 600;
               font-size: .78rem; backdrop-filter: blur(4px); }}
.twin .drop {{ position: absolute; right: 14px; top: 14px; background: white; color: {WINE};
               border-radius: 999px; padding: 3px 11px; font-weight: 600; font-size: .78rem; }}
.twin .region {{ position: absolute; left: 14px; bottom: 12px; color: #F3E6CF; font-size: .74rem;
                 text-transform: uppercase; letter-spacing: .14em; }}
.twin .body {{ padding: 16px 18px 18px; }}
.twin h3 {{ font-family: 'Playfair Display', serif; font-size: 1.35rem; margin: 0; color: {INK}; }}
.twin .state {{ color: {MUTED}; font-size: .85rem; margin-bottom: 8px; }}
.twin .desc {{ color: #3A3133; font-size: .92rem; line-height: 1.5; }}
.chip {{ display: inline-block; background: #F6EEEC; color: {WINE}; border-radius: 999px; padding: 3px 10px;
         font-size: .75rem; margin: 8px 6px 0 0; transition: background .25s ease, color .25s ease; }}
.chip:hover {{ background: {WINE}; color: white; }}
.cmp {{ display: grid; grid-template-columns: 96px 1fr 34px; gap: 6px 10px; align-items: center;
        font-size: .8rem; color: {MUTED}; margin-top: 14px; }}
.cmp .bar {{ margin-top: 0; }}
.meta {{ display: flex; gap: 18px; margin-top: 14px; padding-top: 12px; border-top: 1px solid {LINE};
         font-size: .82rem; color: {MUTED}; }}
.meta b {{ color: {INK}; font-weight: 600; }}
.empty {{ background: #FBF1EF; border: 1px solid #EBCFCB; border-radius: 16px; padding: 18px 20px; color: {WINE_DEEP}; }}
.tip {{ background: {BLACK}; border-radius: 16px; padding: 14px 20px; margin-top: 16px; color: #EFE7E4; font-size: .95rem; }}
.tip b {{ color: white; }}
.tip .tipk {{ font-weight: 600; color: {GOLD}; margin-right: 6px; }}
.foot {{ color: {MUTED}; font-size: .8rem; text-align: center; margin: 30px 0 10px; letter-spacing: .02em; }}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load():
    return HiddenTwin()


@st.cache_data
def photo(place_id: str):
    """First local photo as a data URI, if fetch_images has been run."""
    files = sorted((IMAGE_DIR / place_id).glob("*.jpg")) if (IMAGE_DIR / place_id).exists() else []
    if not files:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(files[0].read_bytes()).decode()


def bar(value, color):
    return f'<div class="bar"><div style="width:{max(2, min(value, 100)):.0f}%;background:{color}"></div></div>'


def badge(label):
    return f'<span class="badge {label}" style="background:{LABEL_COLORS[label]}">{label}</span>'


def q_needs_help(query):
    return query["label"] in ("high", "overloaded")


ht = load()
places =pd.read_csv(PLACES_CSV).sort_values(["famous", "name"], ascending=[False, True])

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## Plan your trip")
    names = dict(zip(places["name"], places["place_id"]))
    choice = st.selectbox("Where do you want to go?", list(names), index=list(names).index("Coorg (Madikeri)"))
    today = dt.date.today()
    dates = st.date_input("Travel dates", (today + dt.timedelta(days=30), today + dt.timedelta(days=33)))
    start, end = (dates if isinstance(dates, tuple) and len(dates) == 2 else (dates, dates))
    k = st.slider("How many alternatives", 1, 8, 4)
    max_km = st.slider("Max travel from there (km by road)", 50, 600, 600, step=25,
                       help="Only suggest twins within this distance of your original choice.")
    with st.expander("Ranking weights"):
        w = Weights(st.slider("Similarity", 0.0, 1.0, 0.6), st.slider("Crowd relief", 0.0, 1.0, 0.3),
                    st.slider("Distance penalty", 0.0, 1.0, 0.1))
    st.caption("Crowd index is a 0–100 forecast. 80+ counts as overloaded.")

qid = names[choice]
res = ht.find(qid, start, end, k=k, weights=w, max_km=None if max_km >= 600 else max_km)
quieter = ht.quieter_dates(qid, start, end) if q_needs_help(res["query"]) else None
q, twins = res["query"], res["twins"]
qrow = ht.places.loc[qid]

# ---------------------------------------------------------------- hero
n_famous = int(places["famous"].sum())
st.markdown(f"""
<div class="hero">
  <h1>Hidden Twin</h1>
  <div class="rule"></div>
  <p>Find a place that feels like the one you want, without the crowd.</p>
  <span class="pill">{len(places)} destinations in {places['state'].nunique()} states</span>
  <span class="pill">{len(places) - n_famous} hidden gems</span>
  <span class="pill">{pd.Timestamp(start):%d %b} – {pd.Timestamp(end):%d %b %Y}</span>
</div>""", unsafe_allow_html=True)

# ---------------------------------------------------------------- stat cards
c1, c2, c3 = st.columns(3, gap="medium")
qc = LABEL_COLORS[q["label"]]
c1.markdown(f"""<div class="stat rise" style="animation-delay:.10s"><div class="k">{html.escape(q['name'])} on your dates</div>
  <div class="v">{q['crowd']:.0f}<span style="font-size:1rem;color:{MUTED}"> / 100</span> {badge(q['label'])}</div>
  {bar(q['crowd'], qc)}</div>""", unsafe_allow_html=True)
if len(twins):
    best = twins.iloc[0]
    c2.markdown(f"""<div class="stat rise" style="animation-delay:.18s"><div class="k">Best twin</div>
      <div class="v">{html.escape(best['name'])}</div>
      <div class="s">{html.escape(best['state'])} · {best['distance_km']} km away</div></div>""", unsafe_allow_html=True)
    c3.markdown(f"""<div class="stat rise" style="animation-delay:.26s"><div class="k">Crowd you avoid</div>
      <div class="v" style="color:{LABEL_COLORS['low']}">−{best['crowd_drop_pct']:.0f}%</div>
      <div class="s">{q['crowd']:.0f} → {best['crowd']:.0f} crowd index</div>
      {bar(best['crowd'], LABEL_COLORS[best['label']])}</div>""", unsafe_allow_html=True)

if quieter:
    st.markdown(f"""<div class="tip rise" style="animation-delay:.34s"><span class="tipk">Set on {html.escape(q['name'])}?</span>
      Go <b>{quieter['start']:%d %b} – {quieter['end']:%d %b}</b> instead: forecast crowd
      <b>{quieter['crowd']:.0f}</b> {badge(quieter['label'])} instead of {quieter['current']:.0f}.</div>""",
                unsafe_allow_html=True)

# ---------------------------------------------------------------- forecast chart
st.markdown('<div class="section">Crowd forecast around your trip</div>', unsafe_allow_html=True)
win_s, win_e = pd.Timestamp(start) - pd.Timedelta(days=14), pd.Timestamp(end) + pd.Timedelta(days=14)
fc = ht.forecaster.predict([qid] + twins["place_id"].tolist(), win_s, win_e)
colors = {qid: LABEL_COLORS["overloaded"]}
colors.update({pid: TWIN_COLORS[i % len(TWIN_COLORS)] for i, pid in enumerate(twins["place_id"])})

fig = go.Figure()
fig.add_hrect(y0=80, y1=100, fillcolor=LABEL_COLORS["overloaded"], opacity=0.06, line_width=0)
fig.add_vrect(x0=pd.Timestamp(start), x1=pd.Timestamp(end) + pd.Timedelta(hours=23), fillcolor=WINE,
              opacity=0.09, line_width=0, annotation_text="your dates", annotation_position="top left",
              annotation_font=dict(color=WINE, size=12))
for pid, grp in fc.groupby("place_id", sort=False):
    is_q = pid == qid
    fig.add_trace(go.Scatter(
        x=grp["date"], y=grp["crowd"], name=ht.places.loc[pid, "name"], mode="lines",
        line=dict(width=3.5 if is_q else 2, color=colors[pid], shape="spline", smoothing=0.6),
        hovertemplate="%{x|%a %d %b}: <b>%{y:.0f}</b><extra>%{fullData.name}</extra>"))
fig.add_annotation(x=win_e, y=82, text="overloaded", showarrow=False, xanchor="right", yanchor="bottom",
                   font=dict(color=LABEL_COLORS["overloaded"], size=11))
fig.update_layout(
    height=360, margin=dict(t=30, b=10, l=10, r=10), paper_bgcolor="white", plot_bgcolor="white",
    font=dict(family="Inter, sans-serif", color=INK), hovermode="x unified",
    legend=dict(orientation="h", y=-0.15, x=0, font=dict(size=12)),
    yaxis=dict(range=[0, 100], title="Crowd index", gridcolor="#F2ECEA", zeroline=False),
    xaxis=dict(showgrid=False, tickformat="%d %b"))
st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

# ---------------------------------------------------------------- twin cards
st.markdown(f'<div class="section">Hidden twins for {html.escape(q["name"])}</div>', unsafe_allow_html=True)
if twins.empty:
    st.markdown('<div class="empty"><b>Every similar place is busy on these dates.</b> '
                'Try shifting your trip by a week, or raise the distance you are willing to travel.</div>',
                unsafe_allow_html=True)

cols = st.columns(2, gap="medium")
for i, t in enumerate(twins.itertuples()):
    region = ht.places.loc[t.place_id, "region_type"]
    img = photo(t.place_id)
    g1, g2 = REGION_GRADIENTS.get(region, (BLACK, WINE))
    bg = (f"background-image:linear-gradient(to top, rgba(17,17,17,.55), rgba(17,17,17,0) 60%), url('{img}')" if img
          else f"background-image:linear-gradient(135deg,{g1},{g2})")
    tags = "".join(f'<span class="chip">{html.escape(tag)}</span>' for tag in (t.shared_tags or ["overall feel"]))
    card = f"""
<div class="twin rise" style="animation-delay:{0.08 * i + 0.1:.2f}s">
  <div class="img"><div class="ph" style="{bg}"></div>
    <span class="rank">#{i + 1}</span><span class="drop">−{t.crowd_drop_pct:.0f}% crowd</span>
    <span class="region">{html.escape(str(region).replace("_", " "))}</span>
  </div>
  <div class="body">
    <h3>{html.escape(t.name)}</h3>
    <div class="state">{html.escape(t.state)}</div>
    <div class="desc">{html.escape(t.description)}</div>
    <div>{tags}</div>
    <div class="cmp">
      <span>{html.escape(qrow['name'].split(' (')[0])}</span>{bar(q['crowd'], qc)}<b style="color:{INK}">{q['crowd']:.0f}</b>
      <span>{html.escape(t.name.split(' (')[0])}</span>{bar(t.crowd, LABEL_COLORS[t.label])}<b style="color:{INK}">{t.crowd:.0f}</b>
    </div>
    <div class="meta"><span><b>{t.distance_km}</b> km away</span><span>similarity <b>{t.similarity:.2f}</b></span>
      <span>{badge(t.label)}</span></div>
  </div>
</div>"""
    cols[i % 2].markdown(card, unsafe_allow_html=True)

# ---------------------------------------------------------------- map
if len(twins):
    st.markdown('<div class="section">Where they are</div>', unsafe_allow_html=True)

    def rgb(hexcol, a=230):
        h = hexcol.lstrip("#")
        return [int(h[j:j + 2], 16) for j in (0, 2, 4)] + [a]

    pts = pd.concat([
        pd.DataFrame([{"name": q["name"], "lat": qrow.lat, "lon": qrow.lon, "color": rgb(LABEL_COLORS["overloaded"]),
                       "r": 9000, "info": f"crowd {q['crowd']:.0f}"}]),
        twins.assign(color=[rgb(colors[p]) for p in twins["place_id"]], r=7000,
                     info=[f"crowd {c:.0f} · {d} km" for c, d in zip(twins["crowd"], twins["distance_km"])])
        [["name", "lat", "lon", "color", "r", "info"]]])
    arcs = twins.assign(slat=qrow.lat, slon=qrow.lon, color=[rgb(colors[p], 180) for p in twins["place_id"]])
    deck = pdk.Deck(
        layers=[
            pdk.Layer("ArcLayer", arcs, get_source_position=["slon", "slat"], get_target_position=["lon", "lat"],
                      get_source_color=rgb(LABEL_COLORS["overloaded"], 180), get_target_color="color",
                      get_width=3, great_circle=False),
            pdk.Layer("ScatterplotLayer", pts, get_position=["lon", "lat"], get_fill_color="color",
                      get_radius="r", radius_min_pixels=7, stroked=True, get_line_color=[255, 255, 255],
                      line_width_min_pixels=2, pickable=True),
            pdk.Layer("TextLayer", pts, get_position=["lon", "lat"], get_text="name", get_size=13,
                      get_color=[239, 231, 228], get_pixel_offset=[0, -18], font_family="Inter"),
        ],
        initial_view_state=pdk.ViewState(latitude=pts["lat"].mean(), longitude=pts["lon"].mean(), zoom=6, pitch=30),
        tooltip={"text": "{name}\n{info}"},
        map_style="dark",
    )
    st.pydeck_chart(deck, height=420)

st.markdown('<div class="foot">Hidden Twin · BMS Institute of Technology and Management · '
            'Crowd forecasts are model estimates, not headcounts.</div>', unsafe_allow_html=True)
