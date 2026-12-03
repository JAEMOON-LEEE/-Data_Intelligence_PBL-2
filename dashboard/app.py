"""병원 리뷰 감성 지도 대시보드 (성형외과·피부과, 리뷰드). 실행: streamlit run dashboard/app.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
SOUT = ROOT / "sentiment" / "out"
sys.path.insert(0, str(ROOT / "sentiment"))
from procedures import PROCEDURES  # noqa: E402

st.set_page_config(page_title="병원 리뷰 감성 지도", layout="wide", initial_sidebar_state="collapsed")

INK, INK2, GRID = "#e8f3ff", "#8fb3d9", "rgba(120,170,230,.18)"
CYAN, ORANGE, AQUA, TRACK = "#3fc8ff", "#f5a03a", "#2ee6b0", "#12305a"
SEQ = [[0, "#0d2547"], [0.4, "#1b4f8f"], [0.75, "#2f8fe0"], [1, "#7fdcff"]]
DIV = [[0, "#7fdcff"], [0.25, "#2f8fe0"], [0.5, "#1a3560"], [0.75, "#d9822b"], [1, "#ffc27a"]]
DEPT_COLOR = {"성형외과": CYAN, "피부과": ORANGE}
EVENT_COLOR = {"할인": CYAN, "프로모션": ORANGE, "기타": AQUA}
WEST = {"인천", "서울", "경기", "충남", "세종", "대전", "전북", "광주", "전남", "제주"}
PIN_POS = {"인천": "middle left", "서울": "top left", "충남": "middle left", "대전": "bottom center", "충북": "top right",
           "부산": "middle right", "울산": "middle right", "경남": "bottom center", "광주": "middle left", "전남": "bottom center"}
SHORT = {"서울특별시": "서울", "부산광역시": "부산", "대구광역시": "대구", "인천광역시": "인천", "광주광역시": "광주",
         "대전광역시": "대전", "울산광역시": "울산", "세종특별자치시": "세종", "경기도": "경기", "강원도": "강원",
         "충청북도": "충북", "충청남도": "충남", "전라북도": "전북", "전라남도": "전남", "경상북도": "경북",
         "경상남도": "경남", "제주특별자치도": "제주"}
LABEL_POS = {"31": (37.12, 127.55), "23": (37.55, 126.4), "34": (36.5, 126.75), "11": (37.62, 126.98)}
MIN_N = {"시도": 100, "시군구": 30}
MAP_CFG = {"scrollZoom": True, "displaylogo": False}
NOBAR = {"displayModeBar": False}
pct = lambda x: f"{x * 100:.1f}%"

st.markdown(f"""
<style>
.stApp {{background: radial-gradient(ellipse at 50% 35%, #0f3d7a 0%, #08224a 45%, #041330 100%); color:{INK};}}
header[data-testid="stHeader"], footer {{display:none;}}
.block-container {{padding:.6rem 1.2rem .6rem; max-width:100%;}}
* {{font-family:"Malgun Gothic","Apple SD Gothic Neo",system-ui,sans-serif;}}
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"]) {{
  background:linear-gradient(180deg, rgba(20,70,140,.55), rgba(8,35,80,.55));
  border:1px solid rgba(90,180,255,.45) !important; border-radius:6px;
  box-shadow:0 0 14px rgba(60,160,255,.25), inset 0 0 18px rgba(60,160,255,.08);}}
.topbar {{display:flex; align-items:center; justify-content:space-between;
  background:linear-gradient(90deg, rgba(10,40,90,.9), rgba(20,80,160,.6), rgba(10,40,90,.9));
  border-bottom:1px solid rgba(90,180,255,.5); padding:.45rem 1rem; border-radius:4px; margin-bottom:.4rem;}}
.topbar .t {{font-size:2.72rem; font-weight:800; color:#fff; letter-spacing:.5px;}}
.topbar .s {{font-size:1.60rem; color:{INK2};}}
.topbar .r {{font-size:1.68rem; color:{INK}; text-align:right;}}
.ph {{display:flex; align-items:center; gap:.45rem; background:rgba(30,100,190,.55); margin:-.2rem -.2rem .45rem;
  padding:.28rem .6rem; border-left:3px solid {CYAN}; font-weight:700; font-size:1.76rem; color:#fff;}}
.ph:before {{content:""; width:8px; height:8px; background:{CYAN}; box-shadow:0 0 6px {CYAN};}}
.summary {{font-size:1.73rem; line-height:1.6; color:{INK};}}
.summary b {{color:{CYAN};}}
.summary .hot {{color:{ORANGE}; font-weight:700;}}
.note {{font-size:1.4rem !important; color:{INK2}; margin:0;}}
.row {{display:flex; justify-content:space-between; font-size:1.68rem; padding:.22rem .1rem; border-bottom:1px dashed rgba(120,170,230,.25);}}
.row .k {{color:{INK2};}} .row .v {{color:#fff; font-weight:700;}}
div[data-testid="stButtonGroup"] button {{padding:.2rem .5rem; min-height:2.6rem;}}
div[data-testid="stButtonGroup"] button p {{font-size:1.60rem;}}
div[data-testid="stTab"] {{background:rgba(20,70,140,.5); border:1px solid rgba(90,180,255,.4); border-radius:4px 4px 0 0; padding:.3rem 1rem; margin-right:.25rem;}}
div[data-testid="stTab"][aria-selected="true"] {{background:linear-gradient(180deg,#2f8fe0,#1b4f8f); box-shadow:0 0 10px rgba(63,200,255,.5);}}
div[data-testid="stTab"] p {{font-size:1.92rem !important; font-weight:700; color:#fff;}}
div[data-testid="stSelectbox"] *, div[data-testid="stSelectbox"] input {{font-size:1.68rem !important;}}
div[data-testid="stSelectbox"] *, div[data-testid="stSelectbox"] input {{line-height:1.35 !important;}}
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {{min-height:3.4rem !important; height:auto !important; align-items:center;}}
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div > div {{overflow:visible !important; padding-top:.2rem; padding-bottom:.2rem;}}
ul[data-testid="stSelectboxVirtualDropdown"] li, div[data-baseweb="popover"] li {{font-size:1.5rem !important; line-height:1.4 !important; min-height:2.8rem;}}
.st-key-close_pop button {{min-height:2.6rem; border:1px solid rgba(63,200,255,.6); background:rgba(20,70,140,.5);}}
.st-key-close_pop button p {{font-size:1.3rem !important; color:#fff;}}
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] {{display:none;}}
</style>""", unsafe_allow_html=True)


@st.cache_data
def load(stamp=None):
    # stamp = 데이터 파일 수정 시각. 파일이 바뀌면 캐시를 새로 읽는다
    names = ["agg_hospital", "agg_region_total", "agg_sido_dept", "agg_dept_month", "agg_sido_proc", "agg_sgg_proc",
             "agg_proc_month", "proc_keywords", "events_month"]
    d = {n: pd.read_parquet(PROC / f"{n}.parquet") for n in names}
    d["sido_geo"] = json.loads((PROC / "sido_simplified.geojson").read_text(encoding="utf-8"))
    d["sgg_geo"] = json.loads((PROC / "sgg_simplified.geojson").read_text(encoding="utf-8"))
    d["info"] = json.loads((PROC / "scoring_info.json").read_text(encoding="utf-8"))
    d["proc_info"] = json.loads((PROC / "proc_info.json").read_text(encoding="utf-8"))
    sp = PROC / "summaries_region.csv"
    d["summ"] = pd.read_csv(sp, dtype=str).set_index("region")["summary"] if sp.exists() else None
    p = SOUT / "final_comparison_human.csv"
    d["comp"] = pd.read_csv(p) if p.exists() else None
    return d


@st.cache_data
def centroids(_geo):
    out = {}
    for f in _geo["features"]:
        g = f["geometry"]
        ring = g["coordinates"][0] if g["type"] == "Polygon" else max(g["coordinates"], key=lambda p: len(p[0]))[0]
        xy = np.array(ring)
        out[f["properties"]["code"]] = (float(xy[:, 1].mean()), float(xy[:, 0].mean()))
    return {**out, **LABEL_POS}


D = load(tuple(sorted((f.name, f.stat().st_mtime_ns) for f in PROC.iterdir() if f.is_file())))
for g in (D["sido_geo"], D["sgg_geo"]):
    for f in g["features"]:
        f["id"] = f["properties"]["code"]
SIDO_CODE = {f["properties"]["name"]: f["properties"]["code"] for f in D["sido_geo"]["features"]}
H = D["agg_hospital"].assign(sido_code=lambda x: x.sido.map(SIDO_CODE), neg=lambda x: x.n_reviews * x.neg_rate)
NAT = float(H.neg.sum() / H.n_reviews.sum())
DEPT_RATE = (H.groupby("department").neg.sum() / H.groupby("department").n_reviews.sum()).to_dict()


def panel(title):
    c = st.container(border=True)
    c.markdown(f'<div class="ph">{title}</div>', unsafe_allow_html=True)
    return c


def style(fig, h, legend=False):
    fig.update_layout(height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color=INK2, size=24),
                      margin=dict(l=0, r=0, t=4, b=0), showlegend=legend, hoverlabel=dict(bgcolor="#0b2a55", font_color=INK, font_size=21),
                      legend=dict(orientation="h", y=1.1, x=0, font=dict(color=INK, size=22)))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor="rgba(120,170,230,.35)", tickfont=dict(color=INK, size=22))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor="rgba(120,170,230,.35)", tickfont=dict(color=INK, size=24))
    return fig


def hbar(values, labels, colors, h, fmt, vline=None, rng=None):
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker=dict(color=colors, line=dict(width=0)),
                           text=[fmt(v) for v in values], textposition="outside", textfont=dict(color="#fff", size=22),
                           hovertemplate="%{y}: %{text}<extra></extra>"))
    if vline is not None:
        fig.add_vline(x=vline, line_dash="dot", line_color=INK2)
    style(fig, h).update_layout(yaxis=dict(autorange="reversed"), bargap=0.35,
                                xaxis=dict(range=rng or [0, max(values) * 1.35], showticklabels=False, showgrid=False))
    return fig


def gauge(value, vmax, center, label, color=CYAN):
    v = float(np.clip(value / vmax, 0, 1))
    fig = go.Figure(go.Pie(values=[v, 1 - v], hole=0.8, sort=False, direction="clockwise", rotation=0,
                           marker=dict(colors=[color, TRACK], line=dict(width=0)), textinfo="none", hoverinfo="skip"))
    fig.add_annotation(text=f"<b>{center}</b>", x=0.5, y=0.55, showarrow=False, font=dict(size=45, color="#fff"))
    fig.add_annotation(text=label, x=0.5, y=0.32, showarrow=False, font=dict(size=18, color=INK2))
    fig.update_layout(height=260, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)", showlegend=False)
    return fig


def gauges(items):
    for c, it in zip(st.columns(len(items)), items):
        with c:
            st.plotly_chart(gauge(*it), width="stretch", config=NOBAR)


@st.cache_data
def shapes(_geo, key):
    out = {}
    for f in _geo["features"]:
        g = f["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        xs, ys = [], []
        for poly in polys:
            ring = np.array(poly[0])
            xs += ring[:, 0].tolist() + [None]
            ys += ring[:, 1].tolist() + [None]
        out[f["properties"]["code"]] = (xs, ys)
    return out


@st.cache_data
def grid_pts(_geo, key, step):
    gx, gy = np.meshgrid(np.arange(124.5, 131.0, step), np.arange(33.0, 38.7, step))
    gx, gy = gx.ravel(), gy.ravel()
    code = np.full(gx.shape, None, dtype=object)
    for f in _geo["features"]:
        g = f["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        for poly in polys:
            ring = np.asarray(poly[0])
            x0, y0 = ring.min(0)
            x1, y1 = ring.max(0)
            m = (gx >= x0) & (gx <= x1) & (gy >= y0) & (gy <= y1) & (code == None)  # noqa: E711
            if not m.any():
                continue
            px, py = gx[m], gy[m]
            inside = np.zeros(px.shape, bool)
            xa, ya = ring[:-1, 0], ring[:-1, 1]
            xb, yb = ring[1:, 0], ring[1:, 1]
            for i in range(len(xa)):
                cond = (ya[i] > py) != (yb[i] > py)
                xc = (xb[i] - xa[i]) * (py - ya[i]) / ((yb[i] - ya[i]) or 1e-12) + xa[i]
                inside ^= cond & (px < xc)
            idx = np.where(m)[0][inside]
            code[idx] = f["properties"]["code"]
    keep = code != None  # noqa: E711
    return gx[keep], gy[keep], code[keep]


def korea_map(df, geo, code_col, z, scale, zmin, zmax, zmid, hover_cols, hover_tpl, low, pins=None, h=680, cbar_title="", cbar=None, click=None, popup=None, leader=True, rich=None):
    from plotly.colors import sample_colorscale
    shp = shapes(geo, code_col)
    lo, hi = (zmin, zmax) if zmid is None else (min(zmin, 2 * zmid - zmax), max(zmax, 2 * zmid - zmin))
    fig = go.Figure()
    have = set(df[code_col])
    tips = {}
    for c, (xs, ys) in shp.items():
        if c not in have:
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", fill="toself", fillcolor="#0a1e3d",
                                     line=dict(color="rgba(140,210,255,.25)", width=0.6), hoverinfo="skip"))
    for row, is_low in zip(df.itertuples(index=False), low):
        c = getattr(row, code_col)
        if c not in shp:
            continue
        xs, ys = shp[c]
        t = float(np.clip((getattr(row, z) - lo) / (hi - lo), 0, 1))
        col = sample_colorscale(scale, [t])[0]
        if is_low:
            col = col.replace("rgb(", "rgba(").replace(")", ",.35)")
        cd = [getattr(row, k) for k in hover_cols]
        txt = hover_tpl.replace("<extra></extra>", "")
        for i, v in enumerate(cd):
            for fmt, f in [(":.1%", lambda x: f"{x:.1%}"), (":.2f", lambda x: f"{x:.2f}"), (":,", lambda x: f"{int(x):,}")]:
                txt = txt.replace(f"%{{customdata[{i}]{fmt}}}", f(v) if isinstance(v, (int, float, np.number)) else str(v))
            txt = txt.replace(f"%{{customdata[{i}]}}", str(v))
        if rich is not None and c in rich:
            txt = rich[c]
        tips[c] = txt
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", fill="toself", fillcolor=col, hoveron="fills",
                                 line=dict(color="rgba(140,210,255,.55)", width=0.8), text=txt, hoverinfo="text", name=""))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", hoverinfo="skip",
                             marker=dict(colorscale=scale, cmin=lo, cmax=hi, color=[lo], showscale=True,
                                         colorbar=dict(title=dict(text=cbar_title, font=dict(color=INK2, size=21)), tickfont=dict(color=INK2, size=21),
                                                       len=0.32, thickness=12, orientation="h", x=0.98, xanchor="right", y=0.04, yanchor="bottom", title_side="top", outlinewidth=0, **(cbar or {})))))
    if pins is not None:
        cen = centroids(geo)
        p = pins[pins[code_col].isin(cen)]
        lat, lon = [cen[c][0] for c in p[code_col]], [cen[c][1] for c in p[code_col]]
        cols = [ORANGE if hot else CYAN for hot in p.hot]
        fig.add_trace(go.Scatter(x=lon, y=lat, mode="markers", hoverinfo="skip",
                                 marker=dict(size=30, color=cols, opacity=0.25, line=dict(width=0)),
                                 selected=dict(marker=dict(opacity=0.25)), unselected=dict(marker=dict(opacity=0.25))))
        fig.add_trace(go.Scatter(x=lon, y=lat, mode="markers" if leader else "markers+text", hoverinfo="skip",
                                 text=None if leader else p.label,
                                 textposition=[PIN_POS.get(SHORT.get(x, x), "top center") for x in p.sido],
                                 textfont=dict(size=21, color="#fff"),
                                 marker=dict(size=12, color=cols, line=dict(width=1.5, color="#fff")),
                                 selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1))))
        P = pd.DataFrame({"lat": lat, "lon": lon, "label": p.label.values,
                          "west": [SHORT.get(x, x) in WEST for x in p.sido]})
        for west, (x0, top, bot) in [] if not leader else [(True, (125.8, 38.1, 33.4)), (False, (129.75, 38.1, 34.6))]:
            S = P[P.west == west].sort_values("lat", ascending=False)
            if S.empty:
                continue
            ys = np.linspace(top, bot, len(S)) if len(S) > 1 else [S.lat.iloc[0]]
            lx, ly = [], []
            for (_, r), y in zip(S.iterrows(), ys):
                lx += [r.lon, x0, None]
                ly += [r.lat, y, None]
            fig.add_trace(go.Scatter(x=lx, y=ly, mode="lines", hoverinfo="skip",
                                     line=dict(color="rgba(170,215,255,.6)", width=1.2, dash="dot"), cliponaxis=False))
            fig.add_trace(go.Scatter(x=[x0] * len(S), y=list(ys), mode="markers+text", text=S.label,
                                     textposition="middle left" if west else "middle right", hoverinfo="skip",
                                     textfont=dict(size=20, color="#fff"), marker=dict(size=5, color="rgba(170,215,255,.9)"),
                                     selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1), textfont=dict(color="#fff")),
                                     cliponaxis=False))
    cen_all = centroids(geo)
    if popup is not None and popup[0] in cen_all:
        py, px = cen_all[popup[0]]
        west = px < 127.6
        wide = pins is not None and leader
        bx = (126.3 if west else 129.6) if wide else (125.95 if west else 129.65)
        xa = ("right" if west else "left") if wide else ("left" if west else "right")
        by = float(np.clip(py, 34.2, 37.7))
        fig.add_trace(go.Scatter(x=[px, bx], y=[py, by], mode="lines", hoverinfo="skip", cliponaxis=False,
                                 line=dict(color=CYAN, width=2, dash="dot")))
        fig.add_trace(go.Scatter(x=[px], y=[py], mode="markers", hoverinfo="skip",
                                 marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(width=2.5, color=CYAN))))
        fig.add_annotation(x=bx, y=by, text=popup[1], showarrow=False, align="left", xanchor=xa, yanchor="middle",
                           bgcolor="rgba(7,28,64,.97)", bordercolor="rgba(63,200,255,.85)", borderwidth=1.5, borderpad=16,
                           font=dict(size=21, color="#fff"))
    if click is not None:
        step = 0.06 if code_col == "sido_code" else 0.035
        gx, gy, gc = grid_pts(geo, code_col, step)
        cc = [c for c in click if c in cen_all]
        xs = list(gx) + [cen_all[c][1] for c in cc]
        ys = list(gy) + [cen_all[c][0] for c in cc]
        cs = list(gc) + cc
        ok = [i for i, c in enumerate(cs) if c in click]
        fig.add_trace(go.Scatter(x=[xs[i] for i in ok], y=[ys[i] for i in ok], mode="markers",
                                 customdata=[cs[i] for i in ok], text=[tips.get(cs[i], click[cs[i]]) for i in ok], name="click",
                                 hovertemplate="%{text}<br><i>클릭하면 요약이 떠요</i><extra></extra>",
                                 marker=dict(size=14 if code_col == "sido_code" else 9, color="rgba(255,255,255,0.004)"),
                                 selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1))))
    fig.update_xaxes(visible=False, range=[125.8, 129.75] if pins is not None and leader else [125.9, 129.7])
    fig.update_yaxes(visible=False, range=[33.1, 38.65], scaleanchor="x", scaleratio=1.24)
    side = 190 if pins is not None and leader else 0
    fig.update_layout(height=h, margin=dict(l=side, r=side, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      dragmode="pan", hovermode="closest", showlegend=False,
                      hoverlabel=dict(bgcolor="rgba(7,28,64,.97)", bordercolor="rgba(63,200,255,.85)", font=dict(size=21, color="#fff"), align="left"))
    return fig


def summary(region, fallback):
    if D["summ"] is not None and region in D["summ"].index:
        return D["summ"][region]
    return fallback


def rows(items):
    st.markdown("".join(f'<div class="row"><span class="k">{k}</span><span class="v">{v}</span></div>' for k, v in items),
                unsafe_allow_html=True)


info, pinfo = D["info"], D["proc_info"]
months = D["agg_dept_month"].month
st.markdown(f'<div class="topbar"><div><span class="t">병원 리뷰 감성 지도</span>&nbsp;&nbsp;'
            f'<span class="s">Emotion Intelligence · 성형외과·피부과 (리뷰드)</span></div>'
            f'<div class="r">리뷰 {info["n_reviews"]:,}건 · 병원 {len(H):,}곳 · {months.min():%Y.%m} ~ {months.max():%Y.%m}<br>'
            f'<span class="s">감성 모델 {"KoELECTRA" if info["model"] == "koelectra" else info["model"]}</span></div></div>',
            unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["시술 특화", "감성 지도", "추이 · 이벤트"])

# =====================================================================
with tab1:
    L, C, R = st.columns([1, 1.75, 1], gap="small")
    with C:
        proc = st.segmented_control("시술", ["대표 시술"] + PROCEDURES, default="대표 시술", key="p_proc",
                                    label_visibility="collapsed") or "대표 시술"
        level = st.segmented_control("단위", ["시도", "시군구"], default="시도", key="p_level",
                                     label_visibility="collapsed") or "시도"
    S = D["agg_sido_proc"] if level == "시도" else D["agg_sgg_proc"]
    code, geo = ("sido_code", D["sido_geo"]) if level == "시도" else ("sgg_code", D["sgg_geo"])
    S = S.assign(name=S.sido if level == "시도" else S.sido.map(SHORT).fillna(S.sido) + " " + S.sgg)
    T = S.loc[S.groupby(code).spec.idxmax()] if proc == "대표 시술" else S[S.procedure == proc]
    T = T.assign(z=np.log2(T.spec.clip(lower=0.25)))
    low = T.n_tagged < MIN_N[level]
    pins = None
    if level == "시도":
        pins = T.assign(label=[f"{SHORT.get(s, s)} · {p if proc == '대표 시술' else f'{v:.2f}'}"
                               for s, p, v in zip(T.sido, T.procedure, T.spec)], hot=T.spec >= 1.4)
    with C:
        fig = korea_map(T, geo, code, "z", SEQ, -1, 1.5, None, ["name", "procedure", "spec", "n", "n_tagged", "neg_rate", "n_pos"],
                        "<b>%{customdata[0]}</b><br>%{customdata[1]} 특화도 %{customdata[2]:.2f}<br>그 시술 리뷰 %{customdata[3]:,}건(긍정 %{customdata[6]:,}) · "
                        "긍정 시술 리뷰 %{customdata[4]:,}건<br>부정률 %{customdata[5]:.1%}<extra></extra>", low, pins, 680, "특화도",
                        dict(tickvals=[-1, 0, 1], ticktext=["0.5배", "1배", "2배"]), leader=False)
        st.plotly_chart(fig, width="stretch", config=MAP_CFG)
        st.markdown(f'<p class="note">특화도 = 지역 <b>긍정</b> 리뷰 중 그 시술 언급 비중 ÷ 전국 긍정 리뷰 중 비중(부정 판정 리뷰 제외). '
                    f'주황 핀 = 1.4배 이상. 흐린 지역 = 긍정 시술 리뷰 {MIN_N[level]}건 미만(참고용).</p>', unsafe_allow_html=True)
    order = S.groupby("name").n_tagged.first().sort_values(ascending=False).index.tolist()
    with L:
        with panel("지역 프로필"):
            region = st.selectbox("지역", order, key="p_region", label_visibility="collapsed")
            one = S[S.name == region].set_index("procedure").reindex(PROCEDURES).dropna(subset=["n"])
            st.plotly_chart(hbar(one.spec.values, one.index, [ORANGE if s >= 1.4 else CYAN if s >= 1 else "#2b4f80" for s in one.spec],
                                 380, lambda v: f"{v:.2f}", 1, [0, max(2, one.spec.max() * 1.3)]), width="stretch", config=NOBAR)
        with panel("시술별 부정 리뷰 비율"):
            pm = D["agg_sido_proc"].assign(neg=lambda x: x.n * x.neg_rate).groupby("procedure")[["neg", "n"]].sum()
            pm = (pm.neg / pm.n).reindex(PROCEDURES).sort_values(ascending=False)
            st.plotly_chart(hbar(pm.values, pm.index, [ORANGE] * 2 + [CYAN] * (len(pm) - 2), 360, pct), width="stretch", config=NOBAR)
    with R:
        with panel("핵심 요약"):
            if len(one):
                top, n_tag = one.spec.idxmax(), int(one.n_tagged.iloc[0])
                kw = D["proc_keywords"].set_index("procedure").distinct_neg_keywords.get(top, "")
                fb = (f"<b>{region}</b>은(는) 긍정 시술 리뷰 {n_tag:,}건 중 <span class='hot'>{top}</span> 언급이 전국 평균의 "
                      f"<b>{one.spec.max():.2f}배</b>로 가장 특화돼 있습니다. {top} 부정률은 {pct(one.loc[top, 'neg_rate'])}입니다."
                      + (f" 전국적으로 {top} 불만에는 '{kw}' 같은 표현이 많습니다." if kw else "")
                      + (" <span class='note'>(표본 적음 · 참고용)</span>" if n_tag < MIN_N[level] else ""))
                st.markdown(f'<div class="summary">{summary(region, fb)}</div>', unsafe_allow_html=True)
        with panel("지역별 대표 시술"):
            sp = D["agg_sido_proc"]
            top_tbl = sp.loc[sp.groupby("sido").spec.idxmax()].sort_values("n_tagged", ascending=False).head(9)
            rows([(SHORT.get(s, s), f"{p} {v:.2f}배") for s, p, v in zip(top_tbl.sido, top_tbl.procedure, top_tbl.spec)])
            st.markdown('<p class="note">긍정 시술 리뷰가 많은 시도 순 · 특화도는 긍정 리뷰 기준</p>', unsafe_allow_html=True)
    with C:
        spec_max = float(one.spec.max()) if len(one) else 0
        gauges([(pinfo["tagged_rate"], 1, pct(pinfo["tagged_rate"]), "시술 언급 비율 (성형외과)"),
                (pinfo["neg_rate_tagged"], 0.1, pct(pinfo["neg_rate_tagged"]), "시술 리뷰 부정률", ORANGE),
                (spec_max, 3, f"{spec_max:.2f}배", f"{SHORT.get(region, region)} 최고 특화도")])

# =====================================================================
with tab2:
    L, C, R = st.columns([1, 1.75, 1], gap="small")
    with C:
        c1, c2 = st.columns([4, 1.2])
        dept = c1.segmented_control("진료과", ["전체", "성형외과", "피부과"], default="전체", key="s_dept",
                                    label_visibility="collapsed") or "전체"
        level2 = c2.segmented_control("단위", ["시도", "시군구"], default="시도", key="s_level",
                                      label_visibility="collapsed") or "시도"
    HH = H if dept == "전체" else H[H.department == dept]
    mid = float(HH.neg.sum() / HH.n_reviews.sum())
    code2, geo2 = ("sido_code", D["sido_geo"]) if level2 == "시도" else ("sgg_code", D["sgg_geo"])
    keys = ["sido_code", "sido"] if level2 == "시도" else ["sgg_code", "sido", "sgg"]
    RG = HH.groupby(keys).agg(n=("n_reviews", "sum"), neg=("neg", "sum"), n_h=("hospital_id", "size")).reset_index()
    RG["neg_rate"] = RG.neg / RG.n
    RG["name"] = RG.sido if level2 == "시도" else RG.sido.map(SHORT).fillna(RG.sido) + " " + RG.sgg
    min_n = MIN_N[level2] * 3
    vmax = max(float((RG.neg_rate - mid).abs().quantile(0.9)), 0.01)
    pins2 = RG.assign(label=[f"{SHORT.get(s, s)} {pct(v)}" for s, v in zip(RG.sido, RG.neg_rate)],
                      hot=RG.neg_rate > mid) if level2 == "시도" else None
    sd = D["agg_sido_dept"]
    rt = D["agg_region_total"].set_index("sgg_code").distinct_neg_keywords

    def neg_kw(r, k=5):
        if level2 == "시군구":
            kwr = rt.get(r.sgg_code, "") or ""
        else:
            kwr = ", ".join(sd[(sd.sido == r.sido) & ((sd.department == dept) | (dept == "전체"))].distinct_neg_keywords.dropna())
        return list(dict.fromkeys(k_ for k_ in kwr.split(", ") if k_))[:k]

    rich = {}
    for _, rr in RG.iterrows():
        d = (rr.neg_rate - mid) * 100
        kc = ORANGE if d > 0 else CYAN
        kws = neg_kw(rr, 3)
        rich[rr[code2]] = (f"<b>{rr['name']}</b><br>"
                           f"<span style='font-size:32px;color:{kc}'><b>{pct(rr.neg_rate)}</b></span>"
                           f"<span style='color:{kc}'>  {'▲' if d > 0 else '▼'} {abs(d):.1f}%p</span><br>"
                           f"<span style='font-size:15px;color:{INK2}'>부정률 · 리뷰 {int(rr.n):,} · 병원 {int(rr.n_h)}</span>"
                           + (f"<br><span style='font-size:15px;color:{INK2}'>주요 불만</span><br>"
                              f"<b>{'  ·  '.join(kws)}</b>" if kws else ""))
    with C:
        fig = korea_map(RG, geo2, code2, "neg_rate", DIV, mid - vmax, mid + vmax, mid, ["name", "neg_rate", "n", "n_h"],
                        "<b>%{customdata[0]}</b><br>부정률 %{customdata[1]:.1%}<br>리뷰 %{customdata[2]:,}건 · 병원 %{customdata[3]:,}곳<extra></extra>",
                        RG.n < min_n, pins2, 680, "부정률",
                        dict(tickformat=".0%", tickvals=[v for v in [mid - vmax, mid, mid + vmax] if v >= 0]),
                        rich=rich)
        st.plotly_chart(fig, width="stretch", config=MAP_CFG, )
        st.markdown(f'<p class="note">색 = {dept} 평균 부정률({pct(mid)}) 대비. 주황 = 평균보다 부정 리뷰가 많음, 하늘색 = 적음. '
                    f'흐린 지역 = 리뷰 {min_n}건 미만. 지역에 마우스를 올리면 요약이 뜹니다.</p>', unsafe_allow_html=True)
    RR = RG[RG.n >= min_n]
    with L:
        with panel(f"부정률 높은 {level2}"):
            hi = RR.nlargest(6, "neg_rate")
            st.plotly_chart(hbar(hi.neg_rate.values, hi.name, ORANGE, 330, pct, mid, [0, max(hi.neg_rate.max(), mid) * 1.35]),
                            width="stretch", config=NOBAR)
        with panel(f"부정률 낮은 {level2}"):
            lo = RR.nsmallest(6, "neg_rate")
            st.plotly_chart(hbar(lo.neg_rate.values, lo.name, CYAN, 330, pct, mid, [0, max(lo.neg_rate.max(), mid) * 1.35]),
                            width="stretch", config=NOBAR)
    with R:
        with panel("지역 요약"):
            opts2 = RG.sort_values("n", ascending=False).name.tolist()
            region2 = st.selectbox("지역", opts2, key=f"s_region_{level2}_{dept}",
                                   label_visibility="collapsed")
            r = RG[RG.name == region2].iloc[0]
            kwl = neg_kw(r)
            diff = (r.neg_rate - mid) * 100
            fb = (f"<b>{region2}</b> {dept} 리뷰 {int(r.n):,}건(병원 {int(r.n_h)}곳)의 부정률은 "
                  f"<span class='hot'>{pct(r.neg_rate)}</span>로 평균보다 <b>{abs(diff):.1f}%p {'높습니다' if diff > 0 else '낮습니다'}</b>."
                  + (f" 특히 많이 나온 불만: {', '.join(kwl)}." if kwl else ""))
            st.markdown(f'<div class="summary">{summary(region2, fb)}</div>', unsafe_allow_html=True)
        with panel("병원 (리뷰 많은 순)"):
            hs = HH[(HH.sido_code == r.sido_code) if level2 == "시도" else (HH.sgg_code == r.sgg_code)]
            hs = hs[hs.n_reviews >= 10].sort_values("n_reviews", ascending=False).head(8)
            rows([(h if len(h) <= 14 else h[:13] + "…", f"부정 {pct(v)}") for h, v in zip(hs.hospital_name, hs.neg_rate)])
    with C:
        gauges([(mid, 0.2, pct(mid), f"{dept} 부정률", ORANGE if mid > NAT else CYAN),
                (DEPT_RATE.get("성형외과", 0), 0.2, pct(DEPT_RATE.get("성형외과", 0)), "성형외과 부정률"),
                (DEPT_RATE.get("피부과", 0), 0.2, pct(DEPT_RATE.get("피부과", 0)), "피부과 부정률", ORANGE)])

# =====================================================================
with tab3:
    L, C, R = st.columns([1, 1.75, 1], gap="small")
    DM, EV = D["agg_dept_month"], D["events_month"]
    er = EV.assign(neg=lambda x: x.n * x.neg_rate).groupby("event_type")[["neg", "n"]].sum()
    er = (er.neg / er.n).reindex(["할인", "프로모션", "기타"])
    recent = {}
    for dname in DEPT_COLOR:
        x = DM[DM.department == dname].sort_values("month").assign(neg=lambda d: d.n * d.neg_rate)
        rec, prev = x.tail(6), x.iloc[-12:-6]
        recent[dname] = (rec.neg.sum() / rec.n.sum(), prev.neg.sum() / prev.n.sum())
    with C:
        c1, c2 = st.columns([4, 1.2])
        series = c1.segmented_control("보기", ["진료과", "시술"], default="진료과", key="t_series",
                                      label_visibility="collapsed") or "진료과"
        start = c2.selectbox("시작", ["2022-01", "2023-01", "2024-01", "2025-01"], index=1, key="t_start",
                             label_visibility="collapsed")
        with st.container(border=True):
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.06)
            if series == "진료과":
                lines = [(d, c, DM[(DM.department == d) & (DM.month >= start) & (DM.n >= 30)]) for d, c in DEPT_COLOR.items()]
            else:
                PM = D["agg_proc_month"]
                psel = st.session_state.get("t_procs") or ["눈", "필러/보톡스", "피부/레이저"]
                lines = [(p, c, PM[(PM.procedure == p) & (PM.month >= start) & (PM.n >= 30)])
                         for p, c in zip(psel[:3], [CYAN, ORANGE, AQUA])]
            for name, col, x in lines:
                fig.add_trace(go.Scatter(x=x.month, y=x.neg_rate, name=name, mode="lines+markers", line=dict(color=col, width=2),
                                         marker=dict(size=4), customdata=x.n,
                                         hovertemplate=f"{name} %{{y:.1%}} (%{{customdata:,}}건)<extra></extra>"), 1, 1)
            ev = EV[EV.month >= start]
            for et, col in EVENT_COLOR.items():
                x = ev[ev.event_type == et]
                fig.add_trace(go.Bar(x=x.month, y=x.n, name=f"이벤트: {et}", marker_color=col,
                                     hovertemplate=f"{et} 언급 %{{y:,}}건<extra></extra>"), 2, 1)
            em = ev.groupby("month").n.sum()
            if len(em):
                m, n = em.idxmax(), int(em.max())
                fig.add_vline(x=m, line_dash="dot", line_color=ORANGE, row=1, col=1)
                fig.add_annotation(x=m, y=1, yref="y domain", text=f"이벤트 언급 최다 {m:%Y.%m} ({n:,}건)", showarrow=False,
                                   font=dict(size=20, color=ORANGE), xanchor="right", yanchor="top", row=1, col=1)
            style(fig, 620, legend=True).update_layout(barmode="stack", hovermode="x unified", margin=dict(t=80),
                                                       legend=dict(y=1.02, yanchor="bottom"))
            fig.update_xaxes(dtick="M12", tickformat="%Y")
            fig.update_yaxes(title_font=dict(size=20, color=INK2))
            fig.update_yaxes(tickformat=".0%", title_text="부정 리뷰 비율", row=1, col=1)
            fig.update_yaxes(title_text="이벤트 언급", row=2, col=1)
            st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
            if series == "시술":
                st.multiselect("시술 (최대 3개)", PROCEDURES, default=["눈", "필러/보톡스", "피부/레이저"], max_selections=3, key="t_procs")
            st.markdown('<p class="note">월 리뷰 30건 미만 구간 제외. 최근 몇 달은 수집 시점과 가까워 리뷰 구성이 달라질 수 있어 해석에 주의.</p>',
                        unsafe_allow_html=True)
        gauges([(recent["성형외과"][0], 0.2, pct(recent["성형외과"][0]), "성형외과 최근 6개월 부정률"),
                (recent["피부과"][0], 0.2, pct(recent["피부과"][0]), "피부과 최근 6개월 부정률", ORANGE),
                (er["할인"], 0.2, pct(er["할인"]), "할인 언급 리뷰 부정률", ORANGE)])
    with L:
        with panel("이벤트 종류별 부정 리뷰 비율"):
            ev_all = pd.concat([pd.Series({"전체 평균": NAT}), er])
            st.plotly_chart(hbar(ev_all.values, ev_all.index, ["#2b4f80"] + [EVENT_COLOR[k] for k in er.index], 300, pct),
                            width="stretch", config=NOBAR)
        with panel("이벤트 언급 건수"):
            cnt = EV.groupby("event_type").n.sum().reindex(["할인", "프로모션", "기타"])
            rows([(k, f"{int(v):,}건") for k, v in cnt.items()] + [("합계", f"{int(cnt.sum()):,}건")])
    with R:
        with panel("흐름 요약"):
            txt = [f"<b>{d}</b> 최근 6개월 부정률 {pct(a)} (직전 6개월 {pct(b)}, {'▲' if a > b else '▼'} {abs(a - b) * 100:.1f}%p)"
                   for d, (a, b) in recent.items()]
            txt.append(f"이벤트 언급 리뷰 중 <span class='hot'>할인</span> 언급 리뷰의 부정률이 {pct(er['할인'])}로 "
                       f"전체 평균({pct(NAT)})보다 높습니다.")
            st.markdown('<div class="summary">' + "<br>".join(txt) + "</div>", unsafe_allow_html=True)
        with panel("시술별 특징적 불만 표현"):
            kw = D["proc_keywords"].set_index("procedure").reindex(PROCEDURES).distinct_neg_keywords.fillna("")
            rows([(p, ", ".join(k.split(", ")[:3])) for p, k in kw.items() if k])

with st.expander("모델 정보"):
    st.markdown("**최종 모델: KoELECTRA** — 사람 라벨 395건에서 LR과 동점, 두 모델 판정이 갈린 리뷰 177건 짝비교에서 "
                "KoELECTRA 115 / LR 62 (McNemar p<0.001). 부정 = 모델이 부정으로 분류한 리뷰. 반응만 있는 리뷰(ㅇ, ㅎㅎ 등)는 제외.")
    if D["comp"] is not None:
        st.dataframe(D["comp"][["model", "accuracy", "neg_precision", "neg_recall", "neg_f1"]]
                     .rename(columns={"model": "모델", "accuracy": "정확도", "neg_precision": "부정 정밀도",
                                      "neg_recall": "부정 재현율", "neg_f1": "부정 F1"}), hide_index=True)
