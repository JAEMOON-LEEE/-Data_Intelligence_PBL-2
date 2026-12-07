# Streamlit에서 병원·지역·시술별 감성 집계와 리뷰 요약을 보여준다.
"""병원 리뷰 감성 지도 대시보드 (성형외과·피부과, 리뷰드). 실행: streamlit run dashboard/app.py"""
import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
import plotly.io as pio
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
SOUT = ROOT / "sentiment" / "out"
TEAM = ROOT / "document_summary" / "combined_ko"
sys.path.insert(0, str(ROOT / "sentiment"))
import importlib  # noqa: E402

import procedures as _procedures  # noqa: E402

importlib.reload(_procedures)  # 대시보드를 켠 채로 procedures.py 가 바뀌어도 새 버전을 쓰도록
from procedures import PROCEDURES, eligible_procedures  # noqa: E402

st.set_page_config(page_title="병원 리뷰 감성 지도", layout="wide", initial_sidebar_state="collapsed")

INK, INK2, GRID = "#e8f3ff", "#8fb3d9", "rgba(120,170,230,.18)"
CYAN, ORANGE, AQUA, TRACK = "#3fc8ff", "#f5a03a", "#2ee6b0", "#12305a"
SEQ = [[0, "#0d2547"], [0.4, "#1b4f8f"], [0.75, "#2f8fe0"], [1, "#7fdcff"]]
DIV = [[0, "#7fdcff"], [0.25, "#2f8fe0"], [0.5, "#1a3560"], [0.75, "#d9822b"], [1, "#ffc27a"]]
DEPT_COLOR = {"성형외과": CYAN, "피부과": ORANGE}
# 실제로 받은 혜택 7종 (collection_preprocessing/benefit_rules.py), 건수 많은 순
EVENT_COLOR = {"가격할인·특가": CYAN, "무료시술·관리": AQUA, "사은품·경품": ORANGE, "1+1·추가회차": "#b48cff",
               "포인트·적립금": "#ff6b8b", "할인쿠폰": "#ffd84d", "캐시백·페이백": "#8fa3bf"}
BENEFITS = list(EVENT_COLOR)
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
.msum {{margin-top:.7rem; padding-top:.55rem; border-top:1px dashed rgba(120,170,230,.35);}}
.msum .cap {{font-size:1.3rem; color:{INK2}; margin-bottom:.25rem;}}
.msum .q {{font-size:1.45rem; line-height:1.5; color:{INK}; border-left:3px solid {CYAN}; padding:.15rem 0 .15rem .6rem; margin:.35rem 0;}}
.msum.neg .q {{border-left-color:{ORANGE};}}
.note {{font-size:1.4rem !important; color:{INK2}; margin:0;}}
.row {{display:flex; justify-content:space-between; font-size:1.68rem; padding:.22rem .1rem; border-bottom:1px dashed rgba(120,170,230,.25);}}
.row .k {{color:{INK2}; white-space:nowrap; margin-right:12px;}} .row .v {{color:#fff; font-weight:700; text-align:right;}}
div[data-testid="stButtonGroup"] button {{padding:.2rem .5rem; min-height:2.6rem;}}
div[data-testid="stButtonGroup"] button p {{font-size:1.60rem;}}
[data-testid="stTab"], button[data-baseweb="tab"], button[role="tab"] {{background:rgba(20,70,140,.5); border:1px solid rgba(90,180,255,.4); border-radius:4px 4px 0 0; padding:.3rem 1rem; margin-right:.25rem; height:auto !important; min-height:3.4rem;}}
[data-testid="stTab"][aria-selected="true"], button[data-baseweb="tab"][aria-selected="true"], button[role="tab"][aria-selected="true"] {{background:linear-gradient(180deg,#2f8fe0,#1b4f8f); box-shadow:0 0 10px rgba(63,200,255,.5);}}
[data-testid="stTab"] p, button[data-baseweb="tab"] p, button[role="tab"] p, button[role="tab"] div {{font-size:1.92rem !important; font-weight:700; color:#fff;}}
div[data-testid="stSelectbox"] *, div[data-testid="stSelectbox"] input {{font-size:1.68rem !important;}}
div[data-testid="stSelectbox"] *, div[data-testid="stSelectbox"] input {{line-height:1.35 !important;}}
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {{min-height:3.4rem !important; height:auto !important; align-items:center;}}
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div > div {{overflow:visible !important; padding-top:.2rem; padding-bottom:.2rem;}}
ul[data-testid="stSelectboxVirtualDropdown"] li, div[data-baseweb="popover"] li {{font-size:1.5rem !important; line-height:1.4 !important; min-height:2.8rem;}}
.st-key-close_pop button {{min-height:2.6rem; border:1px solid rgba(63,200,255,.6); background:rgba(20,70,140,.5);}}
.st-key-close_pop button p {{font-size:1.3rem !important; color:#fff;}}
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] {{display:none;}}
div[class*="st-key-hrow_"] button {{background:transparent; border:0; border-bottom:1px dashed rgba(120,170,230,.25); border-radius:0;
  justify-content:flex-start; text-align:left; padding:.35rem .2rem; min-height:0;}}
div[class*="st-key-hrow_"] button:hover {{background:rgba(63,200,255,.12); border-color:rgba(63,200,255,.5);}}
div[class*="st-key-hrow_"] button[kind="primary"], div[class*="st-key-hrow_"] button[data-testid="stBaseButton-primary"] {{
  background:rgba(63,200,255,.18); border-left:3px solid {CYAN};}}
div[class*="st-key-hrow_"] button p {{font-size:1.5rem !important; color:{INK}; text-align:left;}}
div[class*="st-key-hrow_"] button > div, div[class*="st-key-hrow_"] button [data-testid="stMarkdownContainer"] {{justify-content:flex-start; text-align:left; width:100%;}}
</style>""", unsafe_allow_html=True)


LAST_MONTH = pd.Timestamp("2026-11-01")   # 마지막으로 다 채워진 달


@st.cache_data
# 대시보드에 필요한 Parquet 집계, 지도 경계, 문서요약 데이터를 읽는다.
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
    # 문서 요약 (05_summaries.py 결과, 문서요약 팀 평가 결과)
    for n in ["summaries", "hospital_summary", "agg_sido_period", "agg_hosp_proc"]:
        f = PROC / f"{n}.parquet"
        d[n] = pd.read_parquet(f) if f.exists() else None
    f = ROOT / "document_summary" / "results" / "evaluation_by_model.csv"
    d["sum_eval"] = pd.read_csv(f) if f.exists() else None
    # 문서요약 팀 최종 결과 (document_summary/combined_ko, TextRank+MMR)
    T = {}
    for n, f in [("hosp", "summary_hospital"), ("hp", "summary_hospital_procedure"), ("reg", "summary_region"),
                 ("rp", "summary_region_procedure"), ("neg", "summary_region_negative"), ("ev", "summary_event"),
                 ("evb", "summary_event_benefit"), ("trend", "summary_trend_annotations")]:
        fp = TEAM / "results" / f"{f}.csv"
        if fp.exists():
            t = pd.read_csv(fp, dtype={"hospital_id": str, "key": str, "period": str})
            if "summary_status" not in t:
                t["summary_status"] = "ok"
            T[n] = t
    fp = TEAM / "aggregates" / "region_boundary_crosswalk.csv"
    if fp.exists():
        xw = pd.read_csv(fp, dtype={"sido_code": str, "sigungu_code": str})
        T["sido_path"] = xw[xw.region_level == "시도"].drop_duplicates("sido_code").set_index("sido_code").region_path.to_dict()
        sg = xw[xw.region_level != "시도"].assign(depth=lambda x: x.region_path.str.count("/"))
        T["sgg_path"] = sg.sort_values("depth").drop_duplicates("sigungu_code", keep="last").set_index("sigungu_code").region_path.to_dict()
    d["team"] = T
    # 2026년 12월은 수집 시점(12월 초)에 끝나지 않은 달이라 월별 그래프·최근 6개월 비교에서 뺀다
    for n in ["agg_dept_month", "agg_proc_month"]:
        d[n] = d[n][d[n].month <= LAST_MONTH]
    hm = pd.read_parquet(PROC / "agg_hospital_month.parquet")
    hm = hm[hm.month <= LAST_MONTH]
    months = sorted(hm.month.unique())
    rec, prev = months[-6:], months[-12:-6]
    x = hm[hm.month.isin(rec + prev)].merge(d["agg_hospital"][["hospital_id", "sido"]].drop_duplicates("hospital_id"), on="hospital_id")
    x = x.assign(per=np.where(x.month.isin(rec), "recent", "prev"), neg=x.n * x.neg)
    g = x.groupby(["sido", "per"])[["n", "neg"]].sum().unstack()
    pp = pd.DataFrame({"n_prev": g["n"]["prev"], "n_recent": g["n"]["recent"],
                       "neg_rate_prev": g["neg"]["prev"] / g["n"]["prev"],
                       "neg_rate_recent": g["neg"]["recent"] / g["n"]["recent"]}).reset_index()
    pp["sido_code"] = pp.sido.map({f["properties"]["name"]: f["properties"]["code"] for f in d["sido_geo"]["features"]})
    pp["change"] = pp.neg_rate_recent - pp.neg_rate_prev
    pp["recent_from"], pp["recent_to"] = rec[0].strftime("%Y-%m"), rec[-1].strftime("%Y-%m")
    d["agg_sido_period"] = pp.dropna(subset=["sido_code"])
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


D = load(tuple(sorted((f.name, f.stat().st_mtime_ns) for f in list(PROC.iterdir()) + list((TEAM / "results").glob("*.csv"))
                       if f.is_file())))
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
    two = "<br>" in label
    fig.add_annotation(text=label, x=0.5, y=0.27 if two else 0.32, showarrow=False, font=dict(size=16 if two else 18, color=INK2))
    fig.update_layout(height=260, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)", showlegend=False)
    return fig


_GAUGE_N = [0]


def gauges(items):
    for c, it in zip(st.columns(len(items)), items):
        with c:  # 같은 값의 게이지가 두 번 나와도 충돌하지 않도록 순번 key 를 준다
            _GAUGE_N[0] += 1
            st.plotly_chart(gauge(*it), width="stretch", config=NOBAR, key=f"gauge_{_GAUGE_N[0]}")



@st.cache_resource
def _plotlyjs():
    from plotly.offline import get_plotlyjs
    return get_plotlyjs()


def map_gauge_html(fig, data, default_code):
    """지도(plotly) 아래 게이지 3개를 붙인 HTML. 지역 위에 마우스를 올리면 게이지가 그 지역 값으로 바뀐다."""
    fj = pio.to_json(fig)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body{{margin:0;background:transparent;font-family:"Malgun Gothic","Apple SD Gothic Neo",system-ui,sans-serif;color:#fff;overflow:hidden}}
#cap{{text-align:center;color:{INK2};font-size:17px;margin:4px 0 0}} #cap b{{color:#fff}}
#g{{display:flex;justify-content:space-around}} .gg{{width:33%;text-align:center}}
.gg svg{{width:260px;height:260px}} .v{{font-size:40px;font-weight:700}} .l{{font-size:15px;fill:{INK2}}}
</style><script>{_plotlyjs()}</script></head><body>
<div id="map" style="width:100%;height:680px"></div><div id="cap"></div><div id="g"></div>
<script>
const FIG={fj}; const D={json.dumps(data, ensure_ascii=False)};
const CY="{CYAN}", OR="{ORANGE}", TR="{TRACK}", NATL="전국";
FIG.layout.autosize=true; delete FIG.layout.width;
Plotly.newPlot("map", FIG.data, FIG.layout, Object.assign({json.dumps(MAP_CFG)}, {{responsive:true}})).then(gd=>{{
  const fit=()=>Plotly.Plots.resize(gd);
  window.addEventListener("resize", fit); setTimeout(fit, 200); setTimeout(fit, 1000);
  gd.on("plotly_hover", e=>{{const m=e.points[0].data.meta; if(m) show(String(m));}});
}});
function pct(x){{return (x*100).toFixed(1)+"%";}}
function arc(f, sgn, r){{
  if(f<=0) return "";
  if(f>=0.999) return `<circle cx="130" cy="130" r="${{r}}" fill="none" stroke="COL" stroke-width="18"/>`;
  const t=sgn*f*2*Math.PI, x=130+r*Math.sin(t), y=130-r*Math.cos(t);
  return `<path d="M130 ${{130-r}} A ${{r}} ${{r}} 0 ${{f>0.5?1:0}} ${{sgn>0?1:0}} ${{x.toFixed(2)}} ${{y.toFixed(2)}}" fill="none" stroke="COL" stroke-width="18"/>`;
}}
function donut(f, sgn, color, val, l1, l2){{
  const r=118;
  return `<div class="gg"><svg viewBox="0 0 260 260"><circle cx="130" cy="130" r="${{r}}" fill="none" stroke="${{TR}}" stroke-width="18"/>
  ${{arc(f,sgn,r).replace("COL",color)}}<line x1="130" y1="${{130-r-12}}" x2="130" y2="${{130-r+12}}" stroke="#fff" stroke-width="2"/>
  <text x="130" y="132" text-anchor="middle" class="v" fill="${{color}}">${{val}}</text>
  <text x="130" y="168" text-anchor="middle" class="l">${{l1}}</text><text x="130" y="182" text-anchor="middle" class="l">${{l2}}</text></svg></div>`;
}}
// 진료과별로 가장 차이가 큰 지역이 원 한 바퀴가 되도록 맞춘다
const SC=[0,1,2].map(i=>Math.max(0.001,...Object.values(D).map(d=>d.rows[i].v===null?0:Math.abs(d.rows[i].v-d.rows[i].base))));
function show(code){{
  const d=D[code]; if(!d) return;
  document.getElementById("cap").innerHTML=`<b>${{d.name}}</b> 부정률 · 평균 = 0`;
  document.getElementById("g").innerHTML=d.rows.map((o,i)=>{{
    if(o.v===null) return donut(0,1,CY,"-",(i===0?"전국":o.lab)+" 평균 "+pct(o.base),"");
    const dd=o.v-o.base, sg=dd>=0?1:-1, col=dd>0?OR:CY;
    const val=(dd>0?"+":dd<0?"−":"±")+Math.abs(dd*100).toFixed(1)+"%p";
    return donut(Math.abs(dd)/SC[i], sg, col, val, (i===0?"전국":o.lab)+" 평균 "+pct(o.base), "");
  }}).join("");
}}
show("{default_code}");
</script></body></html>"""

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


# 지역 지표를 지도 색상으로 표시하고 선택할 때 볼 정보를 연결한다.
def korea_map(df, geo, code_col, z, scale, zmin, zmax, zmid, hover_cols, hover_tpl, low, pins=None, h=680, cbar_title="", cbar=None, click=None, popup=None, leader=True, rich=None, side_px=190, balance=False, show_scale=True):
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
                                 line=dict(color="rgba(140,210,255,.55)", width=0.8), text=txt, hoverinfo="text", name="", meta=str(c)))
    if show_scale:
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
        if balance:  # 핀이 한쪽에 몰리면 라벨을 좌우 번갈아 배치
            P["west"] = [i % 2 == 0 for i in range(len(P))]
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
    side = side_px if pins is not None and leader else 0
    fig.update_layout(height=h, margin=dict(l=side, r=side, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      dragmode="pan", hovermode="closest", showlegend=False,
                      hoverlabel=dict(bgcolor="rgba(7,28,64,.97)", bordercolor="rgba(63,200,255,.85)", font=dict(size=21, color="#fff"), align="left"))
    return fig


def summary(region, fallback):
    if D["summ"] is not None and region in D["summ"].index:
        return D["summ"][region]
    return fallback


def msum(kind, code, level, dept="전체", proc="", title="", neg=True):
    """05_summaries.py 의 요약문을 인용 블록으로 표시 (어떤 모델로 만들었는지 함께)."""
    S = D["summaries"]
    if S is None:
        return
    m = S[(S.kind == kind) & (S.code == str(code)) & (S.level == level) & (S.dept == dept) & (S.proc == proc)]
    if not len(m):
        st.markdown('<div class="msum"><div class="cap">요약할 리뷰가 부족합니다 (5건 미만)</div></div>', unsafe_allow_html=True)
        return
    m = m.iloc[0]
    qs = "".join(f'<div class="q">“{html.escape(t)}”</div>' for t in m.summary.split("\n"))
    st.markdown(f'<div class="msum{" neg" if neg else ""}"><div class="cap">{title} · 리뷰 {int(m.n_reviews):,}건'
                f'</div>{qs}</div>', unsafe_allow_html=True)


TSTATUS = {"no_reviews": "해당 조건의 리뷰가 없습니다", "no_eligible_evidence": "요약할 근거 문장이 없습니다"}


def team_path(code, level):
    """대시보드 지역 코드(2018 경계) → 문서요약 팀 region_path."""
    T = D["team"]
    key = "sido_path" if level == "시도" else "sgg_path"
    return T.get(key, {}).get(str(code))


def tsum(name, title, neg=True, **cond):
    """문서요약 팀 최종 요약(TextRank+MMR)을 인용 블록으로 표시."""
    t = D["team"].get(name)
    if t is None:
        return None
    m = t
    for k, v in cond.items():
        m = m[m[k].astype(str) == str(v)]
    if not len(m):
        st.markdown(f'<div class="msum"><div class="cap">{title} · 요약 없음</div></div>', unsafe_allow_html=True)
        return None
    m = m.iloc[0]
    txt = m.get("textrank_mmr_summary")
    if not isinstance(txt, str) or not txt.strip():
        st.markdown(f'<div class="msum"><div class="cap">{title} · {TSTATUS.get(m.summary_status, "요약 없음")}</div></div>',
                    unsafe_allow_html=True)
        return m
    qs = "".join(f'<div class="q">“{html.escape(x)}”</div>' for x in txt.split("\n") if x.strip())
    st.markdown(f'<div class="msum{" neg" if neg else ""}"><div class="cap">{title} · 리뷰 {int(m.get("input_review_count", m.get("review_count", 0))):,}건'
                f'</div>{qs}</div>', unsafe_allow_html=True)
    return m

def hosp_gauges(hr, comp, proc):
    """선택한 병원 기준 게이지: 긍정 리뷰 수 / 비교 병원 수와 순위 / 그 시술 평균 만족도 대비."""
    n_cmp = len(comp)
    avg = float(comp.score.mean()) if n_cmp else 0.0
    diff = float(hr.score) - avg
    rank = int((comp.score > hr.score).sum()) + 1
    gauges([(float(hr.pos_rate), 1, f"{int(hr.n_pos)}/{int(hr.n)}", f"{proc} 리뷰 중 긍정"),
            (1 - (rank - 1) / max(1, n_cmp), 1, f"{n_cmp}곳", f"비교 병원 중 {rank}위"),
            (abs(diff), 0.25, f"{diff:+.2f}", f"평균 만족도 {avg:.2f} 대비", CYAN if diff >= 0 else ORANGE)])


def hosp_table(hr, proc, n_cmp, hall):
    """병원 상세: 설명 문장 대신 데이터만."""
    items = [("병원", f"<b>{html.escape(hr.hospital_name)}</b>"), ("지역", hr.region),
             (f"{proc} 언급 리뷰", f"{int(hr.n)}건"), ("긍정", f"{int(hr.n_pos)}건 ({pct(hr.pos_rate)})"),
             ("만족도 점수", f"{hr.score:.2f}"), ("순위", f"{int(hr.rank_nat)}위 / {n_cmp}곳")]
    if len(hall):
        items += [("병원 전체 리뷰", f"{int(hall.n_reviews.iloc[0]):,}건"), ("병원 전체 부정률", pct(hall.neg_rate.iloc[0]))]
    rows(items)


def rows(items):
    st.markdown("".join(f'<div class="row"><span class="k">{k}</span><span class="v">{v}</span></div>' for k, v in items),
                unsafe_allow_html=True)


info, pinfo = D["info"], D["proc_info"]
if "share_nat" in pinfo:          # 예전 형식(성형외과만) 호환
    pinfo = {"성형외과": pinfo}
DEPT_PROCS = {d: eligible_procedures(v.get("share_nat", {})) for d, v in pinfo.items()}
for _k in ["agg_sido_proc", "agg_sgg_proc", "agg_proc_month", "proc_keywords"]:
    if "department" not in D[_k]:
        D[_k] = D[_k].assign(department="성형외과")
months = D["agg_dept_month"].month
st.markdown(f'<div class="topbar"><div><span class="t">병원 리뷰 감성 지도</span>&nbsp;&nbsp;'
            f'<span class="s">Emotion Intelligence · 성형외과·피부과 (리뷰드)</span></div>'
            f'<div class="r">리뷰 {info["n_reviews"]:,}건 · 병원 {len(H):,}곳 · {months.min():%Y.%m} ~ {months.max():%Y.%m}</div></div>',
            unsafe_allow_html=True)

tab0, tab1, tab2, tab3 = st.tabs(["부위별 병원", "지역 특화", "지역 부정률", "추이 · 이벤트"])

# =====================================================================
# ① 부위별 병원 (매장 수준: 병원별 감성 점수 + 요약문)
with tab0:
    RK = D["agg_hosp_proc"]
    L, C, R = st.columns([1, 1.75, 1], gap="small")
    if RK is None or not len(RK):
        st.info("agg_hosp_proc.parquet 이 없습니다. sentiment/04_score_and_aggregate.py 를 다시 실행하세요.")
    else:
        with C:
            c1, c2 = st.columns([3, 1.2])
            hdept = c1.segmented_control("진료과", list(pinfo), default=list(pinfo)[0], key="h_dept",
                                         label_visibility="collapsed") or list(pinfo)[0]
            hlevel = c2.segmented_control("단위", ["시도", "시군구"], default="시도", key="h_level",
                                          label_visibility="collapsed") or "시군구"
            hprocs = [p for p in DEPT_PROCS[hdept] if ((RK.department == hdept) & (RK.procedure == p)).any()]
            hproc = st.segmented_control("시술", ["시술별 1위"] + hprocs, default="시술별 1위", key=f"h_proc_{hdept}",
                                         label_visibility="collapsed") or "시술별 1위"
        if hproc == "시술별 1위":
            # 시술마다 전국 1위 병원만 모아 한 화면에: "가슴은 어느 병원, 눈은 어느 병원"
            W = RK[(RK.department == hdept) & (RK.rank_nat == 1) & RK.procedure.isin(hprocs)].copy()
            W["procedure"] = pd.Categorical(W.procedure, hprocs, ordered=True)
            W = W.sort_values("procedure")
            W["region"] = W.sido.map(SHORT).fillna(W.sido) + " " + W.sgg
            ncmp = RK[RK.department == hdept].groupby("procedure").size()
            cnt1 = W.groupby(["sido_code", "sido"]).agg(n1=("procedure", "size"),
                                                         procs=("procedure", lambda x: ", ".join(map(str, x)))).reset_index()
            def _short(h):  # 지도 라벨용 병원 이름 줄이기 (전체 이름은 왼쪽 목록)
                for suf in ("성형외과의원", "피부과의원", "성형외과", "피부과", "의원", "병원"):
                    if h.endswith(suf) and len(h) > len(suf):
                        return h[: -len(suf)]
                return h
            pinsW = W.assign(label=[f"<b>{p}</b><br>{h}" for p, h in zip(W.procedure, W.hospital_name)], hot=True)
            with C:
                fig = korea_map(cnt1.iloc[0:0], D["sido_geo"], "sido_code", "n1", SEQ, 0, 3, None,
                                ["sido", "n1", "procs"], "<b>%{customdata[0]}</b><br>시술 1위 병원 %{customdata[1]}곳<br>%{customdata[2]}<extra></extra>",
                                np.zeros(0, bool), pinsW, 760, "", leader=True, side_px=230, balance=True, show_scale=False)
                st.plotly_chart(fig, width="stretch", config=MAP_CFG)
            topkey = f"h_top_{hdept}"
            with L:
                with panel("시술별 1위 병원"):
                    cur = st.session_state.get(topkey, str(W.procedure.iloc[0]) if len(W) else "")
                    for r in W.itertuples():
                        pr_ = str(r.procedure)
                        st.button(f"**{pr_}** · {r.hospital_name}  \n{r.region} · {int(r.n_pos)}/{int(r.n)} 긍정 · 비교 {int(ncmp.get(pr_, 0))}곳",
                                  key=f"hrow_top_{hdept}_{pr_}", width="stretch", type="primary" if pr_ == cur else "secondary",
                                  on_click=lambda v=pr_, k=topkey: st.session_state.__setitem__(k, v))
            with R:
                with panel("1위 병원 상세"):
                    psel = st.selectbox("시술", [str(p) for p in W.procedure], key=topkey, label_visibility="collapsed")
                    hr = W[W.procedure.astype(str) == psel].iloc[0]
                    with C:
                        hosp_gauges(hr, RK[(RK.department == hdept) & (RK.procedure == psel)], psel)
                    hall = H[H.hospital_id.astype(str) == str(hr.hospital_id)]
                    hosp_table(hr, psel, int(ncmp.get(psel, 0)), hall)
                    tsum("hp", f"{psel} 호평 요약", neg=False, key=f"{hr.hospital_id}|{psel}")
                    tsum("hosp", "병원 전체 요약", neg=False, hospital_id=hr.hospital_id)
        else:
            K = RK[(RK.department == hdept) & (RK.procedure == hproc)].copy()
            K["region"] = K.sido.map(SHORT).fillna(K.sido) + " " + K.sgg
            hcode, hgeo, hrank = (("sido_code", D["sido_geo"], "rank_sido") if hlevel == "시도"
                                  else ("sgg_code", D["sgg_geo"], "rank_sgg"))
            cnt = K.groupby(hcode).size().rename("n_h")
            T0 = K[K[hrank] == 1].merge(cnt, left_on=hcode, right_index=True)
            T0["name"] = T0.sido if hlevel == "시도" else T0.region
            top10 = K[K.rank_nat <= 10]
            pins0 = (top10.assign(label="", hot=top10.rank_nat <= 3).drop_duplicates(hcode) if len(top10) else None)
            with C:
                fig = korea_map(T0, hgeo, hcode, "score", SEQ, float(max(0.3, T0.score.min() - 0.02)) if len(T0) else 0.3,
                                float(T0.score.max()) if len(T0) else 1.0, None,
                                ["name", "hospital_name", "n", "pos_rate", "score", "n_h"],
                                "<b>%{customdata[0]}</b><br>1위 %{customdata[1]}<br>" + hproc + " 언급 %{customdata[2]:,}건 · 긍정 %{customdata[3]:.1%}"
                                "<br>만족도 점수 %{customdata[4]:.2f} · 비교 병원 %{customdata[5]:,}곳<extra></extra>",
                                np.zeros(len(T0), bool), pins0, 680, "만족도 점수", leader=False)
                st.plotly_chart(fig, width="stretch", config=MAP_CFG)
                st.markdown(f'<p class="note">색 = 그 지역에서 <b>{hproc}</b> 리뷰 만족도 1위 병원의 점수(긍정률 95% 신뢰구간 하한, Wilson). '
                            f'그 시술을 언급한 리뷰 10건 이상인 병원만 비교. 핀 = 전국 상위 10곳이 있는 지역(주황 = 상위 3곳), '
                            f'병원 좌표가 없어 {hlevel} 중심에 표시. 어두운 지역 = 비교할 병원 없음. 리뷰 반응 기준이며 의료 실력 평가가 아님.</p>', unsafe_allow_html=True)
            with L:
                pickkey = f"h_pick_{hdept}_{hproc}"
                with panel(f"{hproc} 만족도 TOP 10 (전국)"):
                    t = K.sort_values("rank_nat").head(10)
                    cur = st.session_state.get(pickkey, "")
                    for r in t.itertuples():
                        lab = f"{int(r.rank_nat)}. {r.hospital_name} ({r.region})"
                        st.button(f"**{int(r.rank_nat)}. {r.hospital_name}** · {r.score:.2f}  \n{r.region} · {int(r.n_pos)}/{int(r.n)} 긍정",
                                  key=f"hrow_pick_{hdept}_{hproc}_{r.hospital_id}", width="stretch",
                                  type="primary" if lab == cur else "secondary",
                                  on_click=lambda v=lab, k=pickkey: st.session_state.__setitem__(k, v))
                with panel("지역별 1위"):
                    regs = K.groupby("sido").size().sort_values(ascending=False).index.tolist()
                    rsel = st.selectbox("지역", regs, key=f"h_reg_{hdept}_{hproc}", label_visibility="collapsed")
                    t2 = K[K.sido == rsel].sort_values("score", ascending=False).head(5)
                    rows([(f"{r.hospital_name[:12]}<br><span class='note'>{r.sgg}</span>", f"{r.score:.2f}") for r in t2.itertuples()])
            with R:
                with panel("병원 상세"):
                    cand = K.sort_values("rank_nat").head(30)
                    labels = [f"{int(r.rank_nat)}. {r.hospital_name} ({r.region})" for r in cand.itertuples()]
                    hpick = st.selectbox("병원", labels, key=f"h_pick_{hdept}_{hproc}", label_visibility="collapsed")
                    st.session_state.setdefault(f"h_pick_{hdept}_{hproc}", hpick)
                    hr = cand.iloc[labels.index(hpick)]
                    with C:
                        hosp_gauges(hr, K, hproc)
                    hall = H[H.hospital_id.astype(str) == str(hr.hospital_id)]
                    hosp_table(hr, hproc, len(K), hall)
                    tsum("hp", f"{hproc} 호평 요약", neg=False, key=f"{hr.hospital_id}|{hproc}")
                    tsum("hosp", "병원 전체 요약", neg=False, hospital_id=hr.hospital_id)

# =====================================================================
with tab1:
    L, C, R = st.columns([1, 1.75, 1], gap="small")
    with C:
        c1, c2 = st.columns([3, 1.2])
        sdept = c1.segmented_control("진료과", list(pinfo), default=list(pinfo)[0], key="p_dept",
                                     label_visibility="collapsed") or list(pinfo)[0]
        level = c2.segmented_control("단위", ["시도", "시군구"], default="시도", key="p_level",
                                     label_visibility="collapsed") or "시도"
        PR = DEPT_PROCS[sdept]
        proc = st.segmented_control("시술", ["대표 시술"] + PR, default="대표 시술", key=f"p_proc_{sdept}",
                                    label_visibility="collapsed") or "대표 시술"
    S = D["agg_sido_proc"] if level == "시도" else D["agg_sgg_proc"]
    S = S[(S.department == sdept) & S.procedure.isin(PR)]
    code, geo = ("sido_code", D["sido_geo"]) if level == "시도" else ("sgg_code", D["sgg_geo"])
    S = S.assign(name=S.sido if level == "시도" else S.sido.map(SHORT).fillna(S.sido) + " " + S.sgg)
    T = S.loc[S.groupby(code).spec.idxmax()] if proc == "대표 시술" else S[S.procedure == proc]
    T = T.assign(z=np.log2(T.spec.clip(lower=0.25)))
    low = T.n_tagged < MIN_N[level]
    pins = None
    if level == "시도":
        pins = T.assign(label=[f"{SHORT.get(s, s)} · {p if proc == '대표 시술' else f'{v:.2f}'}"
                               for s, p, v in zip(T.sido, T.procedure, T.spec)],
                       hot=True if proc == "대표 시술" else T.spec == T.spec.max())
    with C:
        fig = korea_map(T, geo, code, "z", SEQ, -1, 1.5, None, ["name", "procedure", "spec", "n", "n_tagged", "neg_rate", "n_pos"],
                        "<b>%{customdata[0]}</b><br>%{customdata[1]} 특화도 %{customdata[2]:.2f}<br>그 시술 리뷰 %{customdata[3]:,}건(긍정 %{customdata[6]:,}) · "
                        "긍정 시술 리뷰 %{customdata[4]:,}건<br>부정률 %{customdata[5]:.1%}<extra></extra>", low, pins, 680, "특화도",
                        dict(tickvals=[-1, 0, 1], ticktext=["0.5배", "1배", "2배"]), leader=False, show_scale=False)
        st.plotly_chart(fig, width="stretch", config=MAP_CFG)
    order = S.groupby("name").n_tagged.first().sort_values(ascending=False).index.tolist()
    with L:
        with panel("지역 프로필"):
            region = st.selectbox("지역", order, key=f"p_region_{sdept}_{level}", label_visibility="collapsed")
            one = S[S.name == region].set_index("procedure").reindex(PR).dropna(subset=["n"])
            st.plotly_chart(hbar(one.spec.values, one.index, [ORANGE if s == one.spec.max() else CYAN if s >= 1 else "#2b4f80" for s in one.spec],
                                 380, lambda v: f"{v:.2f}", 1, [0, max(2, one.spec.max() * 1.3)]), width="stretch", config=NOBAR)
        with panel("시술별 부정 리뷰 비율"):
            pm = D["agg_sido_proc"][D["agg_sido_proc"].department == sdept].assign(neg=lambda x: x.n * x.neg_rate)
            pm = pm.groupby("procedure")[["neg", "n"]].sum()
            pm = (pm.neg / pm.n).reindex(PR).sort_values(ascending=False)
            st.plotly_chart(hbar(pm.values, pm.index, [ORANGE] + [CYAN] * (len(pm) - 1), 360, pct), width="stretch", config=NOBAR)
    with R:
        with panel("핵심 요약"):
            if len(one):
                top, n_tag = one.spec.idxmax(), int(one.n_tagged.iloc[0])
                pk = D["proc_keywords"]
                kw = pk[pk.department == sdept].set_index("procedure").distinct_neg_keywords.get(top, "")
                rows([("지역", region), ("긍정 시술 리뷰", f"{n_tag:,}건" + (" (표본 적음)" if n_tag < MIN_N[level] else "")),
                      ("최고 특화 시술", top), ("특화도", f"{one.spec.max():.2f}배"),
                      (f"{top} 부정률", pct(one.loc[top, "neg_rate"]))]
                     + ([(f"{top} 주요 불만", kw)] if kw else []))
                tp = team_path(one[code].iloc[0], level)
                trp = D["team"].get("rp")
                tproc = None
                if trp is not None and tp:
                    mm = trp[(trp.region_path == tp) & (trp.dept_scope == sdept)]
                    tproc = mm.procedure.iloc[0] if len(mm) else None
                tsum("rp", f"{tproc or top} 호평 요약" + (" (요약 팀 집계 기준 대표 시술)" if tproc and tproc != top else ""),
                     neg=False, region_path=tp, dept_scope=sdept)
                tsum("reg", "지역 리뷰 요약", neg=False, region_path=tp, dept_scope=sdept)
        with panel("지역별 대표 시술"):
            sp = D["agg_sido_proc"]
            sp = sp[(sp.department == sdept) & sp.procedure.isin(PR)]
            top_tbl = sp.loc[sp.groupby("sido").spec.idxmax()].sort_values("n_tagged", ascending=False).head(9)
            rows([(SHORT.get(s, s), f"{p} {v:.2f}배") for s, p, v in zip(top_tbl.sido, top_tbl.procedure, top_tbl.spec)])
    with C:
        spec_max = float(one.spec.max()) if len(one) else 0
        pi = pinfo[sdept]
        nat_neg = float(pi["neg_rate_tagged"])
        if len(one) and one.n_tagged_all.iloc[0] > 0:
            reg_neg = 1 - float(one.n_tagged.iloc[0]) / float(one.n_tagged_all.iloc[0])
        else:
            reg_neg = nat_neg
        dpp = (reg_neg - nat_neg) * 100
        gauges([(reg_neg, max(0.1, nat_neg * 3), pct(reg_neg), f"부정률 · 전국 {pct(nat_neg)}보다 {abs(dpp):.1f}%p {'높음' if dpp > 0 else '낮음' if dpp < 0 else '같음'}",
                 ORANGE if dpp > 0 else CYAN),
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

    # 지역별 비교: 전체(전국 평균 대비), 성형외과·피부과(각 진료과 평균 대비)
    CMP = [("전체", NAT, H)] + [(dp, DEPT_RATE.get(dp, 0), H[H.department == dp]) for dp in ("성형외과", "피부과")]
    CMPT = {}
    for lab, base, hh in CMP:
        g = hh.groupby(code2).agg(n=("n_reviews", "sum"), neg=("neg", "sum"))
        CMPT[lab] = (base, g)

    def cmp_rows(c):
        out = []
        for lab, (base, g) in CMPT.items():
            if c in g.index and g.loc[c, "n"] > 0:
                v = float(g.loc[c, "neg"] / g.loc[c, "n"])
                out.append((lab, v, base, int(g.loc[c, "n"])))
            else:
                out.append((lab, None, base, 0))
        return out

    def cmp_txt(v, base):
        d = (v - base) * 100
        return f"{'전국' if base == NAT else '평균'} {pct(base)}보다 {abs(d):.1f}%p {'높음' if d > 0 else '낮음' if d < 0 else '같음'}"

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
        map_slot = st.empty()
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
            rows([(f"{dept} 리뷰", f"{int(r.n):,}건"), ("병원", f"{int(r.n_h):,}곳"),
                  ("부정률", pct(r.neg_rate)), ("평균 대비", f"{diff:+.1f}%p (평균 {pct(mid)})")]
                 + ([("주요 불만", ", ".join(kwl[:3]))] if kwl else []))
            tsum("neg", "최근 6개월 불만 요약 (26.06~11)", region_path=team_path(r[code2], level2), dept_scope=dept)
        with panel("병원 (리뷰 많은 순)"):
            hs = HH[(HH.sido_code == r.sido_code) if level2 == "시도" else (HH.sgg_code == r.sgg_code)]
            hs = hs[hs.n_reviews >= 10].sort_values("n_reviews", ascending=False).head(8)
            rows([(h if len(h) <= 14 else h[:13] + "…", f"부정 {pct(v)}") for h, v in zip(hs.hospital_name, hs.neg_rate)])
            if len(hs):
                hsel = st.selectbox("병원 요약", hs.hospital_name.tolist(), key=f"s_hosp_{level2}_{dept}_{region2}",
                                    label_visibility="collapsed")
                hr = hs[hs.hospital_name == hsel].iloc[0]
                tsum("hosp", f"병원 요약 · 부정률 {pct(hr.neg_rate)}", neg=False, hospital_id=hr.hospital_id)
    # 지도 + 게이지를 한 화면(HTML)으로 묶어서, 지역에 마우스를 올리면 아래 게이지가 바로 바뀌게 한다
    GD = {}
    for _, rr in RG.iterrows():
        GD[str(rr[code2])] = {"name": rr["name"], "rows": [
            {"lab": lab, "v": v, "base": base} for lab, v, base, n_ in cmp_rows(rr[code2])]}
    map_slot.empty()
    with map_slot.container():
        components.html(map_gauge_html(fig, GD, str(r[code2])), height=680 + 310, scrolling=False)

# =====================================================================
with tab3:
    L, C, R = st.columns([1, 1.75, 1], gap="small")
    DM, EV = D["agg_dept_month"], D["events_month"]
    er = EV.assign(neg=lambda x: x.n * x.neg_rate).groupby("event_type")[["neg", "n"]].sum()
    ecnt = er.n.reindex(BENEFITS).fillna(0).astype(int)
    er = (er.neg / er.n).reindex(BENEFITS)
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
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.52, 0.48], vertical_spacing=0.05)
            if series == "진료과":
                lines = [(d, c, DM[(DM.department == d) & (DM.month >= start) & (DM.n >= 30)]) for d, c in DEPT_COLOR.items()]
            else:
                PM = D["agg_proc_month"][D["agg_proc_month"].department == "성형외과"]
                psel = st.session_state.get("t_procs") or ["눈", "필러/보톡스", "피부/레이저"]
                lines = [(p, c, PM[(PM.procedure == p) & (PM.month >= start) & (PM.n >= 30)])
                         for p, c in zip(psel[:3], [CYAN, ORANGE, AQUA])]
            for name, col, x in lines:
                fig.add_trace(go.Scatter(x=x.month, y=x.neg_rate, name=name, mode="lines+markers", line=dict(color=col, width=2),
                                         marker=dict(size=4), customdata=x.n,
                                         hovertemplate=f"{name} %{{y:.1%}} (%{{customdata:,}}건)<extra></extra>"), 1, 1)
            ev = EV[(EV.month >= start) & (EV.month <= LAST_MONTH)]
            for et, col in EVENT_COLOR.items():
                x = ev[ev.event_type == et]
                fig.add_trace(go.Bar(x=x.month, y=x.n, name=et, marker_color=col,
                                     hovertemplate=f"{et} %{{y:,}}건<extra></extra>"), 2, 1)
            # 진료과별 부정률 최고·최저 달 주석 (문서요약 팀 summary_trend_annotations.csv)
            TA = D["team"].get("trend")
            if series == "진료과" and TA is not None:
                ys = [v for _, _, x in lines for v in x.neg_rate]
                top = max(ys) if ys else 0.2
                x0 = pd.Timestamp(start)
                x1 = max((x.month.max() for _, _, x in lines if len(x)), default=x0)
                at = lambda f: x0 + (x1 - x0) * f
                TA = TA.assign(mx=pd.to_datetime(TA["년월"] + "-01"))
                TA = TA[TA.mx >= x0]
                # 피부과(주황) 주석은 그래프 위쪽, 성형외과(파랑) 주석은 0% 아래쪽 빈칸에 날짜 순으로 놓는다
                for dept_, ty, fx in [("피부과", top * 1.38, (0.3, 0.74)), ("성형외과", -top * 0.42, (0.3, 0.74))]:
                    sub = TA[TA["진료과"] == dept_].sort_values("mx")
                    for (_, r), f in zip(sub.iterrows(), fx):
                        kind = r["구분"]
                        note = str(r["주석"])
                        note = "<br>".join(note[i:i + 17] for i in range(0, len(note), 17))
                        col = DEPT_COLOR.get(r["진료과"], INK)
                        fig.add_annotation(x=r.mx, y=float(r["부정률"]), ax=at(f), ay=ty, axref="x", ayref="y",
                                           row=1, col=1, showarrow=True, arrowhead=2, arrowcolor=col, arrowwidth=1.5,
                                           text=f"<b>{r['진료과']} {kind} {pct(float(r['부정률']))}</b><br>"
                                                f"{r['년월']} · 리뷰 {int(r['월리뷰수']):,}건<br>{note}",
                                           align="left", font=dict(size=14, color=INK), bgcolor="rgb(8,30,66)",
                                           bordercolor=col, borderwidth=1, borderpad=5)
                fig.update_yaxes(range=[-top * 0.78, top * 1.62], tickvals=[i / 20 for i in range(int(top * 1.62 * 20) + 1)],
                                 row=1, col=1)
            style(fig, 820, legend=True).update_layout(barmode="stack", hovermode="x unified", margin=dict(t=80),
                                                       legend=dict(y=1.02, yanchor="bottom"))
            fig.update_xaxes(dtick="M12", tickformat="%Y")
            fig.update_yaxes(title_font=dict(size=20, color=INK2))
            fig.update_yaxes(tickformat=".0%", title_text="부정 리뷰 비율", row=1, col=1)
            fig.update_yaxes(title_text="받은 혜택 (혜택별)", row=2, col=1)
            st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
            if series == "시술":
                st.multiselect("시술 (최대 3개)", PROCEDURES, default=["눈", "필러/보톡스", "피부/레이저"], max_selections=3, key="t_procs")
        gauges([(recent["성형외과"][0], 0.2, pct(recent["성형외과"][0]), "성형외과 최근 6개월 부정률"),
                (recent["피부과"][0], 0.2, pct(recent["피부과"][0]), "피부과 최근 6개월 부정률", ORANGE),
                (er["가격할인·특가"], 0.2, pct(er["가격할인·특가"]), "가격할인·특가 리뷰 부정률", ORANGE)])
    with L:
        with panel("혜택 종류별 부정 리뷰 비율"):
            ok = ecnt[ecnt >= 10].index      # 10건 미만 혜택은 비율이 의미 없어 막대에서 뺀다
            ev_all = pd.concat([pd.Series({"전체 평균": NAT}), er.reindex(ok).fillna(0)])
            st.plotly_chart(hbar(ev_all.values, ev_all.index, ["#2b4f80"] + [EVENT_COLOR[k] for k in ok], 360, pct),
                            width="stretch", config=NOBAR)
        with panel("받은 혜택 건수"):
            rows([(k, f"{int(v):,}건") for k, v in ecnt.items()]
                 + [("혜택별 합계", f"{int(ecnt.sum()):,}건"), ("혜택 받은 리뷰", f"{int(info.get('benefit_reviews', 0)):,}건")])
    with R:
        with panel("혜택별 리뷰 요약"):
            esel = st.selectbox("혜택", BENEFITS, key="t_benefit", label_visibility="collapsed")
            tsum("evb", f"{esel} 리뷰 요약", neg=False, benefit_type=esel)
        PP = D["agg_sido_period"]
        if PP is not None:
            with panel("최근 6개월 부정률 변화"):
                PP = PP.assign(chg_pp=PP.change * 100)
                vm = max(float(PP.chg_pp.abs().quantile(0.8)), 1)
                pins3 = PP.assign(label=[f"{SHORT.get(s, s)} {v:+.1f}" for s, v in zip(PP.sido, PP.chg_pp)], hot=PP.chg_pp > 0)
                fig = korea_map(PP, D["sido_geo"], "sido_code", "chg_pp", DIV, -vm, vm, 0,
                                ["sido", "chg_pp", "neg_rate_recent", "neg_rate_prev", "n_recent"],
                                "<b>%{customdata[0]}</b><br>변화 %{customdata[1]:.2f}%p<br>최근 6개월 %{customdata[2]:.1%} · "
                                "직전 6개월 %{customdata[3]:.1%}<br>최근 리뷰 %{customdata[4]:,}건<extra></extra>",
                                PP.n_recent < 100, None, 460, "%p")
                st.plotly_chart(fig, width="stretch", config=MAP_CFG)
                st.markdown(f'<p class="note">최근 6개월({PP.recent_from.iloc[0]}~{PP.recent_to.iloc[0]}) 부정률 − 직전 6개월. '
                            '주황 = 부정 증가, 하늘색 = 감소. 흐린 지역 = 최근 리뷰 100건 미만.</p>', unsafe_allow_html=True)

with st.expander("모델 정보"):
    st.markdown("**최종 모델: KoELECTRA** — 사람 라벨 395건에서 LR과 동점, 두 모델 판정이 갈린 리뷰 177건 짝비교에서 "
                "KoELECTRA 115 / LR 62 (McNemar p<0.001). 부정 = 모델이 부정으로 분류한 리뷰. 반응만 있는 리뷰(ㅇ, ㅎㅎ 등)는 제외.")
    if D["comp"] is not None:
        st.dataframe(D["comp"][["model", "accuracy", "neg_precision", "neg_recall", "neg_f1"]]
                     .rename(columns={"model": "모델", "accuracy": "정확도", "neg_precision": "부정 정밀도",
                                      "neg_recall": "부정 재현율", "neg_f1": "부정 F1"}), hide_index=True)
