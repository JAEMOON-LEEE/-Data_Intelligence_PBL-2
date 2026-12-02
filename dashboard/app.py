"""Emotion Intelligence Dashboard — 병원 리뷰 감성 지도 (PBL 모듈 #2)

실행:  streamlit run dashboard/app.py      (PBL#2 폴더에서)
입력:  data/processed/*.parquet, *.geojson  (sentiment/04_score_and_aggregate.py 산출물)
       sentiment/out/final_comparison_*.csv, bias_by_*.csv (모델 평가, sentiment_comparison.ipynb 산출물)
       data/processed/summaries_hospital.csv, summaries_region.csv (요약 담당 팀원 산출물, 있으면 표시)

도메인 대응: 음식점(매장) → 병원 / 지자체 → 시군구 / 브랜드 → 진료과(성형외과 주제에서는 시술)
"""
import json
import os
import sys
from pathlib import Path

import branca.colormap as cm
import folium
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parent.parent
BASE = Path(os.environ.get("PBL_BASE") or ROOT)  # 더미 리허설이면 그 폴더의 집계를 읽는다
PROC = BASE / "data" / "processed"
SOUT = ROOT / "sentiment" / "out"
sys.path.insert(0, str(ROOT / "sentiment"))
from procedures import PROCEDURE_COLOR, PROCEDURES, top_procedure  # noqa: E402

st.set_page_config(page_title="Emotion Intelligence Dashboard — 병원 리뷰", layout="wide")

# ---------- 색 규칙 (dataviz 기준) ----------
# 진료과(범주): 고정 순서·고정 색 — 필터로 개수가 바뀌어도 색이 바뀌지 않음
DEPT_COLOR = {"치과": "#2a78d6", "내과": "#eb6834", "정형외과": "#1baf7a", "이비인후과": "#eda100", "외과": "#e87ba4",
              "성형외과": "#6250d6"}
# 시도 지도 라벨 위치 보정 (중심점이 다른 시도와 겹치는 곳): 경기·인천·충남
SIDO_LABEL_POS = {"31": (37.12, 127.55), "23": (37.62, 126.35), "34": (36.5, 126.7)}
# 특화도(크기): 한 색상 연→진
SEQ_BLUE = [[0.0, "#f3f8fe"], [0.35, "#b6d5f8"], [0.65, "#519ced"], [1.0, "#0e3d7e"]]
# 부정률(극성: 전국 평균보다 좋음/나쁨): 파랑 ↔ 회색(전국 평균) ↔ 빨강
DIVERGING = [[0.0, "#1c5cab"], [0.25, "#86b6ef"], [0.5, "#f0efec"], [0.75, "#ec8f8e"], [1.0, "#b42a2a"]]
NO_DATA = "#d9d8d4"
pct = lambda x: f"{x * 100:.1f}%"


# ---------- 데이터 ----------
@st.cache_data
def load():
    d = {n: pd.read_parquet(PROC / f"{n}.parquet") for n in
         ["agg_hospital", "agg_region", "agg_region_total", "agg_dept_month", "agg_sido_dept", "events_month", "dept_keywords", "agg_hospital_month"]}
    d["sgg_geo"] = json.loads((PROC / "sgg_simplified.geojson").read_text(encoding="utf-8"))
    d["sido_geo"] = json.loads((PROC / "sido_simplified.geojson").read_text(encoding="utf-8"))
    d["info"] = json.loads((PROC / "scoring_info.json").read_text(encoding="utf-8"))
    # 시술 특화 집계 (성형외과 주제). 없으면 시술 탭에 안내만 표시
    for n in ["agg_sido_proc", "agg_sgg_proc", "agg_proc_month", "proc_keywords"]:
        d[n] = pd.read_parquet(PROC / f"{n}.parquet") if (PROC / f"{n}.parquet").exists() else None
    d["proc_info"] = json.loads((PROC / "proc_info.json").read_text(encoding="utf-8")) if (PROC / "proc_info.json").exists() else None
    for name, key in [("summaries_hospital", "hospital_id"), ("summaries_region", "sgg_code")]:
        p = PROC / f"{name}.csv"
        d[name] = pd.read_csv(p, dtype={key: str}).set_index(key)["summary"] if p.exists() else None
    return d


@st.cache_data
def centroids(_geo):
    out = {}
    for f in _geo["features"]:
        g = f["geometry"]
        rings = [g["coordinates"][0]] if g["type"] == "Polygon" else [max(g["coordinates"], key=lambda p: len(p[0]))[0]]
        xy = np.array(rings[0])
        out[f["id"]] = (float(xy[:, 1].mean()), float(xy[:, 0].mean()))
    return out


D = load()
# 진료과 목록은 데이터에서 읽는다 (성형외과만 있어도 동작). 아는 진료과는 고정 순서·고정 색
_depts = D["agg_hospital"].department.dropna().value_counts().index.tolist()
DEPT_ORDER = [d for d in DEPT_COLOR if d in _depts] + [d for d in _depts if d not in DEPT_COLOR]
for _d in DEPT_ORDER:
    DEPT_COLOR.setdefault(_d, "#8a8984")
NAT = float((D["agg_region_total"].neg_rate * D["agg_region_total"].n).sum() / D["agg_region_total"].n.sum())


def key_summary(name, neg_rate, kw):
    """요약 모델 결과가 없을 때 쓰는 키워드 기반 핵심 요약 문장."""
    diff = (neg_rate - NAT) * 100
    trend = "높음" if diff > 0.5 else ("낮음" if diff < -0.5 else "비슷")
    kws = [k for k in kw.split(", ") if k][:3]
    tail = f" — {', '.join(repr(k) for k in kws)} 언급 다수" if kws else ""
    return f"{name}: 부정률 {pct(neg_rate)} (전국 대비 {diff:+.1f}%p, {trend}){tail}"


def choropleth(df, geo, loc_col, value_col, hover_name, hover_data, height=560, mid=None):
    """부정률 지도. mid(기본=전국 평균)를 회색 가운데로 두는 파랑↔빨강 발산형 색."""
    mid = NAT if mid is None else mid
    vmax = max(float((df[value_col] - mid).abs().quantile(0.95)), 0.005)  # 극단값(소표본)에 색 범위가 끌려가지 않게 95% 분위
    fig = px.choropleth(df, geojson=geo, locations=loc_col, color=value_col, hover_name=hover_name,
                        hover_data=hover_data, color_continuous_scale=DIVERGING,
                        range_color=(mid - vmax, mid + vmax), color_continuous_midpoint=mid)
    # 울릉도·독도까지 맞추면 본토가 작아지므로 본토+제주 범위로 고정 (울릉군은 확대/이동으로 확인)
    fig.update_geos(visible=False, bgcolor="rgba(0,0,0,0)", projection_type="mercator",
                    lonaxis_range=[125.9, 129.7], lataxis_range=[33.1, 38.65])
    fig.update_traces(marker_line_width=0.4, marker_line_color="#ffffff")
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      coloraxis_colorbar=dict(title="부정률", tickformat=".0%", len=0.6))
    return fig


# ---------- 헤더 ----------
st.title("Emotion Intelligence Dashboard — 병원 리뷰 감성 지도")
if (BASE / "DUMMY_DATA").exists():
    st.warning("더미 데이터로 실행 중입니다. 화면의 수치는 실제 리뷰가 아니며 해석하면 안 됩니다.", icon="⚠️")
info = D["info"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("분석 리뷰 (한국어)", f"{info['n_reviews']:,}건")
c2.metric("병원 수", f"{len(D['agg_hospital']):,}곳")
c3.metric("전국 부정 리뷰 비율", pct(NAT))
c4.metric("감성 모델", {"koelectra": "KoELECTRA", "lr": "TF-IDF+LR"}[info["model"]])
st.caption("부정 = 선정 모델이 부정으로 분류한 리뷰. 지도 색은 전국 평균 대비 (파랑: 평균보다 긍정적, 빨강: 평균보다 부정적). "
           "※ 수집 데이터는 병원당 최근 최대 40건이라 과거 시점일수록 표본이 적습니다.")

tab_p, tab_h, tab_r, tab_d, tab_m = st.tabs(["💉 지역별 시술 특화", "🏥 병원(매장) 수준", "🗺️ 지역(시군구) 수준",
                                             "📈 진료과(브랜드) 감정 흐름", "🧪 모델 평가"])

# =====================================================================
# 0) 지역별 시술 특화 (성형외과)
# =====================================================================
with tab_p:
    if D["agg_sido_proc"] is None:
        st.info("시술 특화 집계가 없습니다. `sentiment/04_score_and_aggregate.py`를 다시 실행하면 생성됩니다.")
    else:
        PI = D["proc_info"]
        c1, c2, c3 = st.columns([1, 2.2, 1])
        level = c1.radio("지역 단위", ["시도", "시군구"], horizontal=True, key="p_level")
        psel = c2.multiselect("시술 (지역 대표 시술 후보)", PROCEDURES, default=PROCEDURES, key="p_sel")
        n_full = c3.number_input("이 건수 이상이면 가장 진하게", 50, 5000, 1000 if level == "시도" else 200, step=50, key=f"p_full_{level}",
                                 help="지역의 시술 언급 리뷰 수가 적을수록 연하게 칠합니다. 제외하는 지역은 없습니다.")
        if level == "시도":
            S, keys, geo_p, name_of = D["agg_sido_proc"], ["sido_code", "sido"], D["sido_geo"], lambda d: d.sido
        else:
            S, keys, geo_p, name_of = D["agg_sgg_proc"], ["sgg_code", "sgg", "sido"], D["sgg_geo"], lambda d: d.sido + " " + d.sgg
        code = keys[0]
        st.caption(f"시술이 태깅된 리뷰 {PI['n_tagged']:,}건 (전체의 {pct(PI['tagged_rate'])}) 기준. "
                   "특화도 = 그 지역의 시술 언급 비중 ÷ 전국의 시술 언급 비중 (1보다 크면 전국 평균보다 많이 언급). "
                   "리뷰로 알 수 있는 것은 언급량과 만족도이며 의료 실력 자체가 아닙니다.")
        if not psel:
            st.info("시술을 하나 이상 선택하세요.")
        else:
            T = top_procedure(S, keys, psel).copy()
            T["이름"] = name_of(T)
            # 진하기: 시술 언급 리뷰 수(제곱근 비례) — 표본이 적은 지역은 연하게, 그래도 색은 보이게 최소 0.15
            T["alpha"] = np.clip(np.sqrt(T.n_tagged / n_full), 0.15, 1.0)
            left, right = st.columns([1.15, 1])
            with left:
                st.subheader(f"{level}별 대표 시술 (특화도 1위)")
                fig = go.Figure()
                for pname in PROCEDURES:  # 시술마다 고정 색, 진하기는 표본 수
                    t = T[T.procedure == pname]
                    if pname not in psel or t.empty:
                        continue
                    col = PROCEDURE_COLOR[pname]
                    fig.add_trace(go.Choropleth(
                        geojson=geo_p, locations=t[code], z=t.alpha, zmin=0, zmax=1, colorscale=[[0, "#ffffff"], [1, col]],
                        showscale=False, name=pname, showlegend=True, marker_line_width=0.5, marker_line_color="#ffffff",
                        customdata=np.stack([t["이름"], t.procedure, t.spec, t.n, t.n_tagged, t.neg_rate], axis=-1),
                        hovertemplate="<b>%{customdata[0]}</b><br>대표 시술: %{customdata[1]} (특화도 %{customdata[2]:.2f})<br>"
                                      "그 시술 리뷰 %{customdata[3]:,}건 / 시술 언급 리뷰 %{customdata[4]:,}건<br>"
                                      "부정률 %{customdata[5]:.1%}<extra></extra>"))
                if level == "시도":  # 색만으로 구분하지 않도록 시술명을 지도에 직접 표기
                    cen = {**centroids(geo_p), **SIDO_LABEL_POS}
                    lab = T[T[code].isin(cen)]
                    fig.add_trace(go.Scattergeo(lon=[cen[c][1] for c in lab[code]], lat=[cen[c][0] for c in lab[code]],
                                                text=lab.procedure, mode="text", textfont=dict(size=11, color="#0b0b0b"),
                                                hoverinfo="skip", showlegend=False))
                fig.update_geos(visible=False, bgcolor="rgba(0,0,0,0)", projection_type="mercator",
                                lonaxis_range=[125.9, 129.7], lataxis_range=[33.1, 38.65])
                fig.update_layout(height=600, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)",
                                  legend=dict(title="대표 시술", orientation="h", y=-0.02))
                st.plotly_chart(fig, width="stretch")
                st.caption(f"색 = 특화도 1위 시술, 진하기 = 그 지역의 시술 언급 리뷰 수 ({n_full:,}건 이상이면 가장 진함). "
                           "연한 지역은 리뷰 수가 적어 참고용입니다. 흰색 = 시술 언급 리뷰 없음.")
            with right:
                st.subheader("시도 × 시술")
                metric = st.radio("값", ["특화도", "부정률 (시술 평균 대비)"], horizontal=True, key="p_metric")
                SS = D["agg_sido_proc"]
                SS = SS[SS.procedure.isin(psel)]
                order = SS.groupby("sido").n_tagged.first().sort_values(ascending=False).index
                cols = [x for x in PROCEDURES if x in psel]
                spec = SS.pivot_table(index="sido", columns="procedure", values="spec").reindex(index=order, columns=cols)
                nn = SS.pivot_table(index="sido", columns="procedure", values="n").reindex(index=order, columns=cols).fillna(0)
                neg = SS.pivot_table(index="sido", columns="procedure", values="neg_rate").reindex(index=order, columns=cols)
                ylab = [f"{s} ({int(SS[SS.sido == s].n_tagged.iloc[0]):,})" for s in order]
                if metric == "특화도":
                    z = np.log2(spec)  # 2배와 1/2배가 같은 거리로 보이도록 log
                    fig = go.Figure(go.Heatmap(z=z.values, x=cols, y=ylab, colorscale=SEQ_BLUE, zmin=-1, zmax=1.2, xgap=2, ygap=2,
                                               text=spec.round(2).astype(str).replace("nan", "").values, texttemplate="%{text}",
                                               customdata=nn.values, colorbar=dict(title="특화도", tickvals=[-1, 0, 1], ticktext=["0.5", "1", "2"]),
                                               hovertemplate="%{y} · %{x}<br>특화도 %{text}<br>리뷰 %{customdata:,.0f}건<extra></extra>"))
                else:
                    dev = neg - (SS.groupby("procedure").apply(lambda g: np.average(g.neg_rate, weights=g.n), include_groups=False)).reindex(cols)
                    vmax = max(float(np.nanquantile(np.abs(dev.values), 0.95)), 0.01)
                    fig = go.Figure(go.Heatmap(z=dev.values, x=cols, y=ylab, colorscale=DIVERGING, zmid=0, zmin=-vmax, zmax=vmax, xgap=2, ygap=2,
                                               customdata=np.stack([neg.values, nn.values], axis=-1), colorbar=dict(title="평균 대비", tickformat="+.0%"),
                                               hovertemplate="%{y} · %{x}<br>부정률 %{customdata[0]:.1%} (시술 평균 대비 %{z:+.1%})<br>"
                                                             "리뷰 %{customdata[1]:,.0f}건<extra></extra>"))
                fig.update_layout(height=600, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="rgba(0,0,0,0)",
                                  yaxis=dict(autorange="reversed"), xaxis=dict(side="top"))
                st.plotly_chart(fig, width="stretch")
                st.caption("시도 이름 옆 괄호 = 시술 언급 리뷰 수. 빈 칸 = 그 시술 리뷰 0건(데이터 없음).")

            st.subheader("지역별 한 줄 요약")
            view = T.sort_values("n_tagged", ascending=False)[["이름", "procedure", "spec", "n", "n_tagged", "share", "share_nat", "neg_rate"]]
            st.dataframe(view.rename(columns={"이름": "지역", "procedure": "대표 시술", "spec": "특화도", "n": "그 시술 리뷰 수",
                                              "n_tagged": "시술 언급 리뷰 수", "share": "지역 내 비중", "share_nat": "전국 비중",
                                              "neg_rate": "그 시술 부정률"}),
                         hide_index=True, height=320,
                         column_config={"특화도": st.column_config.NumberColumn(format="%.2f"),
                                        "지역 내 비중": st.column_config.NumberColumn(format="percent"),
                                        "전국 비중": st.column_config.NumberColumn(format="percent"),
                                        "그 시술 부정률": st.column_config.NumberColumn(format="percent")})

            st.subheader("지역 상세")
            names = sorted(name_of(S).unique())
            pick_r = st.selectbox("지역", names, index=names.index("서울특별시") if "서울특별시" in names else 0, key="p_pick")
            one = S[(name_of(S) == pick_r) & S.procedure.isin(psel)].set_index("procedure").reindex([x for x in PROCEDURES if x in psel]).dropna(subset=["n"])
            a, b = st.columns(2)
            fig = go.Figure(go.Bar(x=one.spec, y=one.index, orientation="h", marker_color=[PROCEDURE_COLOR[x] for x in one.index],
                                   text=[f"{s:.2f} ({int(n):,}건)" for s, n in zip(one.spec, one.n)], textposition="outside",
                                   textfont=dict(color="#0b0b0b"), hovertemplate="%{y}: 특화도 %{x:.2f}<extra></extra>"))
            fig.add_vline(x=1, line_dash="dot", line_color="#8a8984", annotation_text="전국 평균", annotation_position="top")
            fig.update_layout(height=340, margin=dict(l=0, r=40, t=30, b=0), xaxis_title="특화도", yaxis=dict(autorange="reversed"),
                              xaxis_range=[0, max(1.5, float(one.spec.max()) * 1.3)], plot_bgcolor="rgba(0,0,0,0)", bargap=0.35)
            a.plotly_chart(fig, width="stretch")
            fig = go.Figure(go.Bar(x=one.neg_rate, y=one.index, orientation="h", marker_color="#8a8984",
                                   text=[pct(v) for v in one.neg_rate], textposition="outside", textfont=dict(color="#0b0b0b"),
                                   hovertemplate="%{y}: 부정률 %{x:.1%}<extra></extra>"))
            fig.add_vline(x=PI["neg_rate_tagged"], line_dash="dot", line_color="#8a8984", annotation_text="전국 평균", annotation_position="top")
            fig.update_layout(height=340, margin=dict(l=0, r=40, t=30, b=0), xaxis_title="부정률", xaxis_tickformat=".0%",
                              yaxis=dict(autorange="reversed"), xaxis_range=[0, max(0.1, float(one.neg_rate.max()) * 1.4)],
                              plot_bgcolor="rgba(0,0,0,0)", bargap=0.35)
            b.plotly_chart(fig, width="stretch")

            st.subheader("시술별 감정 흐름과 호감·불만 표현")
            PM = D["agg_proc_month"]
            pm = PM[PM.procedure.isin(psel) & (PM.month >= "2024-01") & (PM.n >= 30)]
            fig = go.Figure()
            for pname in [x for x in PROCEDURES if x in psel]:
                x = pm[pm.procedure == pname]
                fig.add_trace(go.Scatter(x=x.month, y=x.neg_rate, name=pname, mode="lines", line=dict(color=PROCEDURE_COLOR[pname], width=2),
                                         customdata=x.n, hovertemplate=f"{pname}: %{{y:.1%}} (리뷰 %{{customdata:,}}건)<extra></extra>"))
            fig.update_layout(height=340, hovermode="x unified", margin=dict(l=0, r=0, t=10, b=0), yaxis_tickformat=".0%",
                              yaxis_title="부정 비율", yaxis_gridcolor="#ecebe8", plot_bgcolor="rgba(0,0,0,0)",
                              legend=dict(orientation="h", y=1.12))
            st.plotly_chart(fig, width="stretch")
            st.caption("월 리뷰 30건 미만 구간은 선에서 제외.")
            PK = D["proc_keywords"]
            st.dataframe(PK[PK.procedure.isin(psel)].rename(columns={"procedure": "시술", "pos_keywords": "특징적 호감 표현",
                                                                     "distinct_neg_keywords": "특징적 불만 표현"})[["시술", "특징적 호감 표현", "특징적 불만 표현"]],
                         hide_index=True)

# =====================================================================
# 1) 병원 수준
# =====================================================================
with tab_h:
    H = D["agg_hospital"]
    f1, f2, f3, f4 = st.columns([1, 1, 1, 1])
    sido = f1.selectbox("시도", ["전체"] + sorted(H.sido.dropna().unique()), key="h_sido")
    sgg_opts = sorted(H[H.sido == sido].sgg.dropna().unique()) if sido != "전체" else []
    sgg = f2.selectbox("시군구", ["전체"] + sgg_opts, key="h_sgg")
    depts = f3.multiselect("진료과", DEPT_ORDER, default=DEPT_ORDER, key="h_dept")
    min_n = f4.slider("최소 리뷰 수", 1, 40, 20, key="h_min")
    h = H[H.department.isin(depts) & (H.n_reviews >= min_n)]
    if sido != "전체":
        h = h[h.sido == sido]
    if sgg != "전체":
        h = h[h.sgg == sgg]

    left, right = st.columns([1.1, 1])
    with left:
        st.subheader(f"병원 목록 ({len(h):,}곳)")
        order = st.radio("정렬", ["부정률 높은 순", "감성 점수 높은 순"], horizontal=True, key="h_order")
        hs = h.sort_values("neg_rate", ascending=False) if order.startswith("부정") else h.sort_values("sent_score", ascending=False)
        view = hs[["hospital_name", "department", "sido", "sgg", "n_reviews", "neg_rate", "sent_score", "neg_keywords", "pos_keywords"]]
        st.dataframe(view.rename(columns={"hospital_name": "병원", "department": "진료과", "sido": "시도", "sgg": "시군구",
                                          "n_reviews": "리뷰 수", "neg_rate": "부정률", "sent_score": "감성 점수(0~1)",
                                          "neg_keywords": "주요 불만", "pos_keywords": "주요 호감"}),
                     hide_index=True, height=420,
                     column_config={"부정률": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                                    "감성 점수(0~1)": st.column_config.NumberColumn(format="%.2f")})
    with right:
        st.subheader("시군구별 병원 감성 (마커)")
        st.caption("원 크기 = 리뷰 수, 색 = 부정률(전국 대비). 클릭하면 부정률 상위 병원이 보입니다. "
                   "병원 단위 좌표는 주소→좌표 변환(카카오 로컬 API 등)이 필요해 시군구 중심점에 표시합니다.")
        cen = centroids(D["sgg_geo"])
        hh = H[H.department.isin(depts) & (H.n_reviews >= min_n)]
        agg = hh.groupby(["sgg_code", "sgg", "sido"]).agg(n=("n_reviews", "sum"), neg=("neg_rate", lambda s: np.average(s, weights=hh.loc[s.index, "n_reviews"])),
                                                         k=("hospital_id", "size")).reset_index()
        m = folium.Map(location=[36.3, 127.8], zoom_start=7, tiles="OpenStreetMap")
        span = max(float(np.nan_to_num((agg[agg.n >= 100].neg - NAT).abs().quantile(0.95))), 0.005)
        cmap = cm.LinearColormap([c for _, c in DIVERGING], index=[NAT - span, NAT - span / 2, NAT, NAT + span / 2, NAT + span],
                                 vmin=NAT - span, vmax=NAT + span, caption="부정률 (가운데 = 전국 평균)")
        col = lambda v: cmap(min(max(v, NAT - span), NAT + span))
        cmap.add_to(m)
        worst_by = {k: g for k, g in hh.sort_values("neg_rate", ascending=False).groupby("sgg_code").head(3).groupby("sgg_code")}
        for r in agg.itertuples():
            if r.sgg_code not in cen:
                continue
            worst = worst_by[r.sgg_code]
            pop = f"<b>{r.sido} {r.sgg}</b><br>병원 {r.k}곳 · 리뷰 {r.n:,}건<br>부정률 {pct(r.neg)}<br><br>부정률 상위:<br>" + \
                  "<br>".join(f"· {w.hospital_name} ({pct(w.neg_rate)}) {w.neg_keywords}" for w in worst.itertuples())
            focus = (sgg != "전체" and r.sgg == sgg and r.sido == sido)
            folium.CircleMarker(cen[r.sgg_code], radius=float(3 + np.sqrt(r.n) / 12), color="#ffffff" if not focus else "#0b0b0b",
                                weight=1 if not focus else 3, fill=True, fill_color=col(r.neg), fill_opacity=0.9,
                                tooltip=f"{r.sido} {r.sgg}: 부정률 {pct(r.neg)}", popup=folium.Popup(pop, max_width=320)).add_to(m)
        st_folium(m, height=470, width="stretch", returned_objects=[])

    st.divider()
    st.subheader("병원 상세")
    if len(hs):
        names = dict(zip(hs.hospital_id, hs.hospital_name + " · " + hs.sgg.fillna("") + " · " + hs.department))
        pick = st.selectbox("병원 선택 (목록 상위 500곳)", hs.hospital_id.head(500), format_func=names.get, key="h_pick")
        row = H.set_index("hospital_id").loc[pick]
        a, b, c = st.columns(3)
        a.metric("리뷰 수", int(row.n_reviews)); b.metric("부정률", pct(row.neg_rate), f"{(row.neg_rate - NAT) * 100:+.1f}%p vs 전국", delta_color="inverse")
        c.metric("감성 점수", f"{row.sent_score:.2f}")
        summ = D["summaries_hospital"]
        if summ is not None and pick in summ.index:
            st.info(f"**요약문** · {summ.loc[pick]}")
        else:
            st.info(f"**키워드 기반 요약** · 불만: {row.neg_keywords or '—'} / 호감: {row.pos_keywords or '—'}  \n"
                    "(문서 요약 모델 결과 `data/processed/summaries_hospital.csv`가 있으면 여기에 표시됩니다)")
        HM = D["agg_hospital_month"]
        hm = HM[HM.hospital_id == pick]
        if len(hm) > 1:
            fig = px.bar(hm, x="month", y="n", color=hm.neg.gt(0).map({True: "부정 포함", False: "부정 없음"}),
                         color_discrete_map={"부정 포함": "#e34948", "부정 없음": "#2a78d6"},
                         labels={"month": "월", "n": "리뷰 수", "color": ""}, hover_data={"neg": ":.0%"})
            fig.update_layout(height=260, margin=dict(l=0, r=0, t=10, b=0), bargap=0.15)
            st.plotly_chart(fig, width="stretch")

# =====================================================================
# 2) 지역(시군구) 수준
# =====================================================================
with tab_r:
    R, RT = D["agg_region"], D["agg_region_total"]
    quarters = sorted(q for q in R.quarter.unique() if q >= "2021Q1")
    c1, c2 = st.columns([3, 1])
    period = c1.select_slider("기간 (분기) — 슬라이더로 시간에 따른 변화 보기", ["전체 기간"] + quarters, value="전체 기간", key="r_q")
    min_rn = c2.number_input("최소 리뷰 수 (미만은 회색)", 10, 2000, 100, step=10, key="r_min")
    data = RT.copy() if period == "전체 기간" else R[R.quarter == period].copy()
    data["표시값"] = np.where(data.n >= min_rn, data.neg_rate, np.nan)
    data["부정률"] = data.neg_rate.map(pct)
    data["이름"] = data.sido + " " + data.sgg
    left, right = st.columns([1.3, 1])
    with left:
        fig = choropleth(data.dropna(subset=["표시값"]), D["sgg_geo"], "sgg_code", "표시값", "이름",
                         {"부정률": True, "n": ":,", "표시값": False, "sgg_code": False})
        # 표본 부족 지역은 회색으로 깔기
        if data["표시값"].isna().any():
          fig.add_trace(go.Choropleth(geojson=D["sgg_geo"], locations=data[data["표시값"].isna()].sgg_code,
                                    z=np.zeros(int(data["표시값"].isna().sum())), colorscale=[[0, NO_DATA], [1, NO_DATA]],
                                    showscale=False, marker_line_width=0.4, marker_line_color="#ffffff",
                                    hovertext=data[data["표시값"].isna()].이름 + " (표본 부족)", hoverinfo="text"))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("핵심 불만 요약 (Key Summary)")
        top = RT[RT.n >= max(min_rn, 300)].sort_values("neg_rate", ascending=False).head(8)
        summ = D["summaries_region"]
        for r in top.itertuples():
            text = summ.loc[r.sgg_code] if summ is not None and r.sgg_code in summ.index else \
                key_summary(f"{r.sido} {r.sgg}", r.neg_rate, r.distinct_neg_keywords or r.neg_keywords)
            st.markdown(f"- {text}")
        st.caption("키워드는 전국 부정 리뷰 대비 그 지역에서 유독 많이 나온 불만 표현(lift)입니다.")
        st.subheader("가장 긍정적인 지역")
        bot = RT[RT.n >= max(min_rn, 300)].sort_values("neg_rate").head(5)
        st.dataframe(bot[["sido", "sgg", "n", "neg_rate"]].rename(columns={"sido": "시도", "sgg": "시군구", "n": "리뷰 수", "neg_rate": "부정률"}),
                     hide_index=True, column_config={"부정률": st.column_config.NumberColumn(format="percent")})

    st.subheader("선택 지역의 분기별 추이")
    pick = st.multiselect("시군구 (최대 4곳)", sorted((RT.sido + " " + RT.sgg)), default=list((top.sido + " " + top.sgg).head(2)),
                          max_selections=4, key="r_pick")
    if pick:
        tr = R[(R.sido + " " + R.sgg).isin(pick) & (R.quarter >= "2021Q1")].assign(지역=lambda x: x.sido + " " + x.sgg)
        fig = px.line(tr, x="quarter", y="neg_rate", color="지역", markers=True, hover_data={"n": ":,"},
                      color_discrete_sequence=["#2a78d6", "#eb6834", "#1baf7a", "#eda100"],
                      labels={"quarter": "분기", "neg_rate": "부정률"})
        fig.add_hline(y=NAT, line_dash="dot", line_color="#8a8984", annotation_text="전국 평균", annotation_position="top left")
        fig.update_traces(line_width=2, marker_size=8)
        fig.update_layout(height=320, yaxis_tickformat=".0%", hovermode="x unified", margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")

# =====================================================================
# 3) 진료과(브랜드) 감정 흐름
# =====================================================================
with tab_d:
    DM, EV, SD, DK = D["agg_dept_month"], D["events_month"], D["agg_sido_dept"], D["dept_keywords"]
    c1, c2 = st.columns([2, 1])
    sel = c1.multiselect("진료과", DEPT_ORDER, default=DEPT_ORDER, key="d_sel")
    start = c2.selectbox("시작 시점", ["2021-01", "2022-01", "2023-01", "2024-01"], index=1, key="d_start")
    dm = DM[DM.department.isin(sel) & (DM.month >= start) & (DM.n >= 30)]
    ev = EV[EV.month >= start].pivot_table(index="month", columns="event_type", values="n", aggfunc="sum").fillna(0)

    st.subheader("Emotion Flow — 진료과별 월간 부정 리뷰 비율")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.06)
    for dname in DEPT_ORDER:
        if dname not in sel:
            continue
        x = dm[dm.department == dname]
        fig.add_trace(go.Scatter(x=x.month, y=x.neg_rate, name=dname, mode="lines", line=dict(color=DEPT_COLOR[dname], width=2),
                                 customdata=x.n, hovertemplate=f"{dname}: %{{y:.1%}} (리뷰 %{{customdata:,}}건)<extra></extra>"), 1, 1)
    ev_colors = {"할인": "#6250d6", "프로모션": "#008300", "기타": "#8a8984"}
    for t in ev.columns:
        fig.add_trace(go.Bar(x=ev.index, y=ev[t], name=f"이벤트: {t}", marker_color=ev_colors.get(t, "#8a8984"),
                             hovertemplate=f"{t} 언급 %{{y:.0f}}건<extra></extra>"), 2, 1)
    # 이벤트 언급이 많았던 달에 주석
    if len(ev):
        tot = ev.sum(axis=1)
        for mth in tot[tot >= tot.quantile(0.9)].index[:6]:
            fig.add_vline(x=mth, line_width=1, line_dash="dot", line_color="#b5b4ae", row=1, col=1)
    fig.update_yaxes(tickformat=".0%", title_text="부정 비율", row=1, col=1, gridcolor="#ecebe8")
    fig.update_yaxes(title_text="이벤트 언급", row=2, col=1, gridcolor="#ecebe8")
    fig.update_layout(height=520, hovermode="x unified", barmode="stack", margin=dict(l=0, r=40, t=10, b=0),
                      legend=dict(orientation="h", y=1.08, traceorder="normal"), plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")
    st.caption("점선 = 할인·프로모션 등 이벤트 언급이 많았던 달(상위 10%). 월 리뷰 30건 미만 구간은 제외.")

    st.subheader("진료과별 호감·불만 요약")
    cols = st.columns(len(sel) or 1)
    for col, dname in zip(cols, [d for d in DEPT_ORDER if d in sel]):
        r = DK.set_index("department").loc[dname]
        nr = float(np.average(SD[SD.department == dname].neg_rate, weights=SD[SD.department == dname].n))
        col.markdown(f"**{dname}** · 부정률 {pct(nr)}  \n👍 {r.pos_keywords}  \n👎 {r.distinct_neg_keywords}")

    st.subheader("지역별 감정 분포")
    l, r = st.columns([1, 1.2])
    with l:
        dsel = st.radio("진료과", DEPT_ORDER, horizontal=True, key="d_map")
        sd = SD[SD.department == dsel].copy(); sd["부정률"] = sd.neg_rate.map(pct)
        dmean = float(np.average(sd.neg_rate, weights=sd.n))
        st.caption(f"색 가운데(회색) = {dsel} 전국 평균 부정률 {pct(dmean)}")
        st.plotly_chart(choropleth(sd, D["sido_geo"], "sido_code", "neg_rate", "sido",
                                   {"부정률": True, "n": ":,", "neg_rate": False, "sido_code": False}, height=480, mid=dmean),
                        width="stretch")
    with r:
        piv = SD.pivot_table(index="sido", columns="department", values="neg_rate")[DEPT_ORDER]
        dev = piv - piv.mean()  # 진료과별 전국 평균 대비 (진료과 간 기본 부정률 차이를 제거)
        fig = px.imshow(dev, color_continuous_scale=DIVERGING, color_continuous_midpoint=0, aspect="auto",
                        labels=dict(color="평균 대비", x="진료과", y="시도"), text_auto=False)
        fig.update_traces(customdata=piv.values, hovertemplate="%{y} · %{x}<br>부정률 %{customdata:.1%}<br>진료과 평균 대비 %{z:+.1%}<extra></extra>")
        fig.update_layout(height=480, margin=dict(l=0, r=0, t=10, b=0), coloraxis_colorbar=dict(tickformat="+.0%"))
        st.plotly_chart(fig, width="stretch")
        best = dev.idxmin(axis=1)
        st.caption("각 칸 = 그 진료과의 전국 평균 대비 부정률 차이(파랑일수록 그 지역에서 상대적으로 호감). "
                   "지역별 상대 호감 1위: " + ", ".join(f"{s} {b}" for s, b in best.items()))

# =====================================================================
# 4) 모델 평가
# =====================================================================
with tab_m:
    # sentiment_comparison.ipynb 6-2·8번이 저장한 결과를 그대로 보여준다 (판정 기준 0.5 고정, 주 지표 부정 F1)
    files = {"사람 라벨 395건 (최종 정답, 실제 비율로 보정)": SOUT / "final_comparison_human.csv",
             "AI 점수 라벨 test": SOUT / "final_comparison_test.csv",
             "중복 포함 test (보조)": SOUT / "final_comparison_test_copies.csv"}
    if not any(f.exists() for f in files.values()):
        st.info("모델 비교 결과가 없습니다. `sentiment/sentiment_comparison.ipynb` 를 6번까지 실행하면 생성됩니다.")
    else:
        st.subheader("감성 분석 모델 비교 (동일 test셋, 판정 기준 0.5)")
        fm = SOUT / "final_model.json"
        if fm.exists():
            st.caption("최종 모델: **" + json.loads(fm.read_text(encoding="utf-8"))["name"] + "** "
                       "(사람 라벨 부정 F1 1위, 1위와 차이가 오차 범위 안이면 더 단순한 모델 선정)")
        label_map = {"model": "모델", "accuracy": "정확도", "neg_precision": "부정 정밀도", "neg_recall": "부정 재현율",
                     "neg_f1": "부정 F1", "macro_f1": "Macro-F1(보조)", "neg_f1_95ci": "부정 F1 95% 구간"}
        for title, f in files.items():
            if f.exists():
                t = pd.read_csv(f).rename(columns=label_map)
                st.markdown(f"**{title}**")
                st.dataframe(t, hide_index=True,
                             column_config={c: st.column_config.NumberColumn(format="%.3f")
                                            for c in t.columns if c not in ("모델", "부정 F1 95% 구간")})
        st.subheader("편향 점검 — 집단별 부정 재현율 (AI 점수 라벨 test)")
        cols = st.columns(3)
        for c, (name, fname) in zip(cols, [("진료과", "bias_by_department.csv"), ("권역", "bias_by_region.csv"),
                                           ("리뷰 길이", "bias_by_length.csv")]):
            f = SOUT / fname
            if f.exists():
                b = pd.read_csv(f)
                c.markdown(f"**{name}**")
                c.dataframe(b.drop(columns=["부정 F1(참고)"], errors="ignore"), hide_index=True)
        st.caption("부정 비율이 집단마다 달라 정밀도·F1은 직접 비교하지 않는다. 성형외과는 test 부정이 약 70건이라 구간이 넓다.")
