"""Emotion Intelligence Dashboard — 병원 리뷰 감성 지도 (PBL 모듈 #2)

실행:  streamlit run dashboard/app.py      (PBL#2 폴더에서)
입력:  data/processed/*.parquet, *.geojson  (sentiment/07_score_and_aggregate.py 산출물)
       sentiment/out/results.json, error_analysis.json (모델 평가)
       data/processed/summaries_hospital.csv, summaries_region.csv (요약 담당 팀원 산출물, 있으면 표시)

도메인 대응: 음식점(매장) → 병원 / 지자체 → 시군구 / 브랜드 → 진료과
"""
import json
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
PROC = ROOT / "data" / "processed"
SOUT = ROOT / "sentiment" / "out"

st.set_page_config(page_title="Emotion Intelligence Dashboard — 병원 리뷰", layout="wide")

# ---------- 색 규칙 (dataviz 기준) ----------
# 진료과(범주): 고정 순서·고정 색 — 필터로 개수가 바뀌어도 색이 바뀌지 않음
DEPT_ORDER = ["치과", "내과", "정형외과", "이비인후과", "외과"]
DEPT_COLOR = {"치과": "#2a78d6", "내과": "#eb6834", "정형외과": "#1baf7a", "이비인후과": "#eda100", "외과": "#e87ba4"}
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
info = D["info"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("분석 리뷰 (한국어)", f"{info['n_reviews']:,}건")
c2.metric("병원 수", f"{len(D['agg_hospital']):,}곳")
c3.metric("전국 부정 리뷰 비율", pct(NAT))
c4.metric("감성 모델", {"koelectra": "KoELECTRA", "lr": "TF-IDF+LR"}[info["model"]])
st.caption("부정 = 선정 모델이 부정으로 분류한 리뷰. 지도 색은 전국 평균 대비 (파랑: 평균보다 긍정적, 빨강: 평균보다 부정적). "
           "※ 수집 데이터는 병원당 최근 최대 40건이라 과거 시점일수록 표본이 적습니다.")

tab_h, tab_r, tab_d, tab_m = st.tabs(["🏥 병원(매장) 수준", "🗺️ 지역(시군구) 수준", "📈 진료과(브랜드) 감정 흐름", "🧪 모델 평가"])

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
        span = max(float((agg[agg.n >= 100].neg - NAT).abs().quantile(0.95)), 0.005)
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
    res = json.loads((SOUT / "results.json").read_text(encoding="utf-8"))
    T = pd.DataFrame(res["results"])
    st.subheader("감성 분석 모델 비교 (동일 test셋)")
    dd = res["data"]
    st.caption(f"약한 라벨: review_ai_score ≤ 3.10 부정 / ≥ 4.50 긍정 · 중복 제거 후 {dd['after_dedup']:,}건 "
               f"(부정 {dd['label_counts_after_dedup']['neg(1)']:,}) · train/valid/test = 80/10/10 (seed 42) · "
               "임계값은 valid셋에서 Macro-F1 최대가 되도록 조정")
    tuned = T[T.model.str.contains("valid-tuned")].copy()
    tuned["모델"] = tuned.model.str.replace(r" \(valid-tuned thr\)", "", regex=True)
    long = tuned.melt(id_vars="모델", value_vars=["macro_f1", "neg_recall"], var_name="지표", value_name="값")
    long["지표"] = long["지표"].map({"macro_f1": "Macro-F1", "neg_recall": "부정 Recall"})
    fig = px.bar(long, y="모델", x="값", color="지표", barmode="group", orientation="h", text="값",
                 color_discrete_map={"Macro-F1": "#2a78d6", "부정 Recall": "#eb6834"})
    fig.update_traces(texttemplate="%{x:.3f}", textposition="outside")
    fig.update_layout(height=420, xaxis_range=[0, 1.08], margin=dict(l=0, r=0, t=10, b=0), yaxis_title="", bargap=0.25)
    st.plotly_chart(fig, width="stretch")
    show = T[["model", "threshold", "macro_f1", "neg_recall", "neg_precision", "neg_f1", "pos_recall", "neg_pr_auc"]]
    st.dataframe(show, hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.4f") for c in show.columns[2:]})
    ea_path = SOUT / "error_analysis_koelectra.json"
    if not ea_path.exists():
        ea_path = SOUT / "error_analysis.json"
    if ea_path.exists():
        ea = json.loads(ea_path.read_text(encoding="utf-8"))
        st.subheader(f"오류·편향 분석 ({ea.get('model', 'TF-IDF+LR')}, test)")
        if "only_lr_wrong" in ea:
            st.caption(f"오분류: 부정→긍정(FN) {ea['FN(부정→긍정 오분류)']}건, 긍정→부정(FP) {ea['FP(긍정→부정 오분류)']}건 · "
                       f"TF-IDF+LR만 틀림 {ea['only_lr_wrong']}건 / KoELECTRA만 틀림 {ea['only_koelectra_wrong']}건 / 둘 다 틀림 {ea['both_wrong']}건. "
                       "오분류 예시 다수는 약한 라벨(AI 점수) 자체가 틀린 경우라 수작업 검수셋으로 재확인 필요.")
        a, b, c = st.columns(3)
        a.dataframe(pd.DataFrame(ea["by_department"]), hide_index=True)
        b.dataframe(pd.DataFrame(ea["by_length"]), hide_index=True)
        c.dataframe(pd.DataFrame(ea["by_sido"]).head(8), hide_index=True)
        x, y = st.columns(2)
        x.markdown("**놓친 부정 (FN) 예시**"); x.dataframe(pd.DataFrame(ea["FN_examples"])[["review_ai_score", "prob_neg", "review_text"]], hide_index=True)
        y.markdown("**잘못 잡은 부정 (FP) 예시**"); y.dataframe(pd.DataFrame(ea["FP_examples"])[["review_ai_score", "prob_neg", "review_text"]], hide_index=True)
