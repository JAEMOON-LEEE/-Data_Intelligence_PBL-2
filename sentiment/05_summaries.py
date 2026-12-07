# 이전 대시보드 실험의 그룹별 리뷰 요약과 기간별 부정률을 생성한다.
"""[5단계] 이전 실험의 묶음별 리뷰 요약과 최근 6개월 부정률 집계를 생성한다.

현재 대시보드의 최종 요약 모델은 TextRank+MMR이다. 화면은 document_summary/combined_ko/results의 textrank_mmr_summary 열을 읽는다.
이 스크립트에서 생성하는 실험용 요약 묶음은 다음과 같다.
  - neg_region : 지역(시도·시군구) × 진료과(전체·성형외과·피부과)의 부정 리뷰 → 핵심 불만 요약 (감성 지도 탭)
  - pos_proc   : 진료과(성형외과·피부과) × 지역 × 시술의 긍정 리뷰 → 호감 요약 (지역 특화 탭)
  - hosp_proc  : 병원 × 시술 (순위 대상, 언급 10건 이상) 리뷰 → 병원 시술 요약 (부위별 병원 탭)
  - event      : 이벤트 종류별(할인·프로모션·기타) 부정 리뷰 → 이벤트 불만 요약 (추이·이벤트 탭)
  - neg_recent : 최근 6개월 부정 리뷰, 전국·시도 → 최근 불만 요약 (추이·이벤트 탭)
  - hospital   : document_summary/results/summary_ko.csv 의 병원별 수정 KoBART 요약 (감성 지도 탭 병원 목록)
추가로 추이 탭 지도용 시도별 '최근 6개월 vs 직전 6개월' 부정률(agg_sido_period)을 만든다.

--model kobart (이 실험 스크립트의 기본값)
  문서요약 팀 코드(document_summary/generate.py)의 FocusDecoder 를 그대로 호출한다. 병원 묶음(평균 40건)과
  입력 규모를 맞추려고, 지역 묶음은 TextRank 중요도가 높은 문장이 있는 리뷰 40건을 골라 넣는다.
  먼저 `python document_summary/summary.py prepare ko` 로 모델을 받아야 한다 (Hugging Face 접속 필요).
--model textrank (비교·대체용)
  document_summary/extract.py 의 centrality(TextRank)·canonical 을 그대로 쓰고 MMR(0.7·중요도 − 0.3·유사도)로 3문장.
두 방식 모두 결과의 사람 이름을 가리고, 요약에 사용한 모델을 model 열에 기록한다.

입력: ../preprocessed_ko.csv, data/processed/review_sentiment.parquet, sentiment/out/text_masked.parquet,
      document_summary/results/summary_ko.csv
출력: data/processed/summaries.parquet, data/processed/hospital_summary.parquet, data/processed/agg_sido_period.parquet
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("PBL_BASE") or HERE.parent)
CODE = HERE.parent
PROC = BASE / "data" / "processed"
sys.path.insert(0, str(CODE / "document_summary"))
from extract import canonical, centrality  # noqa: E402  (팀 문서요약 코드의 TextRank)

import procedures as pr  # noqa: E402
from mask_names import mask_text  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["kobart", "textrank"], default="kobart")
ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) - 1))
args = ap.parse_args()
MODEL_LABEL = {"kobart": "수정 KoBART", "textrank": "TextRank+MMR"}[args.model]

K = 3                  # 묶음당 요약 문장 수 (textrank)
KOBART_REVIEWS = 40    # KoBART 입력 리뷰 수 (병원 묶음 규모와 맞춤)
MIN_REVIEWS = 5        # 이보다 적으면 요약하지 않음
MAX_REVIEWS = 4000     # 큰 묶음은 최근 리뷰부터 이만큼만 사용 (속도)
MASKS = ("[개인정보]", "[건강정보]", "[이름]")

# ---------------------------------------------------------------- 데이터
rs = pd.read_parquet(PROC / "review_sentiment.parquet")
pre = pd.read_csv(BASE / "preprocessed_ko.csv", dtype=str, keep_default_na=False,
                  usecols=["review_id", "text_kind", "morphs_by_sentence", "content_tokens_by_sentence"])
_tr = BASE / "preprocessed_ko_translated.csv"   # 번역한 영어 리뷰도 함께 요약
if _tr.exists():
    pre = pd.concat([pre, pd.read_csv(_tr, dtype=str, keep_default_na=False, usecols=list(pre.columns))], ignore_index=True)
pre = pre[pre.text_kind == "ko_text"]
df = rs.merge(pre, on="review_id")
txt = pd.read_parquet(BASE / "sentiment" / "out" / "text_masked.parquet")[["review_id", "review_text"]]
df = df.merge(txt, on="review_id", how="left")
print("리뷰", len(df), "/ 감성 결과", len(rs))

months = sorted(df.month.dropna().unique())
recent_m, prev_m = months[-6:], months[-12:-6]
print("최근 6개월", pd.Timestamp(recent_m[0]).strftime("%Y-%m"), "~", pd.Timestamp(recent_m[-1]).strftime("%Y-%m"))


def sentences(row):
    """한 리뷰 → (표시 문장, 내용 토큰) 목록. 전처리 단계의 문장 분리·형태소 결과를 그대로 쓴다."""
    out = []
    for s, toks in zip(json.loads(row.morphs_by_sentence), json.loads(row.content_tokens_by_sentence)):
        t = " ".join(s["text"].split())
        if any(m in t for m in MASKS) or not (15 <= len(t) <= 110) or len(toks) < 3:
            continue
        t, _ = mask_text(t)
        if "[이름]" in t:
            continue
        out.append((t, toks))
    return out


# 문장 중요도와 중복 정도를 함께 고려해 원문 문장을 선택한다.
def textrank_mmr(group: pd.DataFrame, k=K):
    g = group.sort_values("date", ascending=False).head(MAX_REVIEWS)
    cand = [c for row in g.itertuples() for c in sentences(row)]
    if len(cand) < 2:
        return None
    keys = [canonical(t) for t, _ in cand]
    rel = centrality([w for _, w in cand])
    span = np.ptp(rel)
    reln = (rel - rel.min()) / span if span > 1e-12 else np.zeros_like(rel)
    vocab = {}
    r, c, v = [], [], []
    for i, (_, ws) in enumerate(cand):
        for w in ws:
            r.append(i); c.append(vocab.setdefault(w, len(vocab))); v.append(1.0)
    X = sparse.csr_matrix((v, (r, c)), shape=(len(cand), len(vocab)))
    norm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()); norm[norm == 0] = 1
    X = sparse.diags(1 / norm) @ X
    chosen, used = [], set()
    first = next(i for i in np.argsort(-np.round(rel, 13), kind="stable"))
    chosen.append(int(first)); used.add(keys[first])
    maxsim = np.zeros(len(cand))
    while len(chosen) < k:
        maxsim = np.maximum(maxsim, np.clip((X @ X[chosen[-1]].T).toarray().ravel(), 0, 1))
        score = 0.7 * reln - 0.3 * maxsim
        nxt = next((int(i) for i in np.argsort(-np.round(score, 12), kind="stable") if keys[i] not in used), None)
        if nxt is None:
            break
        chosen.append(nxt); used.add(keys[nxt])
    return "\n".join(cand[i][0] for i in chosen)


decoder = short_decoder = None
if args.model == "kobart":
    from generate import FocusDecoder, ShortEvidenceDecoder, prepare_review_models  # noqa: E402
    from score import make_scorer  # noqa: E402
    prepare_review_models("ko")          # 이미 받아둔 모델이면 검증만 한다
    _, ktok = make_scorer("ko")
    decoder = FocusDecoder("ko", args.threads, ktok)


# 선택한 원문 리뷰를 KoBART 입력으로 구성해 생성형 요약을 만든다.
def kobart(group: pd.DataFrame, key: str):
    """TextRank 중요도로 대표 리뷰 40건을 고른 뒤 팀의 KoBART FocusDecoder 로 요약."""
    global short_decoder
    g = group.sort_values("date", ascending=False).head(MAX_REVIEWS)
    if len(g) > KOBART_REVIEWS:
        cand = [(row.review_id, w) for row in g.itertuples() for _, w in sentences(row)]
        if len(cand) >= 2:
            rel = centrality([w for _, w in cand])
            best = pd.Series(rel).groupby([rid for rid, _ in cand]).max()
            g = g[g.review_id.isin(best.nlargest(KOBART_REVIEWS).index)]
        else:
            g = g.head(KOBART_REVIEWS)
    reviews = [(r.review_id, r.review_text) for r in g.sort_values("review_id").itertuples() if r.review_text]
    if len(reviews) < 2:
        return None
    try:
        out, *_ = decoder.focused_summary(key, reviews)
    except ValueError:
        if short_decoder is None:
            from generate import ShortEvidenceDecoder
            short_decoder = ShortEvidenceDecoder("ko", args.threads, ktok)
        try:
            out, *_ = short_decoder.focused_summary(key, reviews)
        except ValueError:
            return None
    return mask_text(out)[0]


rows = []


def add(kind, group, **key):
    if len(group) < MIN_REVIEWS:
        return
    s = kobart(group, f"{kind}:{key}") if args.model == "kobart" else textrank_mmr(group)
    if s:
        rows.append({"kind": kind, **key, "n_reviews": len(group), "summary": s, "model": MODEL_LABEL})
    if len(rows) % 50 == 0 and rows:
        print("  요약", len(rows), flush=True)


DEPTS = {"전체": df, "성형외과": df[df.department == "성형외과"], "피부과": df[df.department == "피부과"]}

# 1) 감성 지도 탭: 지역 × 진료과 핵심 불만 요약
for dept, d in DEPTS.items():
    neg = d[d.pred_neg == 1]
    for level, col in [("시도", "sido_code"), ("시군구", "sgg_code")]:
        for code, g in neg.groupby(col):
            add("neg_region", g, dept=dept, level=level, code=code, proc="")
print("neg_region", sum(r["kind"] == "neg_region" for r in rows))

# 2) 지역 특화 탭: 진료과 × 지역 × 시술 호감 요약 (긍정 리뷰) / 3) 부위별 병원 탭: 병원 × 시술 요약
PINFO = json.loads((PROC / "proc_info.json").read_text(encoding="utf-8"))
RANK = pd.read_parquet(PROC / "agg_hosp_proc.parquet")
for dept in ["성형외과", "피부과"]:
    elig = pr.eligible_procedures(PINFO[dept]["share_nat"])
    ps = df[df.department == dept].copy()
    ps["procs"] = ps.review_text.fillna("").map(pr.tag_procedures)
    long = ps[ps.procs.map(len) > 0].explode("procs").rename(columns={"procs": "procedure"})
    long = long[long.procedure.isin(elig)]
    lpos = long[long.pred_neg == 0]
    for level, col in [("시도", "sido_code"), ("시군구", "sgg_code")]:
        for (code, proc), g in lpos.groupby([col, "procedure"]):
            add("pos_proc", g, dept=dept, level=level, code=code, proc=proc)
    keep = set(zip(RANK[RANK.department == dept].hospital_id.astype(str), RANK[RANK.department == dept].procedure))
    for (hid, proc), g in long.groupby(["hospital_id", "procedure"]):
        if (str(hid), proc) in keep:
            add("hosp_proc", g, dept=dept, level="병원", code=str(hid), proc=proc)
print("pos_proc", sum(r["kind"] == "pos_proc" for r in rows), "| hosp_proc", sum(r["kind"] == "hosp_proc" for r in rows))

# 3) 추이·이벤트 탭: 최근 6개월 부정 리뷰 요약 (전국·시도)
rec = df[df.month.isin(recent_m) & (df.pred_neg == 1)]
add("neg_recent", rec, dept="전체", level="전국", code="00", proc="")
for code, g in rec.groupby("sido_code"):
    add("neg_recent", g, dept="전체", level="시도", code=code, proc="")
print("neg_recent", sum(r["kind"] == "neg_recent" for r in rows))

# 4) 추이·이벤트 탭: 이벤트 종류별 불만 요약 (이벤트를 언급한 부정 리뷰)
evn = df[df.event & (df.pred_neg == 1)]
for et, g in evn.groupby("event_type"):
    add("event", g, dept="전체", level="전국", code="00", proc=et)
print("event", sum(r["kind"] == "event" for r in rows))

pd.DataFrame(rows).to_parquet(PROC / "summaries.parquet", index=False)

# 4) 추이 탭 지도: 시도별 최근 6개월 vs 직전 6개월 부정률 (전체 리뷰 기준)
per = rs[rs.month.isin(recent_m + prev_m)].assign(period=lambda x: np.where(x.month.isin(recent_m), "recent", "prev"))
pp = per.groupby(["sido_code", "sido", "period"]).agg(n=("review_id", "size"), neg_rate=("pred_neg", "mean")).unstack("period")
pp.columns = [f"{a}_{b}" for a, b in pp.columns]
pp = pp.reset_index().fillna({"n_recent": 0, "n_prev": 0})
pp["change"] = pp.neg_rate_recent - pp.neg_rate_prev
pp["recent_from"] = pd.Timestamp(recent_m[0]).strftime("%Y-%m")
pp["recent_to"] = pd.Timestamp(recent_m[-1]).strftime("%Y-%m")
pp.to_parquet(PROC / "agg_sido_period.parquet", index=False)

# 5) 이전 병원별 요약 실험의 결과를 읽고 사람 이름을 가린다.
sk = BASE / "document_summary" / "results" / "summary_ko.csv"
if not sk.exists():
    sk = CODE / "document_summary" / "results" / "summary_ko.csv"
hs = pd.read_csv(sk, dtype=str, keep_default_na=False)
# 이전 병원별 실험에서 선정한 수정 KoBART 요약을 쓰고, 빈 경우 TextRank+MMR 요약으로 채운다.
use_kb = hs.review_kobart_summary.str.strip() != ""
hs["summary"] = hs.review_kobart_summary.where(use_kb, hs.textrank_mmr_summary).map(lambda t: mask_text(t)[0])
hs["model"] = np.where(use_kb, "수정 KoBART", "TextRank+MMR")
hs[["hospital_id", "hospital_name", "department", "input_review_count", "summary", "model"]].to_parquet(
    PROC / "hospital_summary.parquet", index=False)
print("hospital", len(hs), "| done")
