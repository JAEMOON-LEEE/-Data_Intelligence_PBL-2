"""[4단계] 최종 모델로 전체 리뷰 감성 점수 → 대시보드용 집계 테이블 생성."""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import geo
import procedures as pr
from features import ngrams

HERE = Path(__file__).resolve().parent
# PBL_BASE 환경변수로 데이터 폴더를 바꿀 수 있다 (기본: 저장소 루트).
BASE = Path(os.environ.get("PBL_BASE") or HERE.parent)
OUT = BASE / "sentiment" / "out"
PROC = BASE / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)
ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["lr", "koelectra", "kobert"], default=None,
                help="생략하면 out/final_model.json(비교 노트북 6-2의 선정 결과)을 따른다")
# 판정 기준: 부정 확률 0.5 이상이면 부정 (모델 비교 때와 같은 기준).
THR = 0.5
ap.add_argument("--reuse", action="store_true", help="이미 계산된 review_sentiment.parquet 의 확률을 재사용(집계만 다시)")
args = ap.parse_args()

# --model 을 주지 않으면 비교 노트북이 저장한 최종 모델을 따른다.
if args.model is None and not args.reuse:
    key = json.loads((OUT / "final_model.json").read_text(encoding="utf-8"))["final_model"]
    args.model = {"1_knu": "lr", "2_tfidf_lr": "lr", "3_koelectra": "koelectra", "4_kobert": "kobert"}[key]
    print("final_model.json →", args.model)
# ── 1. 입력 합치기: 메타데이터(raw) + 이벤트·글 종류(전처리본) + 마스킹 본문 + 토큰
meta = pd.read_csv(BASE / "raw.csv", dtype=str, keep_default_na=False,
                   usecols=["review_id", "review_ai_score", "review_date", "hospital_id",
                            "hospital_name", "department", "address"])
pre = pd.read_csv(BASE / "preprocessed_ko.csv", dtype=str, keep_default_na=False,
                  usecols=["review_id", "event_mentioned", "event_type", "text_kind"])
text = pd.read_parquet(OUT / "text_masked.parquet")[["review_id", "review_text"]]
tok = pd.read_parquet(OUT / "tokens.parquet")
df = tok.merge(meta, on="review_id").merge(pre, on="review_id").merge(text, on="review_id")
# 'ㅇ', 'ㅎㅎ' 처럼 반응만 있는 리뷰는 감성을 판단할 수 없어 집계에서 뺀다.
n_reaction = int(df.text_kind.eq("reaction_only").sum())
df = df[~df.text_kind.eq("reaction_only")].reset_index(drop=True)
print("rows", len(df), "| reaction_only 제외", n_reaction)

# ── 2. 리뷰별 부정 확률. LR 모델은 최종 모델이 아니어도 키워드 추출에 쓰므로 항상 읽는다.
lrm = joblib.load(OUT / "lr_model.joblib")
# (가) --reuse: 이전에 계산한 확률을 그대로 쓰고 집계만 다시 한다.
if args.reuse:
    prev = pd.read_parquet(PROC / "review_sentiment.parquet", columns=["review_id", "prob_neg"])
    df = df.merge(prev, on="review_id")
    args.model = json.loads((PROC / "scoring_info.json").read_text(encoding="utf-8"))["model"]
# (나) LR: CPU에서 바로 계산.
elif args.model == "lr":
    df["prob_neg"] = lrm["lr"].predict_proba(lrm["vec"].transform(df.tokens))[:, 1]
# (다) 큰 모델 + Colab에서 미리 계산한 전체 확률 파일이 있을 때: 그 파일을 쓴다 (GPU 불필요).
elif (OUT / f"{args.model}_all.parquet").exists():
    pre_p = pd.read_parquet(OUT / f"{args.model}_all.parquet")
    df = df.merge(pre_p, on="review_id", how="left")
    missing = int(df.prob_neg.isna().sum())
    assert missing == 0, f"{args.model}_all.parquet 에 없는 리뷰 {missing}건 → 01 실행 후 만든 text_masked.parquet 로 노트북을 다시 실행"
    print(f"{args.model}_all.parquet 의 확률 사용 ({len(pre_p):,}건)")
# (라) 큰 모델을 이 PC의 GPU로 직접 추론.
else:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    mdir = OUT / args.model
    m = AutoModelForSequenceClassification.from_pretrained(mdir).cuda().eval().half()
    if args.model == "koelectra":
        tk = AutoTokenizer.from_pretrained(mdir)
    else:
        # KoBERT는 전용 SentencePiece 사전을 써서 토크나이저를 직접 구성한다.
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=str(mdir / "spiece.model"))
        CLS, SEP, PAD = sp.piece_to_id("[CLS]"), sp.piece_to_id("[SEP]"), sp.piece_to_id("[PAD]")

        def tk(texts, max_length=128, **_):
            ids = [[CLS] + sp.encode(" ".join(str(t).split()))[:max_length - 2] + [SEP] for t in texts]
            L = max(map(len, ids))
            x = torch.full((len(ids), L), PAD, dtype=torch.long)
            att = torch.zeros((len(ids), L), dtype=torch.long)
            for i, r in enumerate(ids):
                x[i, :len(r)] = torch.tensor(r); att[i, :len(r)] = 1
            return {"input_ids": x, "attention_mask": att, "token_type_ids": torch.zeros_like(x)}
    texts = df.review_text.tolist()
    # 길이순으로 묶어 배치를 만들면 패딩이 줄어 추론이 빨라진다.
    order = np.argsort([len(t) for t in texts])
    probs = np.empty(len(texts), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(order), 512):
            idx = order[i:i + 512]
            enc = tk([texts[j] for j in idx], truncation=True, max_length=128, padding=True, return_tensors="pt")
            enc = {k: v.to("cuda") for k, v in enc.items()}
            probs[idx] = torch.softmax(m(**enc).logits.float(), -1)[:, 1].cpu().numpy()
            if i % 102400 == 0:
                print("scored", i, flush=True)
    df["prob_neg"] = probs
thr = THR
# 부정 여부(pred_neg)와 감성 점수(sent_score = 1 − 부정 확률, 1에 가까울수록 긍정).
df["pred_neg"] = (df.prob_neg >= thr).astype(np.int8)
df["sent_score"] = 1 - df.prob_neg

# ── 3. 지역·시간 열: 주소 → 시도·시군구 코드, 날짜 → 월·분기
codes = df.address.map(geo.map_address)
df["sido_code"] = codes.str[0]
df["sgg_code"] = codes.str[1]
df["sido"] = df.sido_code.map(geo.SIDO_NAME)
df["sgg"] = df.sgg_code.map(geo.SGG_NAME)
df["date"] = pd.to_datetime(df.review_date, errors="coerce")
df["month"] = df.date.dt.to_period("M").dt.to_timestamp()
df["quarter"] = df.date.dt.to_period("Q").astype(str)
df["event"] = df.event_mentioned.eq("TRUE")
df["review_ai_score"] = pd.to_numeric(df.review_ai_score, errors="coerce")

# ── 4. 키워드 사전: LR 계수가 큰 단어를 부정·긍정 키워드로 쓴다 (교재 8장: 계수 = 맞춤 감성사전).
fn = lrm["vec"].get_feature_names_out()
coef = lrm["lr"].coef_[0]
# 어느 리뷰에나 나오는 일반 단어는 키워드에서 뺀다.
GENERIC = set("""하다 이다 있다 되다 보다 주다 가다 오다 받다 것 수 거 때 병원 의사 환자 진료 치료 선생 원장 분 안 않다 없다 못
말 다 저 이 그 좀 너무 정말 진짜 다시 다른 같다 아니다 데 싶다 그냥 왜 더 또 번 전 후 중 생각 사람 알다 모르다 말하다 듣다
나오다 버리다 그렇다 이렇다 어떻다 무슨 뭐 하나 모든 처음 계속 이번 오늘 나 내 제 우리 한 두 년 일 월 시간 곳 여기 거기
되게 엄청 많이 많다 조금 그런 이런 저런 이제 근데 그런데 그리고 그래서 하지만 보고 해서 들다 지다 놓다 내다 대다
말다 달다 나다 묻다 나가다 대하다 얘기 전체 쓰다 먹다 찾다 앉다 서다 넘다 들어가다 물어보다
치과 내과 외과 정형외과 이비인후과 성형외과 성형""".split())


def is_informative(f):
    parts = f.split("_")
    return not all(p in GENERIC for p in parts) and len(f.replace("_", "")) >= 2


# 계수 절댓값 0.8 초과 + 일반 단어가 아닌 것만 남긴다.
neg_w = {f: c for f, c in zip(fn, coef) if c > 0.8 and is_informative(f)}
pos_w = {f: -c for f, c in zip(fn, coef) if c < -0.8 and is_informative(f)}


# 키워드별로 '그 단어가 나온 리뷰 수'를 센다.
def doc_freq(token_lists, weights):
    c = Counter()
    for ts in token_lists:
        c.update(f for f in set(ngrams(ts)) if f in weights)
    return c


# 그룹의 대표 키워드 k개. bg가 없으면 빈도×계수, 있으면 전체 대비 그 그룹에서 유독 많이 나온 단어(lift > 1.2)를 고른다.
def top_words(token_lists, weights, k=5, bg=None):
    token_lists = list(token_lists)
    df_g = doc_freq(token_lists, weights)
    c = Counter()
    for f, n_f in df_g.items():
        if bg is None:
            c[f] = n_f * weights[f]
        elif n_f >= 3:
            lift = (n_f / len(token_lists)) / (bg[0][f] / bg[1])
            if lift > 1.2:
                c[f] = n_f * weights[f] * np.log2(lift)
    # 같은 단어가 들어간 n-gram이 겹쳐 나오지 않게 한다.
    out, seen = [], set()
    for f, _ in c.most_common(k * 3):
        parts = set(f.split("_"))
        if parts & seen:
            continue
        out.append(f.replace("_", " ")); seen |= parts
        if len(out) == k:
            break
    return ", ".join(out)


neg_words, pos_words = neg_w, pos_w


# ── 5. 저장: 리뷰별 점수 (리뷰 단위 자료라 저장소에는 올리지 않는다)
keep = ["review_id", "hospital_id", "hospital_name", "department", "sido_code", "sido", "sgg_code", "sgg",
        "date", "month", "quarter", "prob_neg", "pred_neg", "sent_score", "review_ai_score", "event", "event_type"]
df[keep].to_parquet(PROC / "review_sentiment.parquet", index=False)

# ── 6. 대시보드 집계 (원문 없이 건수·비율·키워드만 저장)
# 병원별: 리뷰 수, 부정 비율, 감성 점수, 부정·긍정 키워드
g = df.groupby("hospital_id")
hosp = g.agg(hospital_name=("hospital_name", "first"), department=("department", "first"), sido=("sido", "first"),
             sgg=("sgg", "first"), sgg_code=("sgg_code", "first"), n_reviews=("review_id", "size"),
             neg_rate=("pred_neg", "mean"), sent_score=("sent_score", "mean"), ai_score=("review_ai_score", "mean"),
             last_review=("date", "max")).reset_index()
negkw = df[df.pred_neg == 1].groupby("hospital_id").tokens.apply(lambda s: top_words(s, neg_words))
poskw = df[df.pred_neg == 0].groupby("hospital_id").tokens.apply(lambda s: top_words(s, pos_words))
hosp["neg_keywords"] = hosp.hospital_id.map(negkw).fillna("")
hosp["pos_keywords"] = hosp.hospital_id.map(poskw).fillna("")
hosp.to_parquet(PROC / "agg_hospital.parquet", index=False)

# 시군구 × 분기 (추이용, 2020년 이후)
reg = df[df.date >= "2020-01-01"].groupby(["sgg_code", "sgg", "sido", "quarter"]).agg(
    n=("review_id", "size"), neg_rate=("pred_neg", "mean"), sent_score=("sent_score", "mean")).reset_index()
reg.to_parquet(PROC / "agg_region.parquet", index=False)
# 시군구 전체 기간 (지도용) + 그 지역에서 두드러지는 부정 키워드
regt = df.groupby(["sgg_code", "sgg", "sido", "sido_code"]).agg(
    n=("review_id", "size"), neg_rate=("pred_neg", "mean"), sent_score=("sent_score", "mean"),
    n_hospitals=("hospital_id", "nunique")).reset_index()
negdf = df[df.pred_neg == 1]
BG = (doc_freq(negdf.tokens, neg_words), len(negdf))
rk = negdf.groupby("sgg_code").tokens.apply(lambda s: top_words(s, neg_words, 7))
rk_d = negdf.groupby("sgg_code").tokens.apply(lambda s: top_words(s, neg_words, 5, bg=BG))
regt["neg_keywords"] = regt.sgg_code.map(rk).fillna("")
regt["distinct_neg_keywords"] = regt.sgg_code.map(rk_d).fillna("")
regt.to_parquet(PROC / "agg_region_total.parquet", index=False)

# 진료과 × 월 (추이용)
dm = df[df.date >= "2020-01-01"].groupby(["department", "month"]).agg(
    n=("review_id", "size"), neg_rate=("pred_neg", "mean"), sent_score=("sent_score", "mean")).reset_index()
dm.to_parquet(PROC / "agg_dept_month.parquet", index=False)
# 시도 × 진료과 + 키워드
sd = df.groupby(["sido_code", "sido", "department"]).agg(
    n=("review_id", "size"), neg_rate=("pred_neg", "mean"), sent_score=("sent_score", "mean")).reset_index()
dk = negdf.groupby(["sido_code", "department"]).tokens.apply(lambda s: top_words(s, neg_words))
dk_d = negdf.groupby(["sido_code", "department"]).tokens.apply(lambda s: top_words(s, neg_words, 5, bg=BG))
sd["neg_keywords"] = [dk.get((a, b), "") for a, b in zip(sd.sido_code, sd.department)]
sd["distinct_neg_keywords"] = [dk_d.get((a, b), "") for a, b in zip(sd.sido_code, sd.department)]
dpk = negdf.groupby("department").tokens.apply(lambda s: top_words(s, neg_words, 7, bg=BG))
posdf = df[df.pred_neg == 0]
BGP = (doc_freq(posdf.tokens, pos_words), len(posdf))
ppk = posdf.groupby("department").tokens.apply(lambda s: top_words(s, pos_words, 7, bg=BGP))
pd.DataFrame({"department": dpk.index, "distinct_neg_keywords": dpk.values,
              "pos_keywords": ppk.reindex(dpk.index).values}).to_parquet(PROC / "dept_keywords.parquet", index=False)
sd.to_parquet(PROC / "agg_sido_dept.parquet", index=False)
# 이벤트를 언급한 리뷰의 월별 건수·부정 비율 (이벤트 주석용)
ev = df[df.event].groupby(["month", "event_type"]).agg(n=("review_id", "size"), neg_rate=("pred_neg", "mean")).reset_index()
ev.to_parquet(PROC / "events_month.parquet", index=False)
df.groupby(["hospital_id", "month"]).agg(n=("review_id", "size"), neg=("pred_neg", "mean")).reset_index().to_parquet(
    PROC / "agg_hospital_month.parquet", index=False)

# ── 7. 시술 특화 (성형외과만): 본문에서 시술을 태깅하고 지역별 특화도를 계산
ps = df[df.department == "성형외과"].copy()
ps["procs"] = ps.review_text.map(pr.tag_procedures)
tagged = ps[ps.procs.map(len) > 0]
# 한 리뷰에 시술이 여러 개면 시술마다 한 줄로 편다.
long = tagged.explode("procs").rename(columns={"procs": "procedure"})
pr.specialization(long, tagged, ["sido_code", "sido"]).to_parquet(PROC / "agg_sido_proc.parquet", index=False)
pr.specialization(long, tagged, ["sgg_code", "sgg", "sido"]).to_parquet(PROC / "agg_sgg_proc.parquet", index=False)
long[long.date >= "2020-01-01"].groupby(["procedure", "month"]).agg(
    n=("review_id", "size"), neg_rate=("pred_neg", "mean"), sent_score=("sent_score", "mean")).reset_index().to_parquet(
    PROC / "agg_proc_month.parquet", index=False)
lneg, lpos = long[long.pred_neg == 1], long[long.pred_neg == 0]
pnk = lneg.groupby("procedure").tokens.apply(lambda s: top_words(s, neg_words, 7, bg=BG))
ppos = lpos.groupby("procedure").tokens.apply(lambda s: top_words(s, pos_words, 7, bg=BGP))
pd.DataFrame({"procedure": pr.PROCEDURES, "distinct_neg_keywords": pnk.reindex(pr.PROCEDURES).fillna("").values,
              "pos_keywords": ppos.reindex(pr.PROCEDURES).fillna("").values}).to_parquet(PROC / "proc_keywords.parquet", index=False)
json.dump({"department": "성형외과", "n_reviews": len(ps), "n_tagged": len(tagged), "tagged_rate": len(tagged) / len(ps),
           "neg_rate_tagged": float(tagged.pred_neg.mean()),
           "share_nat": (long.groupby("procedure").review_id.size() / len(tagged)).to_dict()},
          open(PROC / "proc_info.json", "w", encoding="utf-8"), ensure_ascii=False)
print("procedures(성형외과): tagged", len(tagged), f"/ {len(ps):,} ({len(tagged) / len(ps):.1%})")

# ── 8. 지도 경계 단순화: 좌표를 step개마다 하나만 남기고 소수 3자리로 줄여 대시보드 로딩을 가볍게 한다.
def simplify(src, dst, step):
    gj = json.loads(src.read_text(encoding="utf-8"))
    def thin(ring):
        r = ring[::step]
        if r[-1] != ring[-1]:
            r.append(ring[-1])
        return [[round(x, 3), round(y, 3)] for x, y in r] if len(r) >= 4 else [[round(x, 3), round(y, 3)] for x, y in ring]
    for f in gj["features"]:
        geom = f["geometry"]
        if geom["type"] == "Polygon":
            geom["coordinates"] = [thin(r) for r in geom["coordinates"]]
        else:
            geom["coordinates"] = [[thin(r) for r in poly] for poly in geom["coordinates"]]
        f["id"] = f["properties"]["code"]
    dst.write_text(json.dumps(gj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

simplify(geo.GJ_SGG, PROC / "sgg_simplified.geojson", 8)
simplify(geo.GJ_SIDO, PROC / "sido_simplified.geojson", 12)
# 어떤 모델·기준으로 점수를 냈는지 기록 (대시보드 '모델 정보'가 읽음).
json.dump({"model": args.model, "threshold": thr, "n_reviews": len(df), "excluded_reaction_only": n_reaction, "neg_words": len(neg_words)},
          open(PROC / "scoring_info.json", "w", encoding="utf-8"), ensure_ascii=False)
print("done; neg rate", df.pred_neg.mean(), "hospitals", len(hosp), "sgg", len(regt))
