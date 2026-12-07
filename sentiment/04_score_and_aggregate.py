# 전체 리뷰에 감성 점수를 부여하고 대시보드가 읽는 집계 파일을 만든다.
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
BASE = Path(os.environ.get("PBL_BASE") or HERE.parent)
OUT = BASE / "sentiment" / "out"
PROC = BASE / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)
ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["lr", "koelectra", "kobert"], default=None,
                help="생략하면 out/final_model.json(비교 노트북 6-2의 선정 결과)을 따른다")
THR = 0.5
ap.add_argument("--reuse", action="store_true", help="이미 계산된 review_sentiment.parquet 의 확률을 재사용(집계만 다시)")
args = ap.parse_args()

if args.model is None and not args.reuse:
    key = json.loads((OUT / "final_model.json").read_text(encoding="utf-8"))["final_model"]
    args.model = {"1_knu": "lr", "2_tfidf_lr": "lr", "3_koelectra": "koelectra", "4_kobert": "kobert"}[key]
    print("final_model.json →", args.model)
# 원본·전처리 자료와 감성 모델의 입력을 리뷰 ID로 연결한다.
meta = pd.read_csv(BASE / "raw.csv", dtype=str, keep_default_na=False,
                   usecols=["review_id", "review_ai_score", "review_date", "hospital_id",
                            "hospital_name", "department", "address"])
pre = pd.read_csv(BASE / "preprocessed_ko.csv", dtype=str, keep_default_na=False,
                  usecols=["review_id", "event_mentioned", "event_type", "text_kind"])
_tr = BASE / "preprocessed_ko_translated.csv"   # 번역한 영어 리뷰를 한국어 리뷰와 함께 사용
if _tr.exists():
    pre = pd.concat([pre, pd.read_csv(_tr, dtype=str, keep_default_na=False,
                                      usecols=["review_id", "event_mentioned", "event_type", "text_kind"])], ignore_index=True)
text = pd.read_parquet(OUT / "text_masked.parquet")[["review_id", "review_text"]]
tok = pd.read_parquet(OUT / "tokens.parquet")
df = tok.merge(meta, on="review_id").merge(pre, on="review_id").merge(text, on="review_id")
n_reaction = int(df.text_kind.eq("reaction_only").sum())
df = df[~df.text_kind.eq("reaction_only")].reset_index(drop=True)
print("rows", len(df), "| reaction_only 제외", n_reaction)

lrm = joblib.load(OUT / "lr_model.joblib")
if args.reuse:
    prev = pd.read_parquet(PROC / "review_sentiment.parquet", columns=["review_id", "prob_neg"])
    df = df.merge(prev, on="review_id")
    args.model = json.loads((PROC / "scoring_info.json").read_text(encoding="utf-8"))["model"]
elif args.model == "lr":
    df["prob_neg"] = lrm["lr"].predict_proba(lrm["vec"].transform(df.tokens))[:, 1]
else:
    all_file = OUT / f"{args.model}_all.parquet"
    pre_p = pd.read_parquet(all_file) if all_file.exists() else pd.DataFrame(columns=["review_id", "prob_neg"])
    df = df.merge(pre_p, on="review_id", how="left")
    todo = df.prob_neg.isna().to_numpy()
    print(f"{all_file.name} 의 확률 사용 {int((~todo).sum()):,}건 / 새로 점수 매길 리뷰 {int(todo.sum()):,}건")
if not args.reuse and args.model != "lr" and todo.any():
    # 새 리뷰(예: 번역해서 합친 영어 리뷰)만 학습된 모델 폴더(out/<model>/)로 점수를 매겨 *_all.parquet 에 덧붙인다
    mdir = OUT / args.model
    if not (mdir / "config.json").exists() and (OUT / f"{args.model}_model" / "config.json").exists():
        mdir = OUT / f"{args.model}_model"   # Colab 에서 받은 zip 을 폴더 이름 그대로 푼 경우
    assert (mdir / "config.json").exists(), (
        f"{mdir} 에 학습된 모델이 없음 → Colab 노트북이 내려받게 한 {args.model}_model.zip 을 풀어 이 폴더에 둘 것")
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = AutoModelForSequenceClassification.from_pretrained(mdir).to(dev).eval()
    if dev == "cuda":
        m = m.half()
    if args.model == "koelectra":
        tk = AutoTokenizer.from_pretrained(mdir)
    else:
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
    texts = df.review_text[todo].fillna("").tolist()
    order = np.argsort([len(t) for t in texts])
    probs = np.empty(len(texts), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(order), 512):
            idx = order[i:i + 512]
            enc = tk([texts[j] for j in idx], truncation=True, max_length=128, padding=True, return_tensors="pt")
            enc = {k: v.to(dev) for k, v in enc.items()}
            probs[idx] = torch.softmax(m(**enc).logits.float(), -1)[:, 1].cpu().numpy()
            if i % 102400 == 0:
                print("scored", i, flush=True)
    df.loc[todo, "prob_neg"] = probs
    new = df.loc[todo, ["review_id", "prob_neg"]].astype({"prob_neg": "float32"})
    pd.concat([pre_p, new], ignore_index=True).to_parquet(OUT / f"{args.model}_all.parquet", index=False)
    print(f"{args.model}_all.parquet 에 {len(new):,}건 추가")
thr = THR
df["pred_neg"] = (df.prob_neg >= thr).astype(np.int8)
df["sent_score"] = 1 - df.prob_neg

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

fn = lrm["vec"].get_feature_names_out()
coef = lrm["lr"].coef_[0]
GENERIC = set("""하다 이다 있다 되다 보다 주다 가다 오다 받다 것 수 거 때 병원 의사 환자 진료 치료 선생 원장 분 안 않다 없다 못
말 다 저 이 그 좀 너무 정말 진짜 다시 다른 같다 아니다 데 싶다 그냥 왜 더 또 번 전 후 중 생각 사람 알다 모르다 말하다 듣다
나오다 버리다 그렇다 이렇다 어떻다 무슨 뭐 하나 모든 처음 계속 이번 오늘 나 내 제 우리 한 두 년 일 월 시간 곳 여기 거기
되게 엄청 많이 많다 조금 그런 이런 저런 이제 근데 그런데 그리고 그래서 하지만 보고 해서 들다 지다 놓다 내다 대다
말다 달다 나다 묻다 나가다 대하다 얘기 전체 쓰다 먹다 찾다 앉다 서다 넘다 들어가다 물어보다
치과 내과 외과 정형외과 이비인후과 성형외과 성형""".split())


def is_informative(f):
    parts = f.split("_")
    return not all(p in GENERIC for p in parts) and len(f.replace("_", "")) >= 2


neg_w = {f: c for f, c in zip(fn, coef) if c > 0.8 and is_informative(f)}
pos_w = {f: -c for f, c in zip(fn, coef) if c < -0.8 and is_informative(f)}


def doc_freq(token_lists, weights):
    c = Counter()
    for ts in token_lists:
        c.update(f for f in set(ngrams(ts)) if f in weights)
    return c


# 리뷰 빈도와 가중치를 활용해 비교 집단을 대표할 키워드를 고른다.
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


keep = ["review_id", "hospital_id", "hospital_name", "department", "sido_code", "sido", "sgg_code", "sgg",
        "date", "month", "quarter", "prob_neg", "pred_neg", "sent_score", "review_ai_score", "event", "event_type"]
df[keep].to_parquet(PROC / "review_sentiment.parquet", index=False)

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

reg = df[df.date >= "2020-01-01"].groupby(["sgg_code", "sgg", "sido", "quarter"]).agg(
    n=("review_id", "size"), neg_rate=("pred_neg", "mean"), sent_score=("sent_score", "mean")).reset_index()
reg.to_parquet(PROC / "agg_region.parquet", index=False)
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

dm = df[df.date >= "2020-01-01"].groupby(["department", "month"]).agg(
    n=("review_id", "size"), neg_rate=("pred_neg", "mean"), sent_score=("sent_score", "mean")).reset_index()
dm.to_parquet(PROC / "agg_dept_month.parquet", index=False)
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
# 이벤트 = 실제로 받은 혜택 7종(collection_preprocessing/benefit_rules.py). 한 리뷰가 여러 혜택이면 혜택마다 한 번씩 센다.
# 번역 리뷰는 예전 분류(할인·프로모션·기타)라 혜택 집계에서 제외한다.
BENEFITS = ("가격할인·특가", "할인쿠폰", "포인트·적립금", "캐시백·페이백", "사은품·경품", "무료시술·관리", "1+1·추가회차")
evx = df[df.event].assign(event_type=lambda x: x.event_type.str.split("|")).explode("event_type")
evx = evx[evx.event_type.isin(BENEFITS)]
ev = evx.groupby(["month", "event_type"]).agg(n=("review_id", "size"), neg_rate=("pred_neg", "mean")).reset_index()
ev.to_parquet(PROC / "events_month.parquet", index=False)
df.groupby(["hospital_id", "month"]).agg(n=("review_id", "size"), neg=("pred_neg", "mean")).reset_index().to_parquet(
    PROC / "agg_hospital_month.parquet", index=False)

# 시술 분석: 성형외과·피부과 각각 따로 계산한다 (두 진료과는 다루는 시술이 달라 합치면 진료과 비중이 특화도를 왜곡함)
DEPTS = ["성형외과", "피부과"]
sido_p, sgg_p, month_p, kw_p, rank_p, pinfo = [], [], [], [], [], {}
for dept in DEPTS:
    ps = df[df.department == dept].copy()
    ps["procs"] = ps.review_text.map(pr.tag_procedures)
    tagged = ps[ps.procs.map(len) > 0]
    long = tagged.explode("procs").rename(columns={"procs": "procedure"})
    sido_p.append(pr.specialization(long, tagged, ["sido_code", "sido"]).assign(department=dept))
    sgg_p.append(pr.specialization(long, tagged, ["sgg_code", "sgg", "sido"]).assign(department=dept))
    month_p.append(long[long.date >= "2020-01-01"].groupby(["procedure", "month"]).agg(
        n=("review_id", "size"), neg_rate=("pred_neg", "mean"), sent_score=("sent_score", "mean")).reset_index().assign(department=dept))
    rank_p.append(pr.hospital_ranking(long).assign(department=dept))
    lneg, lpos = long[long.pred_neg == 1], long[long.pred_neg == 0]
    pnk = lneg.groupby("procedure").tokens.apply(lambda s: top_words(s, neg_words, 7, bg=BG))
    ppos = lpos.groupby("procedure").tokens.apply(lambda s: top_words(s, pos_words, 7, bg=BGP))
    kw_p.append(pd.DataFrame({"department": dept, "procedure": pr.PROCEDURES,
                              "distinct_neg_keywords": pnk.reindex(pr.PROCEDURES).fillna("").values,
                              "pos_keywords": ppos.reindex(pr.PROCEDURES).fillna("").values}))
    n_pos = int((tagged.pred_neg == 0).sum())
    pinfo[dept] = {"n_reviews": len(ps), "n_tagged": len(tagged), "tagged_rate": len(tagged) / len(ps),
                   "neg_rate_tagged": float(tagged.pred_neg.mean()), "spec_basis": "positive", "n_tagged_pos": n_pos,
                   "share_nat": (lpos.groupby("procedure").review_id.size() / n_pos).to_dict(),
                   "share_nat_all": (long.groupby("procedure").review_id.size() / len(tagged)).to_dict()}
    print(f"procedures({dept}): tagged", len(tagged), f"/ {len(ps):,} ({len(tagged) / len(ps):.1%})")
pd.concat(sido_p, ignore_index=True).to_parquet(PROC / "agg_sido_proc.parquet", index=False)
pd.concat(sgg_p, ignore_index=True).to_parquet(PROC / "agg_sgg_proc.parquet", index=False)
pd.concat(month_p, ignore_index=True).to_parquet(PROC / "agg_proc_month.parquet", index=False)
pd.concat(kw_p, ignore_index=True).to_parquet(PROC / "proc_keywords.parquet", index=False)
pd.concat(rank_p, ignore_index=True).to_parquet(PROC / "agg_hosp_proc.parquet", index=False)
json.dump(pinfo, open(PROC / "proc_info.json", "w", encoding="utf-8"), ensure_ascii=False)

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
json.dump({"model": args.model, "threshold": thr, "n_reviews": len(df), "excluded_reaction_only": n_reaction, "neg_words": len(neg_words),
           "benefit_reviews": int(evx.review_id.nunique()), "benefit_neg_rate": float(evx.drop_duplicates("review_id").pred_neg.mean())},
          open(PROC / "scoring_info.json", "w", encoding="utf-8"), ensure_ascii=False)
print("done; neg rate", df.pred_neg.mean(), "hospitals", len(hosp), "sgg", len(regt))
