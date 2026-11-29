"""TF-IDF+LR 최종 모델 저장 + 오류·편향 분석 + 수작업 라벨 검수용 샘플 생성.

출력
- out/lr_model.joblib              : (vectorizer, LR, 검증셋 최적 임계값)
- out/pred_test_lr.parquet         : test 예측 확률
- out/error_analysis.json          : 진료과·지역·리뷰 길이별 성능, 오분류 예시
- ../data/labeling/manual_label_sample.csv : 팀원 수작업 라벨링용 300건 (마스킹된 raw 텍스트)
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score

import geo
from features import ngrams
import importlib.util

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
spec = importlib.util.spec_from_file_location("knu", HERE / "04_knu_lexicon.py")
knu = importlib.util.module_from_spec(spec); spec.loader.exec_module(knu)


def fit_lr(train):
    vec = TfidfVectorizer(analyzer=ngrams, min_df=3, max_features=300_000, sublinear_tf=True, dtype=np.float32)
    lr = LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000, solver="liblinear")
    lr.fit(vec.fit_transform(train.tokens), train.label.values)
    return vec, lr


def group_metrics(d, col, thr, min_n=200):
    rows = []
    for g, x in d.groupby(col):
        if len(x) < min_n or x.label.nunique() < 2:
            continue
        p = (x.prob_neg >= thr).astype(int)
        rows.append({col: g, "n": len(x), "neg_share": float(x.label.mean()),
                     "macro_f1": f1_score(x.label, p, average="macro"), "neg_recall": recall_score(x.label, p)})
    return sorted(rows, key=lambda r: r["macro_f1"])


if __name__ == "__main__":
    split = pd.read_parquet(OUT / "split_ids.parquet")
    df = split.merge(pd.read_parquet(OUT / "tokens.parquet"), on="review_id")
    train, valid, test = (df[df.split == s].copy() for s in ("train", "valid", "test"))
    vec, lr = fit_lr(train)
    thr = knu.tune_thr(valid.label.values, lr.predict_proba(vec.transform(valid.tokens))[:, 1])
    joblib.dump({"vec": vec, "lr": lr, "thr": thr}, OUT / "lr_model.joblib")
    test["prob_neg"] = lr.predict_proba(vec.transform(test.tokens))[:, 1]
    test[["review_id", "label", "prob_neg"]].to_parquet(OUT / "pred_test_lr.parquet", index=False)

    meta = pd.read_csv(HERE.parent / "raw.csv", dtype=str, keep_default_na=False,
                       usecols=["review_id", "review_text", "department", "address", "review_ai_score"])
    t = test.merge(meta, on="review_id")
    t["sido"] = t.address.map(lambda a: geo.SIDO_NAME.get(geo.map_address(a)[0], "?"))
    t["len_bucket"] = pd.cut(t.tokens.map(len), [0, 3, 7, 15, 30, 10_000], labels=["1-3", "4-7", "8-15", "16-30", "31+"])
    t["pred"] = (t.prob_neg >= thr).astype(int)
    fn = t[(t.label == 1) & (t.pred == 0)].sort_values("prob_neg")
    fp = t[(t.label == 0) & (t.pred == 1)].sort_values("prob_neg", ascending=False)
    ex = lambda d: d.head(15)[["review_id", "review_ai_score", "prob_neg", "review_text"]].assign(
        review_text=lambda x: x.review_text.str.slice(0, 120)).to_dict("records")
    report = {"threshold": thr, "n_test": len(t), "FN(부정→긍정 오분류)": len(fn), "FP(긍정→부정 오분류)": len(fp),
              "by_department": group_metrics(t, "department", thr),
              "by_sido": group_metrics(t, "sido", thr),
              "by_length": group_metrics(t.assign(len_bucket=t.len_bucket.astype(str)), "len_bucket", thr, 50),
              "FN_examples": ex(fn), "FP_examples": ex(fp)}
    (OUT / "error_analysis.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    # 수작업 라벨 검수셋: test 에서 약라벨 부정 150 + 긍정 150 (seed 고정)
    lab = pd.concat([t[t.label == 1].sample(150, random_state=42), t[t.label == 0].sample(150, random_state=42)])
    lab = lab.sample(frac=1, random_state=42)  # 라벨 순서가 드러나지 않게 섞음
    lab_dir = HERE.parent / "data" / "labeling"; lab_dir.mkdir(parents=True, exist_ok=True)
    lab[["review_id", "review_text", "department"]].assign(
        human_label="", note="").to_csv(lab_dir / "manual_label_sample.csv", index=False, encoding="utf-8-sig")
    lab[["review_id", "label", "review_ai_score"]].to_csv(lab_dir / "manual_label_sample_weaklabel_key.csv",
                                                          index=False, encoding="utf-8-sig")
    print(json.dumps({k: v for k, v in report.items() if "examples" not in k}, ensure_ascii=False, indent=1, default=float))
    print("FN 예:", [e["review_text"][:60] for e in report["FN_examples"][:6]])
    print("FP 예:", [e["review_text"][:60] for e in report["FP_examples"][:6]])
