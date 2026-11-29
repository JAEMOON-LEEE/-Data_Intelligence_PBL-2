"""최종 선정 모델(KoELECTRA) 오류·편향 분석 — 06 스크립트와 같은 기준으로 비교.

출력: out/error_analysis_koelectra.json
"""
import importlib.util
import json
from pathlib import Path

import pandas as pd

import geo

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
spec = importlib.util.spec_from_file_location("lrerr", HERE / "06_lr_final_and_errors.py")
lrerr = importlib.util.module_from_spec(spec); spec.loader.exec_module(lrerr)  # group_metrics 재사용

res = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
thr = next(r["threshold"] for r in res["results"] if r["model"] == "KoELECTRA-base fine-tune (valid-tuned thr)")
p = pd.read_parquet(OUT / "pred_test_koelectra.parquet")
tok = pd.read_parquet(OUT / "tokens.parquet")
meta = pd.read_csv(HERE.parent / "raw.csv", dtype=str, keep_default_na=False,
                   usecols=["review_id", "review_text", "department", "address", "review_ai_score"])
t = p.merge(tok, on="review_id").merge(meta, on="review_id")
t["sido"] = t.address.map(lambda a: geo.SIDO_NAME.get(geo.map_address(a)[0], "?"))
t["len_bucket"] = pd.cut(t.tokens.map(len), [0, 3, 7, 15, 30, 10_000], labels=["1-3", "4-7", "8-15", "16-30", "31+"]).astype(str)
t["pred"] = (t.prob_neg >= thr).astype(int)
fn = t[(t.label == 1) & (t.pred == 0)].sort_values("prob_neg")
fp = t[(t.label == 0) & (t.pred == 1)].sort_values("prob_neg", ascending=False)
ex = lambda d: d.head(15)[["review_id", "review_ai_score", "prob_neg", "review_text"]].assign(
    review_text=lambda x: x.review_text.str.slice(0, 120)).to_dict("records")
# LR과 비교: 둘 다 틀린 / KoELECTRA만 맞힌 건수
lr = pd.read_parquet(OUT / "pred_test_lr.parquet").rename(columns={"prob_neg": "lr_prob"})
lr_thr = json.loads((OUT / "error_analysis.json").read_text(encoding="utf-8"))["threshold"]
t = t.merge(lr[["review_id", "lr_prob"]], on="review_id")
lr_wrong = (t.lr_prob >= lr_thr).astype(int) != t.label
ko_wrong = t.pred != t.label
report = {"model": "KoELECTRA-base fine-tune", "threshold": thr, "n_test": len(t),
          "FN(부정→긍정 오분류)": len(fn), "FP(긍정→부정 오분류)": len(fp),
          "both_wrong": int((lr_wrong & ko_wrong).sum()), "only_lr_wrong": int((lr_wrong & ~ko_wrong).sum()),
          "only_koelectra_wrong": int((~lr_wrong & ko_wrong).sum()),
          "by_department": lrerr.group_metrics(t, "department", thr),
          "by_sido": lrerr.group_metrics(t, "sido", thr),
          "by_length": lrerr.group_metrics(t, "len_bucket", thr, 50),
          "FN_examples": ex(fn), "FP_examples": ex(fp)}
(OUT / "error_analysis_koelectra.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print(json.dumps({k: v for k, v in report.items() if "examples" not in k and not k.startswith("by_")}, ensure_ascii=False, indent=1))
print("by_department", [(r["department"], round(r["macro_f1"], 3), round(r["neg_recall"], 3)) for r in report["by_department"]])
print("by_length", [(r["len_bucket"], round(r["macro_f1"], 3)) for r in report["by_length"]])
print("FN:", [e["review_text"][:50] for e in report["FN_examples"][:5]])
print("FP:", [e["review_text"][:50] for e in report["FP_examples"][:5]])
