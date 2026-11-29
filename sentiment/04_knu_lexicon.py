"""규칙·사전 기반 감성분석: KNU 한국어 감성사전 (PBL 문제지 '한국어 규칙 기반 비교 대상').

- 사전: data/external/SentiWord_info.json (군산대 KnuSentiLex, 14,854 항목, 극성 -2~+2)
- 매칭: 표제어 토큰을 1~3개 이어 붙인 문자열을 사전 단어(공백 제거)와 최장 일치
        예) ["불친절", "하다"] → "불친절하다" (극성 -2)
- 부정문 처리(교재 8장): 감성어 뒤 3토큰 안에 부정어(않다/안/못/없다…)가 있으면 극성 반전
- 같은 분할(out/split_ids.parquet)의 test 로 평가하여 out/results.json 에 덧붙임
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score, precision_score, average_precision_score

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
LEX = HERE.parent / "data" / "external" / "SentiWord_info.json"

knu = {}
for e in json.loads(LEX.read_text(encoding="utf-8")):
    w = e["word"].replace(" ", "")
    if w:
        knu[w] = int(e["polarity"])
NEGATORS = {"않다", "안", "못", "없다", "없이", "아니다", "못하다"}


def knu_score(tokens, return_hits=False):
    s, i, hits = 0.0, 0, []
    n = len(tokens)
    while i < n:
        for k in (3, 2, 1):  # 최장 일치
            if i + k <= n:
                w = "".join(tokens[i:i + k])
                if w in knu and knu[w] != 0:
                    p = knu[w]
                    if any(t in NEGATORS for t in tokens[i + k:i + k + 3]):
                        p = -p
                    s += p
                    hits.append((w, p))
                    i += k
                    break
        else:
            i += 1
    return (s, hits) if return_hits else s


def evaluate(name, y, prob_neg, thr):
    pred = (prob_neg >= thr).astype(int)
    return {"model": name, "threshold": round(float(thr), 3),
            "macro_f1": f1_score(y, pred, average="macro"),
            "neg_recall": recall_score(y, pred, pos_label=1),
            "neg_precision": precision_score(y, pred, pos_label=1, zero_division=0),
            "neg_f1": f1_score(y, pred, pos_label=1),
            "pos_recall": recall_score(y, pred, pos_label=0),
            "neg_pr_auc": average_precision_score(y, prob_neg)}


def tune_thr(y, prob):
    cands = np.unique(np.quantile(prob, np.linspace(0.5, 0.999, 400)))
    f = [f1_score(y, (prob >= c).astype(int), average="macro") for c in cands]
    return float(cands[int(np.argmax(f))])


if __name__ == "__main__":
    split = pd.read_parquet(OUT / "split_ids.parquet")
    df = split.merge(pd.read_parquet(OUT / "tokens.parquet"), on="review_id")
    valid, test = df[df.split == "valid"], df[df.split == "test"]
    to_prob = lambda s: 1 / (1 + np.exp(s))  # 점수<0 → 부정 확률>0.5
    pv = to_prob(valid.tokens.map(knu_score).values)
    pt = to_prob(test.tokens.map(knu_score).values)
    cover = float(np.mean([len(knu_score(t, True)[1]) > 0 for t in test.tokens]))
    new = [evaluate("KNU 감성사전 (thr=0.5)", test.label.values, pt, 0.5),
           evaluate("KNU 감성사전 (valid-tuned thr)", test.label.values, pt, tune_thr(valid.label.values, pv))]
    new[0]["coverage"] = cover
    res_path = OUT / "results.json"
    res = json.loads(res_path.read_text(encoding="utf-8"))
    res["results"] = [r for r in res["results"] if not r["model"].startswith("KNU")] + new
    res_path.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    cols = ["model", "threshold", "macro_f1", "neg_recall", "neg_precision", "neg_f1", "pos_recall", "neg_pr_auc"]
    table = pd.DataFrame(res["results"])[cols].round(4)
    (OUT / "results.md").write_text(table.to_markdown(index=False), encoding="utf-8")
    print(f"사전 매칭 커버리지(감성어 1개 이상): {cover:.3f}")
    print(table.to_string(index=False))
    for t in test.tokens.head(5):
        print(t[:12], knu_score(t, True))
