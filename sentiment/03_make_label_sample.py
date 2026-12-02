"""[3단계] 사람 라벨 표본 400건 추출 (test셋에서만). 이미 라벨링 시트로 옮겼으면 다시 실행하지 않는다.

구성: AI 점수 라벨 기준 부정 200 + 긍정 200. 성형외과를 최대한 많이(전체의 절반) 넣는다.
 - AI 부정: test의 성형외과 부정 전부(73건) + 피부과 부정에서 나머지
 - AI 긍정: 성형외과에서 (200 - 성형외과 부정 수)건 + 피부과에서 나머지
층(진료과 × AI 라벨)마다 무작위로 뽑으므로, 층 크기 ÷ 표본 수를 가중치로 쓰면
실제 test 분포(부정 약 7%)의 정밀도·F1을 보정해 계산할 수 있다 (weight 열).
라벨링 화면에는 AI 점수·AI 라벨을 보여주지 않는다 (판단이 따라가지 않도록).

사용: python 03_make_label_sample.py   (sentiment 폴더, 02_make_split.py 실행 후)
입력: out/split_ids.parquet, out/text_masked.parquet
출력: ../data/labeling/human_label_sample.csv  (no, review_id, department, review_text, ai_label, weight, n_copies)
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_NEG, N_POS = 200, 200
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
DST = HERE.parent / "data" / "labeling"
DST.mkdir(parents=True, exist_ok=True)

split = pd.read_parquet(OUT / "split_ids.parquet")
text = pd.read_parquet(OUT / "text_masked.parquet")[["review_id", "review_text"]]
test = split[split.split == "test"].merge(text, on="review_id", how="left")
test = test[test.review_text.str.strip() != ""]

ps_neg = test[(test.department == "성형외과") & (test.label == 1)]
plan = {("성형외과", 1): len(ps_neg), ("피부과", 1): N_NEG - len(ps_neg),
        ("성형외과", 0): N_POS - len(ps_neg), ("피부과", 0): len(ps_neg)}
rng = np.random.default_rng(SEED)
parts = []
for (dept, lab), k in plan.items():
    pool = test[(test.department == dept) & (test.label == lab)]
    pick = pool.sample(min(k, len(pool)), random_state=SEED)
    parts.append(pick.assign(weight=len(pool) / len(pick)))
s = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)   # 순서 섞기
s.insert(0, "no", np.arange(1, len(s) + 1))
s = s.rename(columns={"label": "ai_label"})
s[["no", "review_id", "department", "review_text", "ai_label", "weight", "n_copies"]].to_csv(
    DST / "human_label_sample.csv", index=False, encoding="utf-8-sig")
print(s.groupby(["department", "ai_label"]).agg(n=("no", "size"), weight=("weight", "first")))
print("길이 중앙값", s.review_text.str.len().median(), "최대", s.review_text.str.len().max())
