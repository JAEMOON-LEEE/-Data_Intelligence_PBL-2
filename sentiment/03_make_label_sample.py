# 테스트 분할에서 사람이 확인할 감성 평가 표본을 추출한다.
"""[3단계] 사람 라벨 표본 400건 추출 (test셋에서만). 이미 라벨링 시트로 옮겼으면 다시 실행하지 않는다."""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_NEG, N_POS = 200, 200
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
DST = HERE.parent / "data" / "labeling"
DST.mkdir(parents=True, exist_ok=True)

# 테스트 분할의 리뷰 ID를 마스킹 본문과 연결한다.
split = pd.read_parquet(OUT / "split_ids.parquet")
text = pd.read_parquet(OUT / "text_masked.parquet")[["review_id", "review_text"]]
test = split[split.split == "test"].merge(text, on="review_id", how="left")
test = test[test.review_text.str.strip() != ""]

ps_neg = test[(test.department == "성형외과") & (test.label == 1)]
# 진료과와 감성 라벨의 조합별로 추출 건수를 정한다.
plan = {("성형외과", 1): len(ps_neg), ("피부과", 1): N_NEG - len(ps_neg),
        ("성형외과", 0): N_POS - len(ps_neg), ("피부과", 0): len(ps_neg)}
rng = np.random.default_rng(SEED)
parts = []
for (dept, lab), k in plan.items():
    pool = test[(test.department == dept) & (test.label == lab)]
    pick = pool.sample(min(k, len(pool)), random_state=SEED)
    parts.append(pick.assign(weight=len(pool) / len(pick)))
s = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
s.insert(0, "no", np.arange(1, len(s) + 1))
s = s.rename(columns={"label": "ai_label"})
s[["no", "review_id", "department", "review_text", "ai_label", "weight", "n_copies"]].to_csv(
    DST / "human_label_sample.csv", index=False, encoding="utf-8-sig")
print(s.groupby(["department", "ai_label"]).agg(n=("no", "size"), weight=("weight", "first")))
print("길이 중앙값", s.review_text.str.len().median(), "최대", s.review_text.str.len().max())
