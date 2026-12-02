"""[3단계] 사람 라벨 표본 400건 추출 (test셋에서만). 이미 라벨링 시트로 옮겼으면 다시 실행하지 않는다."""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
# AI 라벨 기준 부정 200건 + 긍정 200건을 뽑는다.
N_NEG, N_POS = 200, 200
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
DST = HERE.parent / "data" / "labeling"
DST.mkdir(parents=True, exist_ok=True)

split = pd.read_parquet(OUT / "split_ids.parquet")
text = pd.read_parquet(OUT / "text_masked.parquet")[["review_id", "review_text"]]
# 표본은 test셋에서만 뽑는다 (학습에 쓰인 리뷰로 평가하지 않기 위해).
test = split[split.split == "test"].merge(text, on="review_id", how="left")
test = test[test.review_text.str.strip() != ""]

# 성형외과 부정은 수가 적어 전부 넣고, 나머지를 피부과로 채워 진료과 200건씩이 되게 한다.
ps_neg = test[(test.department == "성형외과") & (test.label == 1)]
plan = {("성형외과", 1): len(ps_neg), ("피부과", 1): N_NEG - len(ps_neg),
        ("성형외과", 0): N_POS - len(ps_neg), ("피부과", 0): len(ps_neg)}
# 층(진료과 × AI 라벨)별로 무작위 추출. weight = 층 크기 ÷ 표본 수 → 채점할 때 실제 비율로 되돌리는 가중치.
rng = np.random.default_rng(SEED)
parts = []
for (dept, lab), k in plan.items():
    pool = test[(test.department == dept) & (test.label == lab)]
    pick = pool.sample(min(k, len(pool)), random_state=SEED)
    parts.append(pick.assign(weight=len(pool) / len(pick)))
# 라벨링 순서에 층이 드러나지 않도록 섞고 번호를 붙인다.
s = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
s.insert(0, "no", np.arange(1, len(s) + 1))
s = s.rename(columns={"label": "ai_label"})
# 라벨링 시트로 옮길 파일 (리뷰 원문 포함 → data/labeling/ 은 저장소에서 제외).
s[["no", "review_id", "department", "review_text", "ai_label", "weight", "n_copies"]].to_csv(
    DST / "human_label_sample.csv", index=False, encoding="utf-8-sig")
print(s.groupby(["department", "ai_label"]).agg(n=("no", "size"), weight=("weight", "first")))
print("길이 중앙값", s.review_text.str.len().median(), "최대", s.review_text.str.len().max())
