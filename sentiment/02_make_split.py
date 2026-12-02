"""[2단계] 약한 라벨 + 중복 제거 + train/valid/test 분할 (성형외과·피부과 수집본 기준).

변경(12/1): 부정 기준 AI 점수 ≤3.10 → <4.0. 점수대별 표본을 읽어 보니 3.5~4.0점도 대부분 뚜렷한 부정이었고,
4.0~4.5점은 정보성·중립 리뷰("주차등록 안돼요", "보톡스")가 대부분이며 4.3~4.5점에는 리뷰가 없었다.
기준은 test셋을 보지 않고 점수대 분포와 표본만으로 정했다.
분할 파일에 진료과(department)와 중복본 수(n_copies)를 함께 저장한다:
 - department: 진료과별 성능(성형외과만 떼어 보기)
 - n_copies: 같은 토큰열 리뷰가 원래 몇 건이었는지 → test를 '중복 포함 실제 분포'로 다시 채점할 때 가중치

세 노트북(비교·KoELECTRA·KoBERT)이 모두 이 분할 파일을 읽으므로 동일 평가 데이터가 보장된다 (seed=42).

사용: python 02_make_split.py   (sentiment 폴더에서, 01_mask_tokens.py 실행 후)
입력: out/tokens.parquet, ../raw.csv
출력: out/split_ids.parquet, out/split_log.json (단계별 건수 — 보고서의 '제거 기준과 전후 건수')
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
NEG_T, POS_T = 4.0, 4.5            # AI 점수 <4.0 부정(1), ≥4.5 긍정(0), 사이는 제외
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"

tok = pd.read_parquet(OUT / "tokens.parquet")
score = pd.read_csv(HERE.parent / "raw.csv", usecols=["review_id", "review_ai_score", "department"], dtype={"review_id": str})
df = tok.merge(score, on="review_id", how="inner")
log = {"rows_joined": len(df)}
df["label"] = np.where(df.review_ai_score < NEG_T, 1, np.where(df.review_ai_score >= POS_T, 0, -1))
log["excluded_middle(4.0<=s<4.5)"] = int((df.label == -1).sum())
df = df[df.label >= 0]
df["key"] = df.tokens.map(" ".join)
log["empty_tokens_dropped"] = int((df.key == "").sum())
df = df[df.key != ""]
log["before_dedup"] = len(df)
conflict = df.groupby("key").label.nunique()             # 같은 토큰열인데 라벨이 다르면 모순 → 제거
conflict_keys = set(conflict[conflict > 1].index)
log["conflicting_keys_dropped"] = len(conflict_keys)
df = df[~df.key.isin(conflict_keys)]
df["n_copies"] = df.groupby("key").key.transform("size")   # 같은 토큰열 리뷰 수 (test 중복 포함 채점용 가중치)
df = df.drop_duplicates("key")                                # 나머지는 1건만 유지
log["after_dedup"] = len(df)

train, tmp = train_test_split(df, test_size=0.2, stratify=df.label, random_state=SEED)
valid, test = train_test_split(tmp, test_size=0.5, stratify=tmp.label, random_state=SEED)
pd.concat([train.assign(split="train"), valid.assign(split="valid"), test.assign(split="test")])[
    ["review_id", "label", "split", "department", "n_copies"]].to_parquet(OUT / "split_ids.parquet", index=False)
log["split_sizes"] = {"train": len(train), "valid": len(valid), "test": len(test)}
log["neg_by_split"] = {k: int(v.label.sum()) for k, v in [("train", train), ("valid", valid), ("test", test)]}
log["test_by_department"] = {d: {"n": len(g), "neg": int(g.label.sum())} for d, g in test.groupby("department")}
log["test_with_copies"] = {"n": int(test.n_copies.sum()), "neg": int(test.n_copies[test.label == 1].sum())}
(OUT / "split_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(log, ensure_ascii=False, indent=1))
