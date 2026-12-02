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
고정 분할: sentiment/split_frozen.parquet 가 있으면 그 배정을 유지 (전처리본이 바뀌어도 test 고정)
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
FROZEN = HERE / "split_frozen.parquet"          # 고정 분할 (있으면 이 배정을 유지)
SAMPLE = HERE.parent / "data" / "labeling" / "human_label_sample.csv"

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

if FROZEN.exists():
    # 고정 분할: 12/2 첫 분할(split_frozen.parquet)의 train/valid/test 배정을 그대로 유지한다.
    # 전처리본이 바뀌어 리뷰가 조금 늘거나 줄어도 test(사람 라벨 400건 포함)가 흔들리지 않게 하기 위함.
    fz = pd.read_parquet(FROZEN).set_index("review_id").split
    df["fsplit"] = df.review_id.map(fz)
    # 같은 토큰열 묶음 안에서 대표 1건 고르기: 사람 라벨 표본 > 이전 분할에 있던 리뷰 > 새 리뷰
    labeled = set()
    if SAMPLE.exists():
        labeled = set(pd.read_csv(SAMPLE, dtype=str).review_id)
    df["_pri"] = np.where(df.review_id.isin(labeled), 0, np.where(df.fsplit.notna(), 1, 2))
    # 묶음의 분할: 묶음 안에 test 리뷰가 하나라도 있으면 test, 아니면 valid, 아니면 train (같은 문장이 두 분할에 걸치지 않게)
    rank = {"test": 0, "valid": 1, "train": 2}
    df["_r"] = df.fsplit.map(rank).fillna(2)
    df["split"] = df.groupby("key")._r.transform("min").map({v: k for k, v in rank.items()})
    df = df.sort_values(["key", "_pri"]).drop_duplicates("key")
    log["after_dedup"] = len(df)
    log["frozen_split"] = {"new_reviews_to_train": int(df.fsplit.isna().sum()),
                           "moved_by_merged_keys": int((df.fsplit.notna() & (df.fsplit != df.split)).sum()),
                           "labeled_in_test": int((df.review_id.isin(labeled) & (df.split == "test")).sum())}
    pos = pd.Series(np.arange(len(fz)), index=fz.index)        # 이전 분할 파일의 행 순서를 유지 (새 리뷰는 뒤로)
    df = df.assign(_pos=df.review_id.map(pos).fillna(len(fz))).sort_values("_pos")
    train, valid, test = (df[df.split == s] for s in ["train", "valid", "test"])
else:
    df = df.drop_duplicates("key")                            # 나머지는 1건만 유지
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
