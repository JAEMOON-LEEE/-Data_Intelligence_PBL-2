"""[2단계] 약한 라벨 + 중복 제거 + train/valid/test 분할 (성형외과·피부과 수집본 기준)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
# 약한 라벨 기준: 사이트 AI 점수 4.0 미만 = 부정, 4.5 이상 = 긍정, 그 사이는 제외.
NEG_T, POS_T = 4.0, 4.5
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
# 고정 분할 파일. 있으면 이전 분할을 그대로 써서 사람 라벨 표본이 test에 남게 한다.
FROZEN = HERE / "split_frozen.parquet"
SAMPLE = HERE.parent / "data" / "labeling" / "human_label_sample.csv"

tok = pd.read_parquet(OUT / "tokens.parquet")
score = pd.read_csv(HERE.parent / "raw.csv", usecols=["review_id", "review_ai_score", "department"], dtype={"review_id": str})
df = tok.merge(score, on="review_id", how="inner")
log = {"rows_joined": len(df)}
# 라벨: 1 = 부정, 0 = 긍정, -1 = 중간대(제외).
df["label"] = np.where(df.review_ai_score < NEG_T, 1, np.where(df.review_ai_score >= POS_T, 0, -1))
log["excluded_middle(4.0<=s<4.5)"] = int((df.label == -1).sum())
df = df[df.label >= 0]
# 토큰열이 같은 리뷰는 같은 글로 본다 (중복 제거의 기준 키).
df["key"] = df.tokens.map(" ".join)
log["empty_tokens_dropped"] = int((df.key == "").sum())
df = df[df.key != ""]
log["before_dedup"] = len(df)
# 같은 토큰열인데 라벨이 갈리는 경우는 정답을 정할 수 없어 통째로 뺀다.
conflict = df.groupby("key").label.nunique()
conflict_keys = set(conflict[conflict > 1].index)
log["conflicting_keys_dropped"] = len(conflict_keys)
df = df[~df.key.isin(conflict_keys)]
# 중복 건수를 남겨 두어 '중복 포함 test' 보조 채점에 쓴다.
df["n_copies"] = df.groupby("key").key.transform("size")

# (가) 고정 분할이 있을 때: 기존 분할을 유지하고 새로 수집된 리뷰만 train에 넣는다.
if FROZEN.exists():
    fz = pd.read_parquet(FROZEN).set_index("review_id").split
    df["fsplit"] = df.review_id.map(fz)
    labeled = set()
    if SAMPLE.exists():
        labeled = set(pd.read_csv(SAMPLE, dtype=str).review_id)
    # 중복 중 남길 1건의 우선순위: 사람 라벨 표본 > 기존 분할에 있던 리뷰 > 새 리뷰.
    df["_pri"] = np.where(df.review_id.isin(labeled), 0, np.where(df.fsplit.notna(), 1, 2))
    # 같은 토큰열이 여러 분할에 걸치면 test > valid > train 순으로 한쪽에 모아 누출을 막는다.
    rank = {"test": 0, "valid": 1, "train": 2}
    df["_r"] = df.fsplit.map(rank).fillna(2)
    df["split"] = df.groupby("key")._r.transform("min").map({v: k for k, v in rank.items()})
    df = df.sort_values(["key", "_pri"]).drop_duplicates("key")
    log["after_dedup"] = len(df)
    log["frozen_split"] = {"new_reviews_to_train": int(df.fsplit.isna().sum()),
                           "moved_by_merged_keys": int((df.fsplit.notna() & (df.fsplit != df.split)).sum()),
                           "labeled_in_test": int((df.review_id.isin(labeled) & (df.split == "test")).sum())}
    # 행 순서를 고정 분할과 같게 맞춘다 (저장해 둔 예측 확률 npz와 순서가 일치해야 함).
    pos = pd.Series(np.arange(len(fz)), index=fz.index)
    df = df.assign(_pos=df.review_id.map(pos).fillna(len(fz))).sort_values("_pos")
    train, valid, test = (df[df.split == s] for s in ["train", "valid", "test"])
# (나) 처음 실행할 때: 중복 제거 후 80/10/10 층화 분할 (seed 고정).
else:
    df = df.drop_duplicates("key")
    log["after_dedup"] = len(df)
    train, tmp = train_test_split(df, test_size=0.2, stratify=df.label, random_state=SEED)
    valid, test = train_test_split(tmp, test_size=0.5, stratify=tmp.label, random_state=SEED)
pd.concat([train.assign(split="train"), valid.assign(split="valid"), test.assign(split="test")])[
    ["review_id", "label", "split", "department", "n_copies"]].to_parquet(OUT / "split_ids.parquet", index=False)
# 분할·라벨·진료과별 건수를 split_log.json에 남긴다.
log["split_sizes"] = {"train": len(train), "valid": len(valid), "test": len(test)}
log["neg_by_split"] = {k: int(v.label.sum()) for k, v in [("train", train), ("valid", valid), ("test", test)]}
log["test_by_department"] = {d: {"n": len(g), "neg": int(g.label.sum())} for d, g in test.groupby("department")}
log["test_with_copies"] = {"n": int(test.n_copies.sum()), "neg": int(test.n_copies[test.label == 1].sum())}
(OUT / "split_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(log, ensure_ascii=False, indent=1))
