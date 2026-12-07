# 감성 분석에 사용할 본문과 토큰에서 이름을 가리고 Parquet으로 저장한다.
"""[1단계] 이름 마스킹 + 모델 입력 파일 만들기 (성형외과·피부과 수집본)."""
import json
from pathlib import Path

import pandas as pd

from mask_names import mask_text, mask_tokens

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

# 원본과 영어 번역본을 읽어 마스킹할 본문을 구성한다.
raw = pd.read_csv(HERE.parent / "raw.csv", dtype=str, keep_default_na=False,
                  usecols=["review_id", "review_text", "department"])
raw["review_text"] = raw.review_text.where(raw.review_text != "NULL", "")
# 영어 리뷰는 번역본(preprocessed_en_ko.csv 의 text_ko)으로 바꿔 한국어 리뷰와 같이 쓴다 (팀 결정 12/3).
# 영어 전처리의 [PII] 표시는 한국어 전처리와 같은 [개인정보] 로 맞춘다.
tr_path = HERE.parent / "preprocessed_en_ko.csv"
n_translated = 0
if tr_path.exists():
    tr = pd.read_csv(tr_path, dtype=str, keep_default_na=False, usecols=["review_id", "text_ko"])
    tr = tr[tr.text_ko.str.strip() != ""].set_index("review_id").text_ko.str.replace("[PII]", "[개인정보]", regex=False)
    hit = raw.review_id.isin(tr.index)
    raw.loc[hit, "review_text"] = raw.loc[hit, "review_id"].map(tr)
    n_translated = int(hit.sum())
    print("번역문으로 바꾼 영어 리뷰", n_translated, "건")
m = raw.review_text.map(mask_text)
raw["review_text"], raw["names"] = m.str[0], m.str[1]

# 한국어 전처리 결과에 이름 정보를 연결해 모델 입력 토큰에서도 이름을 가린다.
pre = pd.read_csv(HERE.parent / "preprocessed_ko.csv", dtype=str, keep_default_na=False,
                  usecols=["review_id", "content_tokens_by_sentence"])
_tr = HERE.parent / "preprocessed_ko_translated.csv"   # 번역한 영어 리뷰 (collection_preprocessing/merge_translated_en.py)
if _tr.exists():
    pre = pd.concat([pre, pd.read_csv(_tr, dtype=str, keep_default_na=False,
                                      usecols=["review_id", "content_tokens_by_sentence"])], ignore_index=True)
pre["tokens"] = pre.content_tokens_by_sentence.map(lambda x: [t for s in json.loads(x) for t in s] if x else [])
pre = pre.merge(raw[["review_id", "names"]], on="review_id", how="left")
pre["names"] = pre.names.apply(lambda v: v if isinstance(v, list) else [])
before = pre.tokens.map(len).sum()
pre["tokens"] = [mask_tokens(t, n) for t, n in zip(pre.tokens, pre.names)]

pre[["review_id", "tokens"]].to_parquet(OUT / "tokens.parquet", index=False)
raw[["review_id", "review_text", "department"]].to_parquet(OUT / "text_masked.parquet", index=False)
log = {"raw_rows": len(raw), "pre_rows": len(pre), "translated_en": n_translated,
       "reviews_masked": int((raw.names.map(len) > 0).sum()),
       "names_masked": int(raw.names.map(len).sum()),
       "tokens_removed": int(before - pre.tokens.map(len).sum())}
(OUT / "mask_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
print(log)
