"""[1단계] 이름 마스킹 + 모델 입력 파일 만들기 (성형외과·피부과 수집본)."""
import json
from pathlib import Path

import pandas as pd

from mask_names import mask_text, mask_tokens

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

# 원문(raw.csv)에서 리뷰 본문만 읽는다. 문자열 'NULL'은 빈 본문으로 본다.
raw = pd.read_csv(HERE.parent / "raw.csv", dtype=str, keep_default_na=False,
                  usecols=["review_id", "review_text", "department"])
raw["review_text"] = raw.review_text.where(raw.review_text != "NULL", "")
# 본문 속 의료진·직원 이름을 [이름]으로 가리고, 가린 이름 목록을 따로 보관한다.
m = raw.review_text.map(mask_text)
raw["review_text"], raw["names"] = m.str[0], m.str[1]

# 전처리본의 문장별 토큰을 리뷰 하나의 토큰 리스트로 편다.
pre = pd.read_csv(HERE.parent / "preprocessed_ko.csv", dtype=str, keep_default_na=False,
                  usecols=["review_id", "content_tokens_by_sentence"])
pre["tokens"] = pre.content_tokens_by_sentence.map(lambda x: [t for s in json.loads(x) for t in s] if x else [])
# 본문에서 찾은 이름과 같은 토큰(성 포함·제외 형태)을 토큰열에서도 지운다.
pre = pre.merge(raw[["review_id", "names"]], on="review_id", how="left")
pre["names"] = pre.names.apply(lambda v: v if isinstance(v, list) else [])
before = pre.tokens.map(len).sum()
pre["tokens"] = [mask_tokens(t, n) for t, n in zip(pre.tokens, pre.names)]

# 모델 입력 저장: tokens(KNU·TF-IDF용), text_masked(KoELECTRA·KoBERT용). 원문이라 저장소에는 올리지 않는다.
pre[["review_id", "tokens"]].to_parquet(OUT / "tokens.parquet", index=False)
raw[["review_id", "review_text", "department"]].to_parquet(OUT / "text_masked.parquet", index=False)
# 마스킹 전후 건수 기록 (보고서의 전처리 건수 표에 사용).
log = {"raw_rows": len(raw), "pre_rows": len(pre),
       "reviews_masked": int((raw.names.map(len) > 0).sum()),
       "names_masked": int(raw.names.map(len).sum()),
       "tokens_removed": int(before - pre.tokens.map(len).sum())}
(OUT / "mask_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
print(log)
