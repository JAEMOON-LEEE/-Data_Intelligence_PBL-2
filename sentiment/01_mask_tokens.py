"""[1단계] 이름 마스킹 + 모델 입력 파일 만들기 (성형외과·피부과 수집본)."""
import json
from pathlib import Path

import pandas as pd

from mask_names import mask_text, mask_tokens

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

raw = pd.read_csv(HERE.parent / "raw.csv", dtype=str, keep_default_na=False,
                  usecols=["review_id", "review_text", "department"])
raw["review_text"] = raw.review_text.where(raw.review_text != "NULL", "")
m = raw.review_text.map(mask_text)
raw["review_text"], raw["names"] = m.str[0], m.str[1]

pre = pd.read_csv(HERE.parent / "preprocessed_ko.csv", dtype=str, keep_default_na=False,
                  usecols=["review_id", "content_tokens_by_sentence"])
pre["tokens"] = pre.content_tokens_by_sentence.map(lambda x: [t for s in json.loads(x) for t in s] if x else [])
pre = pre.merge(raw[["review_id", "names"]], on="review_id", how="left")
pre["names"] = pre.names.apply(lambda v: v if isinstance(v, list) else [])
before = pre.tokens.map(len).sum()
pre["tokens"] = [mask_tokens(t, n) for t, n in zip(pre.tokens, pre.names)]

pre[["review_id", "tokens"]].to_parquet(OUT / "tokens.parquet", index=False)
raw[["review_id", "review_text", "department"]].to_parquet(OUT / "text_masked.parquet", index=False)
log = {"raw_rows": len(raw), "pre_rows": len(pre),
       "reviews_masked": int((raw.names.map(len) > 0).sum()),
       "names_masked": int(raw.names.map(len).sum()),
       "tokens_removed": int(before - pre.tokens.map(len).sum())}
(OUT / "mask_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
print(log)
