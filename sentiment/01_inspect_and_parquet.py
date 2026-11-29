"""1) preprocessed_ko.csv 청크 점검  2) review_id + tokens parquet 저장.

사용: python 01_inspect_and_parquet.py  (PBL#2 폴더 기준 상대경로)
출력: out/inspect_report.json, out/tokens.parquet
"""
import json
import re
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

BASE = Path(__file__).resolve().parent.parent
SRC = BASE / "preprocessed_ko.csv"
RAW = BASE / "raw.csv"
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
CHUNK = 50_000

TAG_RE = re.compile(r"\[(개인정보|건강정보)\]")
# 흔한 한국어 불용어 후보 (lemma 기준)
STOP_CANDIDATES = ["이다", "있다", "하다", "되다", "것", "수", "등", "들", "및", "더", "그",
                   "저", "이", "그것", "때", "거", "좀", "잘", "너무", "정말", "진짜", "병원", "같다", "않다", "없다"]

# raw 텍스트(review_id → text) : 태그 원문 비교용
raw = pd.read_csv(RAW, usecols=["review_id", "review_text"], dtype=str, keep_default_na=False)
raw_map = dict(zip(raw.review_id, raw.review_text))
del raw

stats = Counter()
cols_seen = None
dtypes_seen = None
tok_freq = Counter()
tok_len1 = Counter()
text_kind = Counter()
lang = Counter()
examples = {"tag_in_review_text": [], "tag_in_tokens": [], "raw_masked_but_pre_unmasked": [],
            "empty_tokens": [], "parse_error": []}

writer = None
schema = pa.schema([("review_id", pa.string()), ("tokens", pa.list_(pa.string()))])
t0 = time.time()

for i, ch in enumerate(pd.read_csv(SRC, chunksize=CHUNK, dtype=str, keep_default_na=False)):
    if cols_seen is None:
        cols_seen = list(ch.columns)
    stats["rows"] += len(ch)
    text_kind.update(ch["text_kind"])
    lang.update(ch["review_language"])

    rt = ch["review_text"]
    morph = ch["morphs_by_sentence"]
    tagged_rt = rt.str.contains(TAG_RE)
    stats["review_text_has_tag"] += int(tagged_rt.sum())
    stats["review_text_has_개인정보"] += int(rt.str.contains("[개인정보]", regex=False).sum())
    stats["review_text_has_건강정보"] += int(rt.str.contains("[건강정보]", regex=False).sum())
    stats["morphs_has_tag"] += int(morph.str.contains(TAG_RE).sum())
    stats["morphs_has_개인정보_token"] += int(morph.str.contains('"개인정보"', regex=False).sum())
    stats["morphs_has_건강정보_token"] += int(morph.str.contains('"건강정보"', regex=False).sum())

    flat_col = []
    for rid, txt, ct in zip(ch["review_id"], rt, ch["content_tokens_by_sentence"]):
        try:
            sents = json.loads(ct) if ct else []
        except Exception:
            stats["token_parse_error"] += 1
            if len(examples["parse_error"]) < 3:
                examples["parse_error"].append(rid)
            sents = []
        flat = [t for s in sents for t in s]
        flat_col.append(flat)
        stats["sentences"] += len(sents)
        stats["tokens"] += len(flat)
        if not flat:
            stats["empty_tokens"] += 1
            if len(examples["empty_tokens"]) < 5:
                examples["empty_tokens"].append({"id": rid, "text": txt[:80]})
        tok_freq.update(flat)
        tok_len1.update(t for t in flat if len(t) == 1)
        if any(t in ("개인정보", "건강정보") for t in flat):
            stats["tokens_has_tag_word"] += 1
            if len(examples["tag_in_tokens"]) < 3:
                examples["tag_in_tokens"].append({"id": rid, "tokens": flat[:15]})
        if TAG_RE.search(txt) and len(examples["tag_in_review_text"]) < 3:
            examples["tag_in_review_text"].append({"id": rid, "text": txt[:120]})
        # raw 에는 [건강정보] 마스킹이 있는데 전처리본 텍스트에는 마스킹이 풀린 경우
        r = raw_map.get(rid)
        if r is None:
            stats["id_not_in_raw"] += 1
        else:
            r_tags = len(TAG_RE.findall(r))
            p_tags = len(TAG_RE.findall(txt))
            if r_tags > p_tags:
                stats["raw_tags_gt_pre_tags"] += 1
                if len(examples["raw_masked_but_pre_unmasked"]) < 3:
                    examples["raw_masked_but_pre_unmasked"].append({"id": rid, "raw": r[:100], "pre": txt[:100]})
            if r_tags:
                stats["raw_has_tag"] += 1

    tbl = pa.Table.from_arrays([pa.array(ch["review_id"].tolist(), pa.string()),
                                pa.array(flat_col, pa.list_(pa.string()))], schema=schema)
    if writer is None:
        writer = pq.ParquetWriter(OUT / "tokens.parquet", schema, compression="zstd")
    writer.write_table(tbl)
    print(f"chunk {i} rows={stats['rows']:,} {time.time()-t0:.0f}s", flush=True)

writer.close()

report = {
    "columns": cols_seen,
    "stats": dict(stats),
    "avg_tokens_per_review": stats["tokens"] / stats["rows"],
    "text_kind": dict(text_kind),
    "review_language": dict(lang.most_common(10)),
    "unique_tokens": len(tok_freq),
    "top50_tokens": tok_freq.most_common(50),
    "top30_len1_tokens": tok_len1.most_common(30),
    "stopword_candidates_freq": {w: tok_freq.get(w, 0) for w in STOP_CANDIDATES},
    "examples": examples,
    "parquet_mb": (OUT / "tokens.parquet").stat().st_size / 1e6,
}
(OUT / "inspect_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in report.items() if k != "examples"}, ensure_ascii=False)[:4000])
