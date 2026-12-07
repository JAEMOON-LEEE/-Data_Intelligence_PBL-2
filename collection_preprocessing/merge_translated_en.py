# 영어 리뷰의 한국어 번역문을 원본 메타데이터와 연결해 한국어 분석용 CSV를 만든다.
"""영어 리뷰 번역본을 한국어 전처리 형식으로 만든다 (팀 결정 12/3: 영어는 번역해 한국어 데이터와 함께 사용).

입력: ../preprocessed_en_ko.csv (영어 전처리 + text_ko 번역문), ../raw.csv (병원·주소·날짜 등 원본 메타)
출력: ../preprocessed_ko_translated.csv — preprocessed_ko.csv 와 같은 열(스키마)
      review_language 는 'en_ko' 로 표시해 번역 리뷰임을 구분한다.

번역문에도 한국어 리뷰와 똑같은 정규화·개인정보 가림·이벤트 태깅·Kiwi 문장/형태소 분석을 적용한다.
sentiment/01·04·05 단계는 이 파일이 있으면 preprocessed_ko.csv 뒤에 붙여서 쓴다.

실행: collection_preprocessing 폴더에서  python merge_translated_en.py
"""
import csv
from collections import Counter

import pandas as pd

from preprocess_ko import (
    FIELDS, analyze_reviews, compact, encode_sentences, event_type, make_kiwi,
    mask_private_identifiers, normalize, review_name_patterns, select_korean_review, source_rows,
)

ROOT_DIR = __import__("pathlib").Path(__file__).resolve().parent.parent
SRC = ROOT_DIR / "preprocessed_en_ko.csv"
RAW = ROOT_DIR / "raw.csv"
OUT = ROOT_DIR / "preprocessed_ko_translated.csv"

# 빈 번역문을 제외하고 리뷰 ID로 원본 리뷰를 찾는다.
tr = pd.read_csv(SRC, dtype=str, keep_default_na=False, usecols=["review_id", "text_ko"])
tr = tr[tr.text_ko.str.strip() != ""].set_index("review_id").text_ko
hospital_pattern, people = review_name_patterns(source_rows(RAW))
raw = {r["review_id"]: r for r in source_rows(RAW) if r["review_id"] in tr.index}
missing = sorted(set(tr.index) - set(raw))
assert not missing, f"raw.csv 에 없는 번역 리뷰 {len(missing)}건: {missing[:3]}"

rows, skipped = [], Counter()
for rid, ko in tr.items():
    row = {k: raw[rid].get(k, "") for k in FIELDS}
    text = normalize(ko.replace("[PII]", "[개인정보]"))
    text, _ = mask_private_identifiers(text, people.get(row["hospital_id"]), hospital_pattern)
    kind, reason = select_korean_review(text, "ko")
    if reason:
        skipped[reason] += 1
        continue
    ev = event_type(text)
    row.update(review_text=text, text_kind=kind, review_language="en_ko",
               event_mentioned="TRUE" if ev else "FALSE", event_type=ev or "NULL")
    rows.append(row)

# 한국어 형태소 분석기로 번역문을 처리해 문장과 토큰 정보를 구성한다.
kiwi = make_kiwi(2)
texts = dict.fromkeys(r["review_text"] for r in rows if r["text_kind"] == "ko_text")
enc = {}
for text, sents in analyze_reviews(kiwi, texts, hospital_pattern):
    m, c = encode_sentences(text, sents)
    enc[text] = compact(m), compact(c)
with OUT.open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    w.writeheader()
    for r in rows:
        m, c = enc[r["review_text"]] if r["text_kind"] == "ko_text" else ("[]", "[]")
        w.writerow({**r, "morphs_by_sentence": m, "content_tokens_by_sentence": c})
print(f"번역 {len(tr)}건 → 저장 {len(rows)}건 ({dict(Counter(r['text_kind'] for r in rows))}), 제외 {dict(skipped)}")
print("저장:", OUT)
