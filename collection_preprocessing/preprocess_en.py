# 영어 리뷰를 선별하고 개인정보를 마스킹해 모델용 본문과 토큰을 만든다.
"""Prepare the English review CSV in the column order of the previous English dataset."""

import argparse
import csv
import html
import json
import os
import re
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path

import regex
import spacy
from lingua import Language, LanguageDetectorBuilder

from preprocess_emoji import SOURCE_DEPARTMENTS, normalize, restrict_output, sha256_file
from preprocess_ko import (
    EMAIL_ADDRESS, event_type, is_advertisement, mask_private_identifiers,
    review_name_patterns, timestamp,
)


ROOT = Path(__file__).resolve().parent
FIELDS = (
    "review_id", "hospital_id", "hospital_name", "department", "address", "review_date",
    "event_mentioned", "event_type", "review_ai_score", "was_mixed_language", "n_words",
    "text_model", "text_clean",
)
SOURCE_REQUIRED = set(FIELDS[:9]) | {"review_text", "review_language"}
HANGUL = regex.compile(r"\p{Script=Hangul}")
HANGUL_RUN = regex.compile(r"\p{Script=Hangul}+")
LETTER = regex.compile(r"\p{L}")
ASCII_LETTER = re.compile(r"[A-Za-z]")
EN_WORD_PRESENT = re.compile(r"[A-Za-z]{2}")
LEADING_NOISE = regex.compile(r"^(?:(?!\[PII\])[\p{P}\p{S}\p{M}\p{Cf}\s])+")
PII = re.compile(r"\[(?:개인정보|PII)\]", re.I)
HEALTH_MARKER = re.compile(r"\[건강정보\]")
LINKS = re.compile(r"https?://\S+|www\.\S+", re.I)
EXCESS_PUNCTUATION = re.compile(r"([.!?])\1{3,}")
NEGATIONS = {"no", "not", "nor", "never"}
ENGLISH_PRIVATE_NAME = re.compile(
    r"(?P<label>(?i:my name is|patient name\s*[:=]|guardian name\s*[:=])\s+)"
    r"[A-Z][a-z]+(?:['’-][A-Z]?[a-z]+)?\s+[A-Z][a-z]+(?:['’-][A-Z]?[a-z]+)?\b"
)
ENGLISH_CONTACT = re.compile(
    r"(?P<label>(?:my\s+(?:phone(?:\s+number)?|number)|(?:patient\s+)?(?:phone|mobile|tel|telephone))\s*"
    r"(?:is\s+|[:=]\s*))(?:\+\d{1,3}[ .-]?)?(?:\(\d{2,4}\)|\d{2,4})[ .-]?"
    r"\d{3,4}[ .-]\d{4}(?!\d)", re.I
)


def blank_null(value):
    return "" if not value or value == "NULL" else value


def make_english_filter():
    """Use the same local English selection as the language count when the source lacks labels."""
    pictograph = regex.compile(
        r"[#*0-9]\ufe0f?\u20e3|\p{Regional_Indicator}|\p{Emoji_Presentation}|\p{Extended_Pictographic}"
    )
    short_english = re.compile(
        r"[\W_]*(?:(?:very\s+)?(?:good|great|nice|friendly|kind|helpful|bad|poor)|"
        r"amazing|awesome|outstanding|horrible|terrible|awful|thanks|thank\s+you|"
        r"good\s+job|the\s+best|not\s+bad|loved\s+it)[\W_]*", re.I
    )
    detector = LanguageDetectorBuilder.from_all_languages().with_minimum_relative_distance(0.08).build()

    def is_english(text):
        text = pictograph.sub(" ", unicodedata.normalize("NFKC", text))
        text = EMAIL_ADDRESS.sub(" ", LINKS.sub(" ", text))
        letters = LETTER.findall(text)
        if not letters or sum(bool(HANGUL.fullmatch(char)) for char in letters) * 2 >= len(letters):
            return False
        return bool(short_english.fullmatch(text)) or detector.detect_language_of(text) == Language.ENGLISH

    return is_english


def mask_english_body(body, people=None, hospitals=None):
    text = normalize(unicodedata.normalize("NFKC", html.unescape(body)))
    mixed = bool(HANGUL.search(text))
    text, masks = mask_private_identifiers(text, people, hospitals)
    text, names = ENGLISH_PRIVATE_NAME.subn(r"\g<label>[PII]", text)
    text, phones = ENGLISH_CONTACT.subn(r"\g<label>[PII]", text)
    text = HEALTH_MARKER.sub(" ", PII.sub("[PII]", text))
    masks["name"] += names
    masks["phone"] += phones
    return text, masks, mixed


def model_text(text):
    def remove_mixed_segment(match):
        left = text[match.start() - 1:match.start()] if match.start() else ""
        right = text[match.end():match.end() + 1]
        return " " if left.isalnum() and right.isalnum() else ""

    text = HANGUL_RUN.sub(remove_mixed_segment, text)
    text = " ".join(EXCESS_PUNCTUATION.sub(r"\1\1\1", text).split())
    text = LEADING_NOISE.sub("", text).strip()
    return text


def word_count(text):
    return sum(bool(ASCII_LETTER.search(part)) for part in PII.sub(" ", text).split())


def clean_tokens(doc):
    words = []
    for token in doc:
        lemma = token.lemma_.strip().lower() or token.lower_
        if lemma in ("n't", "n’t"):
            lemma = "not"
        if lemma in NEGATIONS or (not token.is_space and not token.is_punct and not token.is_stop and LETTER.search(lemma)):
            words.append(lemma)
    return " ".join(words)


# 원본 CSV에서 대상 리뷰를 판별하고 변환한 행을 순서대로 제공한다.
def selected_rows(source, report, hospital_pattern=None, people_by_hospital=None):
    is_english = make_english_filter()
    review_ids = set()
    same_place_date_body = set()
    with source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if reader.fieldnames is None or not SOURCE_REQUIRED <= set(reader.fieldnames):
            raise ValueError("영어 전처리에 필요한 원본 컬럼이 없습니다")
        for index, raw in enumerate(reader, 1):
            report["input_rows"] += 1
            if None in raw or None in raw.values() or raw["department"] not in SOURCE_DEPARTMENTS:
                raise ValueError(f"원본 행 형식 오류 ({index})")
            raw_body = blank_null(raw["review_text"]).strip()
            if not raw_body:
                report["empty_body"] += 1
                continue
            language = blank_null(raw["review_language"])
            if language not in ("", "en") or not is_english(raw_body):
                report["non_english"] += 1
                continue
            report["english_selected"] += 1
            people = people_by_hospital.get(raw["hospital_id"]) if people_by_hospital else None
            masked_body, masks, mixed = mask_english_body(raw_body, people, hospital_pattern)
            text = model_text(masked_body)
            if not EN_WORD_PRESENT.search(PII.sub(" ", text)):
                report["no_english_after_cleaning"] += 1
                continue
            review_id = blank_null(raw["review_id"])
            hospital_id = blank_null(raw["hospital_id"])
            if not review_id or not hospital_id:
                raise ValueError(f"필수 리뷰·병원 ID 결측 ({index})")
            date = blank_null(raw["review_date"])
            key = (hospital_id, date, raw["review_text"])
            if review_id in review_ids or (date and key in same_place_date_body):
                report["duplicates"] += 1
                continue
            review_ids.add(review_id)
            if date:
                same_place_date_body.add(key)
            if is_advertisement(masked_body):
                report["advertising"] += 1
                continue
            metadata = {column: blank_null(raw[column]) for column in FIELDS[:9]}
            if metadata["review_ai_score"]:
                metadata["review_ai_score"] = str(float(metadata["review_ai_score"]))
            event = event_type(masked_body)
            metadata["event_mentioned"], metadata["event_type"] = ("True", event) if event else ("False", "")
            report["mixed_language"] += mixed
            report["masked_rows"] += bool(+masks)
            report["name_masked_rows"] += bool(masks["name"])
            report["name_masks"] += masks["name"]
            yield {**metadata, "was_mixed_language": str(mixed), "n_words": str(word_count(text)), "text_model": text}


def verify(path, expected):
    with path.open("rb") as stream:
        if stream.read(3) != b"\xef\xbb\xbf":
            raise ValueError("UTF-8-SIG 인코딩 확인 실패")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("첨부본과 저장 컬럼 순서 불일치")
        rows = list(reader)
    if rows != expected or len({row["review_id"] for row in rows}) != len(rows):
        raise ValueError("저장 행 검증 실패")
    if any(
        not row["text_model"] or HANGUL.search(row["text_model"])
        or int(row["n_words"]) != word_count(row["text_model"])
        or PII.search(row["text_clean"])
        for row in rows
    ):
        raise ValueError("영어 본문·단어 수·가림표시 검증 실패")
    if any(
        (row["event_mentioned"] == "True" and row["event_type"] not in {"할인", "프로모션", "기타"})
        or (row["event_mentioned"] != "True" and (row["event_mentioned"], row["event_type"]) != ("False", ""))
        for row in rows
    ):
        raise ValueError("영어 이벤트 열 검증 실패")


def run(source, output):
    if source.resolve() == output.resolve():
        raise ValueError("원본과 영어 전처리 결과의 경로가 같습니다")
    source_digest = sha256_file(source)
    report = Counter(advertising=0)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames is None or not SOURCE_REQUIRED <= set(reader.fieldnames):
            raise ValueError("영어 전처리에 필요한 원본 컬럼이 없습니다")
        hospital_pattern, people_by_hospital = review_name_patterns(reader)
    rows = list(selected_rows(source, report, hospital_pattern, people_by_hospital))
    if not rows:
        raise ValueError("저장할 영어 리뷰가 없습니다")
    nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
    docs = nlp.pipe((PII.sub(" ", row["text_model"]) for row in rows), batch_size=64)
    for row, doc in zip(rows, docs, strict=True):
        row["text_clean"] = clean_tokens(doc)
    if report["input_rows"] != report["empty_body"] + report["non_english"] + report["english_selected"]:
        raise ValueError("원본 분류 건수 불일치")
    if report["english_selected"] != len(rows) + report["no_english_after_cleaning"] + report["duplicates"] + report["advertising"]:
        raise ValueError("영어 선별 건수 불일치")
    temp = None
    try:
        with tempfile.NamedTemporaryFile(prefix=f".{output.name}.", suffix=".tmp", dir=output.parent, delete=False) as stream:
            temp = Path(stream.name)
        restrict_output(temp)
        with temp.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        verify(temp, rows)
        if sha256_file(source) != source_digest:
            raise ValueError("처리 중 원본이 변경되었습니다")
        try:
            os.link(temp, output)
        except FileExistsError:
            if sha256_file(output) != sha256_file(temp):
                raise FileExistsError(f"다른 결과 파일이 이미 있습니다: {output}") from None
        verify(output, rows)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return {
        **dict(report), "output": str(output.resolve()), "saved": len(rows), "columns": len(FIELDS),
        "by_department": dict(Counter(row["department"] for row in rows)),
        "hospitals": len({row["hospital_id"] for row in rows}),
        "events": dict(Counter(row["event_type"] or "미언급" for row in rows)),
        "input_sha256": source_digest,
        "output_sha256": sha256_file(output),
        "script_sha256": sha256_file(Path(__file__)),
        "shared_preprocess_sha256": sha256_file(ROOT / "preprocess_ko.py"),
        "shared_source_sha256": sha256_file(ROOT / "preprocess_emoji.py"),
        "empty_text_clean": sum(not row["text_clean"] for row in rows),
        "missing_event_mentioned": sum(not row["event_mentioned"] for row in rows),
        "verified": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "raw.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "preprocessed_en.csv")
    parser.add_argument("--log", type=Path, default=ROOT / "preprocess_en_log.jsonl")
    args = parser.parse_args()
    if len({path.resolve() for path in (args.input, args.output, args.log)}) != 3:
        raise ValueError("원본·결과·로그에 서로 다른 파일 경로를 지정하세요")
    started_at = timestamp()
    result = run(args.input, args.output)
    result.update(started_at=started_at, finished_at=timestamp(), status="verified")
    with args.log.open("a", encoding="utf-8", newline="\n") as log:
        log.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
        log.flush()
        os.fsync(log.fileno())
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
