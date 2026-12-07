# 요약 명령이 공유하는 CSV 열 정의, 파일 해시 계산, CSV 입출력을 제공한다.
"""CSV I/O shared by the document summary commands."""

import csv
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
LANGUAGES = ("ko", "en")
EXTRACT_COLUMNS = {"TextRank": "textrank_summary", "TextRank+MMR": "textrank_mmr_summary"}
GENERATIVE_MODELS = {"ko": "KoBART (수정)", "en": "BART (수정)"}
GENERATIVE_COLUMNS = {"ko": "review_kobart_summary", "en": "amazon_bart_summary"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        require(reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)), f"Invalid CSV header: {path}")
        rows = list(reader)
        require(all(None not in row and None not in row.values() for row in rows), f"Invalid CSV width: {path}")
        return rows


def index_rows(rows, *fields):
    indexed = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        require(key not in indexed, f"Duplicate key: {key}")
        indexed[key] = row
    return indexed


# 임시 파일에 기록하고 저장이 완료되면 대상 CSV를 교체한다.
def save_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", delete=False, dir=path.parent, encoding="utf-8-sig", newline=""
    ) as stream:
        stage = Path(stream.name)
    try:
        with stage.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        stage.replace(path)
    finally:
        stage.unlink(missing_ok=True)
