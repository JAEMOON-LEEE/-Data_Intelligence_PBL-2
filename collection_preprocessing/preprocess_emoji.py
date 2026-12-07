# 원본 CSV에서 이모지 전용 리뷰를 선별·정규화해 별도 CSV로 저장한다.
"""원본 리뷰에서 이모지 전용 반응을 선별해 별도 CSV로 저장한다."""

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import tempfile
import unicodedata
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import regex

csv.field_size_limit(128 * 1024 * 1024)
ROOT = Path(__file__).resolve().parent
SCHEMA_PATH = ROOT / "preprocess_schema.json"
if not SCHEMA_PATH.is_file():
    SCHEMA_PATH = ROOT / "전처리" / SCHEMA_PATH.name
SCHEMA = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
SOURCE_FIELDS = list(SCHEMA["columns"])[:12]
SOURCE_DEPARTMENTS = frozenset(SCHEMA["source_departments"])
CONTROLS = regex.compile(r"[\p{Cc}\u200b\u2060\ufeff\u00ad\u202a-\u202e\u2066-\u2069]")
HSPACE = regex.compile(r"[^\S\n]+")
MASK = re.compile(r"\[(?:개인정보|건강정보)\]")
EMOJI_SEQUENCE = (
    r"[#*0-9]\ufe0f?\u20e3|\p{Regional_Indicator}{2}|"
    r"\p{Extended_Pictographic}(?:\ufe0f|\p{Emoji_Modifier}|[\U000e0020-\U000e007f])*"
    r"(?:\u200d\p{Extended_Pictographic}(?:\ufe0f|\p{Emoji_Modifier})*)*"
)
EMOJI = regex.compile(EMOJI_SEQUENCE)
# Korean reviews also use ~ and ^^ around emoji.
DECORATION = regex.compile(r"[\s\p{P}~^]*")
FIELDS = [*SOURCE_FIELDS, "morphs_by_sentence", "content_tokens_by_sentence"]
KST = timezone(timedelta(hours=9))


def is_emoji_only(text):
    """Require at least one emoji. Spaces, punctuation, ~ and ^ may surround it."""
    remaining, count = EMOJI.subn("", MASK.sub(" ", text))
    return count > 0 and DECORATION.fullmatch(remaining) is not None


def sha256_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def normalize(text):
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    # Preserve line breaks and the ZWJ/variation selectors in composed emoji.
    lines = (HSPACE.sub(" ", CONTROLS.sub(" ", line)).strip() for line in text.split("\n"))
    return "\n".join(lines).strip()


def restrict_output(path):
    if os.name != "nt":
        path.chmod(0o600)
        return
    account = subprocess.check_output(["whoami.exe", "/user", "/fo", "csv", "/nh"])
    sid = re.search(rb"\bS-1-(?:\d+-)+\d+\b", account)
    if sid is None:
        raise OSError("Windows account SID is unavailable")
    subprocess.run(
        ["icacls.exe", str(path), "/inheritance:r", "/grant:r", f"*{sid[0].decode('ascii')}:(F)"],
        check=True, capture_output=True,
    )


def source_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        if next(reader, None) != SOURCE_FIELDS:
            raise ValueError("Unexpected input header")
        for n, cells in enumerate(reader, 1):
            if len(cells) != len(SOURCE_FIELDS):
                raise ValueError(f"Source row {n} has a wrong field count")
            row = dict(zip(SOURCE_FIELDS, cells))
            if any(not row[key].strip() or row[key].upper() == "NULL" for key in ("review_id", "hospital_id")):
                raise ValueError(f"Source row {n} lacks an ID")
            if row["department"] not in SOURCE_DEPARTMENTS:
                raise ValueError(f"Source row {n} has a department outside the new dataset")
            yield row


# 출력의 스키마와 이모지 전용 판정이 일치하는지 검사한다.
def verify_emoji_csv(path):
    departments = Counter()
    ids = set()
    with path.open("rb") as binary:
        if binary.read(3) != b"\xef\xbb\xbf":
            raise ValueError("Missing UTF-8 BOM")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != FIELDS:
            raise ValueError("Unexpected emoji output header")
        for n, row in enumerate(reader, 1):
            if None in row or None in row.values() or any(
                row[key] in ("", "NULL") for key in ("review_id", "hospital_id", "hospital_name", "collected_at")
            ):
                raise ValueError(f"Malformed emoji record at row {n}")
            if row["review_id"] in ids or row["department"] not in SOURCE_DEPARTMENTS:
                raise ValueError(f"Duplicate ID or invalid department at row {n}")
            if row["review_language"] != "emoji" or not is_emoji_only(row["review_text"]):
                raise ValueError(f"Non-emoji review at row {n}")
            if (row["event_mentioned"], row["event_type"]) != ("FALSE", "NULL") or any(
                row[key] != "[]" for key in ("morphs_by_sentence", "content_tokens_by_sentence")
            ):
                raise ValueError(f"Invalid derived fields at row {n}")
            ids.add(row["review_id"])
            departments[row["department"]] += 1
    n = len(ids)
    return {"rows": n, "columns": len(FIELDS), "duplicate_ids": 0, "missing_required": 0,
            "sentences": 0, "morphemes": 0, "kinds": {"reaction_only": n} if n else {},
            "departments": dict(departments), "languages": {"emoji": n} if n else {},
            "events": {"미언급": n} if n else {}, "protected_hospital_mentions": 0}


def run(source, output):
    if source.resolve() == output.resolve():
        raise ValueError("원본과 결과 경로는 서로 달라야 합니다.")
    input_hash = sha256_file(source)
    input_rows = 0
    excluded = {"duplicate": 0, "not_emoji_only": 0}
    seen = {}
    temp = None
    saved = 0
    try:
        with tempfile.NamedTemporaryFile(prefix=output.name + ".", suffix=".tmp", dir=output.parent, delete=False) as stream:
            temp = Path(stream.name)
        restrict_output(temp)
        with temp.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            for row in source_rows(source):
                input_rows += 1
                rid = row["review_id"]
                signature = hashlib.sha256(json.dumps(list(row.values()), ensure_ascii=False).encode()).digest()
                if rid in seen:
                    if signature != seen[rid]:
                        raise ValueError(f"Conflicting source records for ID {rid!r}")
                    excluded["duplicate"] += 1
                    continue
                seen[rid] = signature
                text = normalize(row["review_text"])
                if not is_emoji_only(text):
                    excluded["not_emoji_only"] += 1
                    continue
                record = dict(row, review_text=text, review_language="emoji",
                              event_mentioned="FALSE", event_type="NULL",
                              morphs_by_sentence="[]", content_tokens_by_sentence="[]")
                writer.writerow(record)
                saved += 1
            stream.flush()
            os.fsync(stream.fileno())

        validation = verify_emoji_csv(temp)
        if validation["rows"] != saved or validation["languages"].get("emoji", 0) != saved:
            raise ValueError("이모지 전용 행 검증에 실패했습니다.")
        if sha256_file(source) != input_hash:
            raise ValueError("전처리 도중 원본 CSV가 변경되었습니다.")
        output_hash = sha256_file(temp)
        try:
            os.link(temp, output)
            output_action = "created"
        except FileExistsError:
            if sha256_file(output) != output_hash:
                raise FileExistsError(f"다른 결과가 이미 있습니다. 새 --output 경로를 지정하세요. ({output})") from None
            output_action = "identical_existing"
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)

    return {
        "input_rows": input_rows,
        "saved_rows": saved,
        "excluded": excluded,
        "input_sha256": input_hash,
        "output": str(output.resolve()),
        "output_sha256": output_hash,
        "output_action": output_action,
        "validation": validation,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "raw.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "preprocessed_emoji.csv")
    parser.add_argument("--log", type=Path, default=ROOT / "preprocess_emoji_log.jsonl",
                        help="실행 결과를 누적 기록할 JSONL 파일")
    args = parser.parse_args()
    paths = [path.resolve() for path in (args.input, args.output, args.log)]
    if len(set(paths)) != 3 or (
        args.log.exists() and any(path.exists() and args.log.samefile(path) for path in (args.input, args.output))
    ):
        parser.error("원본·결과·로그에 서로 다른 파일 경로를 지정하세요")

    report = {
        "started_at": datetime.now(KST).isoformat(timespec="seconds"),
        "input": str(paths[0]),
        "output": str(paths[1]),
        "script_sha256": sha256_file(Path(__file__)),
        "schema_sha256": sha256_file(SCHEMA_PATH),
    }
    with args.log.open("a", encoding="utf-8", newline="\n") as log:
        try:
            report.update(run(args.input, args.output), status="verified")
        except BaseException as exc:
            report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            report["finished_at"] = datetime.now(KST).isoformat(timespec="seconds")
            log.write(json.dumps(report, ensure_ascii=False, separators=(",", ":")) + "\n")
            log.flush()
            os.fsync(log.fileno())
    print(json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
