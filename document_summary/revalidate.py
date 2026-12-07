# 고정된 참조 요약과 AI 검토 기록의 무결성을 검사한다.
"""Check the frozen v2 references and their AI validation records."""

import json
import math
from collections import Counter

from finalize import HERE, LANGUAGES, file_hash, index_rows, read_csv, require

REFERENCE_DIR = HERE / "reference_validation_v2"
EXPECTED_COUNTS = {"ko": (50, 1733), "en": (24, 61)}
DECISIONS = {"그대로 채택": "keep", "표현만 수정": "style", "내용 수정": "content"}


# 잠금 파일의 해시와 참조·검토 자료의 일치 여부를 확인한다.
def verify_references():
    lock = json.loads((REFERENCE_DIR / "v2_reference_lock.json").read_text(encoding="utf-8"))
    log = json.loads((REFERENCE_DIR / "validation_run.json").read_text(encoding="utf-8"))
    for name, expected in log["sha256"].items():
        require(file_hash(REFERENCE_DIR / name) == expected, f"Changed validation file: {name}")
    totals = index_rows(read_csv(REFERENCE_DIR / "validation_counts.csv"), "language")
    by_language = {}
    for lang in LANGUAGES:
        path = REFERENCE_DIR / f"reference_summaries_{lang}.csv"
        require(file_hash(path) == lock["sha256"][lang], f"Changed v2 references: {lang}")
        refs = index_rows(read_csv(path), "hospital_id")
        audit = index_rows(read_csv(REFERENCE_DIR / f"validation_audit_{lang}.csv"), "hospital_id")
        n, reviews = EXPECTED_COUNTS[lang]
        require(len(refs) == n and refs.keys() == audit.keys(), f"Reference hospital mismatch: {lang}")
        require(sum(int(row["input_review_count"]) for row in refs.values()) == reviews, f"Review count mismatch: {lang}")
        decision_fields = ("decision_1", "decision_2")
        evidence_fields = ("review_ids_1", "review_ids_2")
        if "decision_1" not in next(iter(audit.values())):
            # Earlier v2 archives used lettered columns for the same two decisions.
            decision_fields = ("reviewer_A", "reviewer_B")
            evidence_fields = ("review_ids_A", "review_ids_B")
        decisions = Counter()
        agreements = 0
        for key, row in refs.items():
            record = audit[key]
            first, second = (record[field] for field in decision_fields)
            require(
                row["reference_version"] == "v2" and row["language"] == record["language"] == lang
                and row["input_review_count"] == record["input_review_count"]
                and row["source_review_ids_sha256"] == record["input_ids_sha256"]
                and row["validation_decision"] == record["final_decision"]
                and row["validation_status"] == record["status"]
                and row["reference_summary"].strip()
                and first in DECISIONS and second in DECISIONS
                and all(json.loads(record[field]) for field in evidence_fields)
                and json.loads(record["claims_and_evidence"]),
                f"Invalid v2 audit link: {lang}/{key[0]}",
            )
            same = first == second
            require(int(record["initial_agreement"]) == same, f"Incorrect initial agreement: {lang}/{key[0]}")
            agreements += same
            decisions[DECISIONS[record["final_decision"]]] += 1
        retained = decisions["keep"] + decisions["style"]
        totals_row = totals[lang,]
        expected = {"references": n, "reviews": reviews, "initial_agreements": agreements,
                    "content_retained": retained, "initial_agreement_rate": agreements / n,
                    "content_retention_rate": retained / n,
                    **{k: decisions[k] for k in DECISIONS.values()}}
        require(all(math.isclose(float(totals_row[k]), v) for k, v in expected.items()), f"Audit totals mismatch: {lang}")
        by_language[lang] = refs
    return by_language
