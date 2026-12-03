"""Export the dashboard's extractive TextRank+MMR summaries as trend annotations.

Run with --points and --reviews in the project's Korean preprocessing environment.
Use --inspect to review the selected source sentences locally.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from tempfile import TemporaryDirectory

from group_models import (
    ISSUE_RX,
    REPLY_RX,
    BalancedPool,
    Span,
    canonical,
    extract_group,
    normalized,
    topic_labels,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREPROCESSING = ROOT / "collection_preprocessing"
sys.path.insert(0, str(PREPROCESSING if PREPROCESSING.is_dir() else ROOT))
import preprocess_ko as prep


KEY_FIELDS = ("진료과", "구분", "년월")
METRIC_FIELDS = ("부정률", "월리뷰수")
POINT_FIELDS = (*KEY_FIELDS, *METRIC_FIELDS, "대상", "대상건수")
REVIEW_FIELDS = (*KEY_FIELDS, *METRIC_FIELDS, "감성", "review_id", "병원", "리뷰본문")
OUTPUT_FIELDS = (*POINT_FIELDS, "요약리뷰수", "주석", "근거", "요약방식")
TARGET_SENTIMENT = {"최고": "부정", "최저": "긍정"}
EXPECTED_POINTS = {
    (department, kind)
    for department in ("성형외과", "피부과")
    for kind in TARGET_SENTIMENT
}

def read_rows(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        headers = reader.fieldnames or []
        missing = set(fields) - set(headers)
        if missing or len(headers) != len(set(headers)):
            raise ValueError(f"{path.name}: 열 이름을 확인하세요. 누락 열 {sorted(missing)}")
        for row in reader:
            if None in row or any(not (row.get(field) or "").strip() for field in fields):
                raise ValueError(f"{path.name}: {reader.line_num}행에 잘못된 열 또는 빈 필수 값이 있습니다.")
            yield {field: row[field].strip() for field in fields}


def point_key(row):
    return tuple(row[field] for field in KEY_FIELDS)


def read_points(path):
    points = {}
    rule_keys = set()
    for point in read_rows(path, POINT_FIELDS):
        key = point_key(point)
        rule_key = key[:2]
        if rule_key not in EXPECTED_POINTS or rule_key in rule_keys:
            raise ValueError(f"지원하지 않거나 중복된 지점입니다: {key}")
        month = date.fromisoformat(f"{key[2]}-01")
        if month.isoformat()[:7] != key[2]:
            raise ValueError(f"년월은 YYYY-MM 형식이어야 합니다: {key}")

        sentiment = TARGET_SENTIMENT[key[1]]
        total = int(point["월리뷰수"])
        target = int(point["대상건수"])
        if point["대상"] != f"{sentiment}리뷰" or not 0 < target <= total:
            raise ValueError(f"지점의 감성 또는 리뷰 수가 일치하지 않습니다: {key}")
        rate = Decimal(point["부정률"])
        negatives = target if sentiment == "부정" else total - target
        if not rate.is_finite() or not 0 <= rate <= 1:
            raise ValueError(f"부정률은 0~1 사이여야 합니다: {key}")
        expected = (Decimal(negatives) / total).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
        if rate != expected:
            raise ValueError(f"부정률이 월 리뷰 수 및 대상 건수와 일치하지 않습니다: {key}")

        rule_keys.add(rule_key)
        points[key] = point

    if rule_keys != EXPECTED_POINTS:
        raise ValueError(f"요약 지점이 누락됐습니다: {sorted(EXPECTED_POINTS - rule_keys)}")
    return points


def read_reviews(path, points):
    groups = defaultdict(list)
    seen_ids = set()
    for review in read_rows(path, REVIEW_FIELDS):
        key = point_key(review)
        if key not in points:
            raise ValueError(f"지점과 일치하지 않는 리뷰입니다: {key}")
        if review["감성"] != TARGET_SENTIMENT[key[1]]:
            raise ValueError(f"지점의 대상 감성과 리뷰 감성이 다릅니다: {key}")
        point = points[key]
        if (Decimal(review["부정률"]) != Decimal(point["부정률"])
                or int(review["월리뷰수"]) != int(point["월리뷰수"])):
            raise ValueError(f"지점과 리뷰의 월 집계가 다릅니다: {key}")
        review_id = review["review_id"]
        if review_id in seen_ids:
            raise ValueError(f"중복 리뷰 ID가 있습니다: {key}")
        seen_ids.add(review_id)
        groups[key].append(review)
    return groups


def select_evidence(kiwi, key, reviews):
    hospital_pattern = prep.hospital_name_pattern(review["병원"] for review in reviews)
    reviews = sorted(reviews, key=lambda review: review["review_id"])
    sources = dict.fromkeys(
        review["리뷰본문"] for review in reviews if not REPLY_RX.search(review["리뷰본문"])
    )
    encoded = {
        body: prep.encode_sentences(body, sentences)
        for body, sentences in prep.analyze_reviews(kiwi, sources, hospital_pattern)
        if sentences
    }
    spans = []
    for review in reviews:
        body = review["리뷰본문"]
        if body not in encoded:
            continue
        sentences, bags = encoded[body]
        for index, (sentence, bag) in enumerate(zip(sentences, bags, strict=True)):
            text = normalized(body[sentence["start"]:sentence["end"]])
            issue = bool(ISSUE_RX.search(text))
            if bag and canonical(text) and (key[1] != "최고" or issue):
                spans.append(Span(review["review_id"], review["병원"], index, text,
                                  tuple(bag), topic_labels(text), issue))

    if not spans:
        raise ValueError(f"추출할 근거 문장이 없습니다: {key}")
    if len(spans) > 96:
        pool = BalancedPool()
        for span in spans:
            pool.add(span)
        spans = pool.select()
    _, indices, _ = extract_group(spans, limit=2)
    return [spans[index] for index in indices]


def summarize(points, groups, inspect=False):
    kiwi = prep.make_kiwi(workers=1)
    rows = []
    for key, point in points.items():
        reviews = groups[key]
        target_count = int(point["대상건수"])
        sample_size = len(reviews)
        if not 0 < sample_size <= target_count:
            raise ValueError(f"요약할 리뷰 수가 대상 건수와 맞지 않습니다: {key}")

        evidence = select_evidence(kiwi, key, reviews)
        if inspect:
            print(json.dumps({
                "지점": key,
                "요약리뷰수": sample_size,
                "근거": [{"review_id": span.rid, "문장순번": span.idx, "문장": span.text}
                         for span in evidence],
            }, ensure_ascii=False))
            continue

        sample_label = " 표본" if sample_size < target_count else ""
        rows.append({
            **point,
            "요약리뷰수": sample_size,
            "주석": "\n".join(span.text for span in evidence),
            "근거": f"{point['대상']}{sample_label} {sample_size}건에서 문장 {len(evidence)}개 추출",
            "요약방식": "TextRank+MMR",
        })
    return rows


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        temp_path = Path(temp_dir) / path.name
        with temp_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temp_path.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE / "results" / "summary_trend_annotations.csv")
    parser.add_argument("--inspect", action="store_true", help="검토용 근거를 JSON 줄로 출력합니다.")
    args = parser.parse_args()

    try:
        if not args.inspect and args.output.resolve() in (args.points.resolve(), args.reviews.resolve()):
            raise ValueError("출력 경로는 입력 CSV 경로와 달라야 합니다.")
        points = read_points(args.points)
        groups = read_reviews(args.reviews, points)
        rows = summarize(points, groups, inspect=args.inspect)
        if args.inspect:
            return
        write_rows(args.output, rows)
    except (OSError, ValueError, InvalidOperation, csv.Error) as error:
        parser.exit(1, f"{error}\n")

    print(f"주석 {len(rows)}개 저장: {args.output}")


if __name__ == "__main__":
    main()
