"""Build Korean trend annotations from annotation_points.csv and annotation_reviews.csv.

Run with --points and --reviews. The output defaults to
results/summary_trend_annotations.csv next to this script.
"""

import argparse
import csv
import re
from collections import defaultdict
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from tempfile import TemporaryDirectory


KEY_FIELDS = ("진료과", "구분", "년월")
METRIC_FIELDS = ("부정률", "월리뷰수")
POINT_FIELDS = (*KEY_FIELDS, *METRIC_FIELDS, "대상", "대상건수")
REVIEW_FIELDS = (*KEY_FIELDS, *METRIC_FIELDS, "감성", "review_id", "리뷰본문")
OUTPUT_FIELDS = (*POINT_FIELDS, "요약리뷰수", "주석", "근거")
TARGET_SENTIMENT = {"최고": "부정", "최저": "긍정"}
UNCIVIL = r"불친절|싸가지.{0,6}없|퉁명|막말|반말|무성의|성의.{0,4}없|고압적|무시|짜증|거만"
LANGUAGE_SUPPORT = re.compile(
    r"통역|일본어.{0,12}(?:지원|대응|상담|안내|가능|응대|번역|구사)|"
    r"(?:지원|대응|상담|안내|가능|응대|번역|구사).{0,12}일본어"
)


def nearby(first, second, distance):
    gap = rf"[^.!?。！？\n]{{0,{distance}}}"
    return re.compile(rf"(?:{first}){gap}(?:{second})|(?:{second}){gap}(?:{first})")


RULES = {
    ("성형외과", "최고"): (
        "간호사·데스크 등 직원 응대가 불친절했다는 불만이 반복됨",
        (("직원 응대 불만", nearby(r"간호사|간호조무사|데스크|카운터|접수|직원", UNCIVIL, 24)),),
    ),
    ("성형외과", "최저"): (
        "일본어 등 통역 지원과 시술·수술 후 회복 경과를 적은 후기",
        (
            ("통역·일본어 지원", LANGUAGE_SUPPORT),
            ("시술·수술 후 경과", nearby(
                r"(?:시술|수술)(?:한|하고|받은)?\s*(?:후|지)|회복|붓기|부기|멍",
                r"[0-9]+\s*(?:일|주|개월)|[한두세]\s*달|지났|줄[었어]|빠[졌지]|가라앉|"
                r"괜찮아졌|자연스러워졌|안정됐",
                24,
            )),
        ),
    ),
    ("피부과", "최고"): (
        "의사 응대 불만과 진료·시술 설명 부족이 반복적으로 언급됨",
        (
            ("의사 응대 불만", nearby(r"의사|원장(?:님)?|담당\s*선생님", UNCIVIL, 24)),
            ("설명 부족", re.compile(
                r"설명\s*(?:은|도|이|을|조차|하나도)?\s*(?:부족|없|없이|"
                r"안\s*(?:해|하)|제대로\s*안|거의\s*없|별로\s*없)"
            )),
        ),
    ),
    ("피부과", "최저"): (
        "이벤트·할인과 일본어 등 통역 지원을 언급한 후기",
        (
            ("이벤트·할인", re.compile(r"이벤트|할인|특가|프로모션|블프|블랙\s*프라이데이")),
            ("통역·일본어 지원", LANGUAGE_SUPPORT),
        ),
    ),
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
        if rule_key not in RULES or rule_key in rule_keys:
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

    if rule_keys != set(RULES):
        raise ValueError(f"요약 지점이 누락됐습니다: {sorted(set(RULES) - rule_keys)}")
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
        normalized = "\n".join(" ".join(line.split()) for line in review["리뷰본문"].splitlines())
        groups[key].append(normalized)
    return groups


def summarize(points, groups):
    rows = []
    for key, point in points.items():
        texts = groups[key]
        target_count = int(point["대상건수"])
        sample_size = len(texts)
        if not 0 < sample_size <= target_count:
            raise ValueError(f"요약할 리뷰 수가 대상 건수와 맞지 않습니다: {key}")

        annotation, themes = RULES[key[:2]]
        evidence = []
        for label, pattern in themes:
            matches = [body for body in texts if pattern.search(body)]
            if len(set(matches)) < 2:
                raise ValueError(f"서로 다른 리뷰 두 건에서 확인할 수 없는 주제입니다: {key}, {label}")
            evidence.append(f"{label} {len(matches)}건")

        sample_label = " 표본" if sample_size < target_count else ""
        evidence_text = ", ".join(evidence)
        rows.append({
            **point,
            "요약리뷰수": sample_size,
            "주석": annotation,
            "근거": f"{point['대상']}{sample_label} {sample_size}건 중 {evidence_text} (표현 일치 기준)",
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
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent
                        / "results" / "summary_trend_annotations.csv")
    args = parser.parse_args()

    try:
        if args.output.resolve() in (args.points.resolve(), args.reviews.resolve()):
            raise ValueError("출력 경로는 입력 CSV 경로와 달라야 합니다.")
        points = read_points(args.points)
        groups = read_reviews(args.reviews, points)
        rows = summarize(points, groups)
        write_rows(args.output, rows)
    except (OSError, ValueError, InvalidOperation, csv.Error) as error:
        parser.exit(1, f"{error}\n")

    print(f"주석 {len(rows)}개 저장: {args.output}")


if __name__ == "__main__":
    main()
