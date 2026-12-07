# 한국어 리뷰의 개인정보를 마스킹하고 형태소·문장 정보와 이벤트 혜택을 기록한다.
"""한국어 리뷰의 문장·형태소와 리뷰에 기록된 수령 혜택을 전처리한다.

event_type은 복수 혜택을 |로 구분한다. benefit_*는 리뷰당 0/1이며
event_benefit_totals는 첫 데이터 행에 전체 혜택별 합계를 JSON으로 기록한다.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path

import regex

from benefit_rules import BENEFIT_FLAGS, BENEFIT_NAMES, rule_benefits

from preprocess_emoji import (
    EMOJI_SEQUENCE, MASK, ROOT, SCHEMA, SCHEMA_PATH, SOURCE_DEPARTMENTS,
    is_emoji_only, normalize, restrict_output, sha256_file, source_rows,
)

FIELDS = list(SCHEMA["columns"])
REQUIRED = [key for key, spec in SCHEMA["columns"].items() if not spec["nullable"]]
REASONS = ("duplicate", "empty", "masked_only", "no_content", "uninterpretable_jamo", "other_language", "advertising")
KST = timezone(timedelta(hours=9))
# Keep offline preprocessing independent of the optional collection/archive tools.
EMAIL_ADDRESS = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![A-Za-z0-9-])",
    re.ASCII | re.IGNORECASE,
)
PRIVATE_IDENTIFIERS = {
    "phone": re.compile(
        r"(?<!\d)(?:\(?0(?:1[016789]|2|[3-6][1-5]|70|80|50[2-8])\)?|"
        r"\+82[ .-]*(?:\(0\)[ .-]*)?(?:1[016789]|2|[3-6][1-5]|70|80|50[2-8]))"
        r"[ .-]*\d{3,4}[ .-]*\d{4}(?!\d)"
    ),
    "resident_id": re.compile(
        r"(?<!\d)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\s*[-–]\s*[1-8]\d{6}(?!\d)"
    ),
    "record_id": re.compile(
        r"(?P<label>(?:환자|차트|예약|접수)\s*(?:번호|ID)\s*[:：=]\s*)"
        r"(?=[A-Z0-9-]*\d)[A-Z0-9][A-Z0-9-]{3,24}(?![A-Z0-9-])", re.I
    ),
    "name": re.compile(
        r"(?P<label>(?:제\s*이름|환자\s*(?:이름|성명)|보호자\s*(?:이름|성명))\s*(?:은|는|[:：=])\s*)"
        r"[가-힣]{2,5}?(?=\s*(?:입니다|이에요|예요)(?![가-힣])|[,\n.!?]|$)"
    ),
    "home_address": re.compile(
        r"(?P<label>(?:자택|집|환자)\s*주소\s*[:：=]\s*)(?:[가-힣0-9]+[ \t]+){0,5}"
        r"[가-힣0-9]+(?:로|길)[ \t]+\d+(?:-\d+)?(?:[ \t]+\d+동[ \t]*\d+호)?"
    ),
}
HANGUL = regex.compile(r"\p{Script=Hangul}")
LETTER_OR_NUMBER = regex.compile(r"[\p{L}\p{N}]")
REACTION = regex.compile(
    r"(?:" + EMOJI_SEQUENCE + r"|"
    r"ㅂㄷ(?:ㅂㄷ)+|ㅎ?ㄷ{2,}|ㄱㅅ|ㅇㅋ|ㅇㅈ|ㅇ+|ㄴ{2,}|ㅉ{2,}|ㅊ{2,}|ㅡ{2,}|[ㅋㅎㅠㅜ]+|(?<![A-Za-z])T[_-]T(?![A-Za-z]))"
)
SYLLABLE = re.compile(r"[가-힣]")
LETTER = regex.compile(r"\p{L}")
MEDICAL = re.compile(
    r"(?<![A-Za-z0-9])(?:MRI|CT|X[- ]?ray|PET|ICU|ENT|IV|PCR|CCTV|PT|"
    r"IPL|LDM|HIFU|RF|PDRN|PRP|CO2|UV|LED|BBL|VASER)(?![A-Za-z0-9])", re.I
)
HOSPITAL_SUFFIX = re.compile(
    r"(?:(성형\s*외과|피부\s*과)\s*)?(의원|병원|클리닉|센터)$|(?P<department>성형\s*외과|피부\s*과)$"
)
GENERIC_HOSPITAL_NAMES = {"병원", "의원", "클리닉", "센터", "성형외과", "피부과",
                          "성형외과의원", "피부과의원", "성형외과병원", "피부과병원"}
AFTER_HOSPITAL_NAME = (
    r"(?=$|[\W_]|(?:에서(?:는|도|만)?|에(?:선|는|도|만)?|으로(?:는|도)?|로(?:는|도)?|"
    r"에게(?:는|도)?|한테(?:는|도)?|께(?:서)?|이라고|이었어요|였어요|이에요|예요|입니다|이다|"
    r"이랑|랑|부터|까지|보다|은|는|이|가|을|를|도|만|와|과|의)(?![^\W_]))"
)
POS_KEEP = {"NNG", "NNP", "NNB", "NP", "NR", "VV", "VA", "VX", "VCP", "VCN", "MAG",
            "MM", "SL", "SH", "SN", "XR", "IC", "XSV", "XSA", "XSM", "W_EMOJI"}
PREDICATES = {"VV", "VA", "VX", "XSV", "XSA", "VCP", "VCN"}
# Attested compounds that also occur with nonstandard spacing. A prefix inside
# the previous word (e.g. the last syllable of 너무) cannot bridge that space.
SPACED_COMPOUNDS = set("불친절 불필요 불만족 불편 불가능 불충분 불쾌 불성실 불안 불합리 불명확 비급여 비추천 비위생 비효율 비양심 비협조 비수면 무성의 무책임 무관심 무통 무례 무응답 미숙 미흡 재방문 재검사 재진료 재수술 초음파 대만족".split())
PACKAGES = ("kiwipiepy", "kiwipiepy_model", "regex", "numpy")
PRIVACY_PATH = SCHEMA_PATH.with_name("개인정보_잔존후보_점검.csv")
VERIFIED_BODIES = ROOT / "보관본" / "검증된_가림본문.json"


# Shared bilingual event and direct-advertising rules.
PROMOTION = re.compile(
    r"(?:리뷰|후기|영수증|첫\s*방문|오픈|개원|증정|체험단)\s*(?:이벤트|프로모션|행사)"
    r"|(?:오픈|개원)\s*기념\s*(?:행사|혜택|이벤트|할인|특가|증정)"
    r"|(?:사은품\s*증정|증정\s*행사|(?:선착순|첫\s*방문\s*고객).{0,20}(?:증정|사은품|무료\s*(?:시술|체험)))"
    r"|(?:리뷰|후기).{0,10}(?:쓰면|써서|남기면|남겨서|작성\s*(?:하면|시|해서|하고))"
    r".{0,24}(?:할인|증정|사은품|쿠폰|혜택|무료)"
    r"|(?:프로모션|(?<![\d+])1\s*\+\s*1(?![\d+]))"
    r"|\b(?:first[\s-]+visit\s+(?:offer|promotion|special)|special\s+offers?|promotions?|promotional\s+offers?"
    r"|review\s+(?:event|promotion|incentive|reward)|buy\s+one\s+get\s+one)\b"
    r"|\b(?:gift|reward|discount|coupon)\s+for\s+(?:leaving|writing|posting)\s+(?:a\s+|your\s+)?review\b",
    re.IGNORECASE,
)
DISCOUNT = re.compile(
    r"할인|쿠폰|특가|페이백|캐시백"
    r"|\b(?:discount(?:s|ed|ing)?|coupons?|promo\s*codes?|cash[\s-]*back|special\s+prices?)\b"
    r"|(?<!\d)\d+(?:\.\d+)?\s*(?:%|percent)\s*off\b",
    re.IGNORECASE,
)
EVENT_CONTEXT = re.compile(
    r"이벤트\s*(?:가격|가(?!격)|기간|중(?:에|이|입|이라|이라서)?|진행|적용|혜택|참여|신청|예약|받|하(?:고|는|길래)|로|라서|라고)"
    r"|(?:병원|의원|클리닉|시술|수술|예약|상담|기간\s*한정|진료)\s*이벤트"
    r"|(?:경품|기념)\s*행사|(?:리뉴얼|재개원)\s*(?:행사|기념)"
    r"|\b(?:clinic|hospital|treatment)\s+events?\b",
    re.IGNORECASE,
)
EVENT = re.compile(r"이벤트|\bevents?\b", re.IGNORECASE)
CLINIC_CONTEXT = re.compile(
    r"병원|의원|클리닉|시술|수술|진료|상담|피부과|성형외과|결제|가격|정가|혜택|선착순"
    r"|\b(?:clinic|hospital|treatment|procedure|appointment|consultation|limited.time)\b",
    re.IGNORECASE,
)
UNRELATED_EVENT = re.compile(
    r"부작용\s*이벤트|이상\s*반응\s*이벤트|\b(?:adverse|medical|life|sports?|school|corporate)\s+events?\b",
    re.IGNORECASE,
)
STATEMENT_BREAK = re.compile(r"\n+|[.!?。！？]+(?:\s+|$)")

PROMOTER = re.compile(
    r"저희\s*(?:병원|의원|치과|클리닉|센터|의료진)|저희(?:가|는)\s*(?:직접\s*)?준비한"
    r"|(?<![가-힣])(?:본원|당원)(?:에서는|에서|으로|은)"
    r"|\bour\s+(?:clinic|hospital|medical team|patients)\b"
    r"|\bwe\s+(?:are offering|are running|offer)\b",
    re.IGNORECASE,
)
CALL_TO_ACTION = re.compile(
    r"(?:예약|구매|신청|상담|문의|연락|방문)(?:\s*[을를])?\s*"
    r"(?:해\s*주세[요용]|하\s*세요|해\s*보세요|주세요|바랍니다|해\s*주시기\s*바랍니다|주십시오)"
    r"|\b(?:book\s+(?:now|today|(?:an?|your)\s+(?:appointment|consultation))"
    r"|schedule\s+(?:now|today|(?:an?|your)\s+(?:appointment|consultation))"
    r"|call\s+us|contact\s+us|dm\s+us|sign\s+up\s+now|visit\s+our\s+(?:clinic|website))\b",
    re.IGNORECASE,
)
OFFER_CONDITION = re.compile(
    r"한정\s*(?:기간|특가|할인)|(?:이번\s*달|오늘|주말|이번\s*주)\s*(?:한정|특가|까지)"
    r"|선착순|오픈\s*(?:기념|특가)|(?:행사|이벤트)\s*기간|특별\s*할인가"
    r"|\b(?:limited[\s-]+time|first\s+\d+\s+(?:customers|patients)|offer\s+(?:ends|expires)|today\s+only)\b",
    re.IGNORECASE,
)
BOOKING_CHANNEL = re.compile(
    r"https?://|www\.|카카오\s*(?:톡|채널)|카톡|(?:전화|문자|링크|번호)(?:로|으로|에서|를\s*통해)"
    r"|(?:예약|상담|문의)\s*(?:링크|번호)|\b(?:dm|whatsapp|kakaotalk|link\s+in\s+bio|link\s+below)\b",
    re.IGNORECASE,
)
PATIENT_OR_REPORTED = re.compile(
    r"다녀\s*왔|갔다\s*왔|갔는데|갔어요|방문\s*했|(?:상담|진료|시술|수술|할인|쿠폰|혜택)\s*(?:을|를)?\s*(?:받았|받고|받으러)"
    r"|예약\s*(?:했|하고\s*(?:갔|방문))|(?:라고|다고)\s*(?:안내|말씀|했|하셨|해서|하더|들었|적혀|쓰여)"
    r"|협찬|체험단|원고료|광고료|(?:리뷰|후기).{0,12}(?:쓰고|써서|남기고|남겨서|작성하고|작성해서).{0,20}(?:받았|받고)"
    r"|\b(?:i|we)\s+(?:(?:have\s+)?(?:went|visited|received|booked|got|had|was treated|tried)|was told|were told)\b"
    r"|\b(?:at my appointment|my experience|they (?:told|asked) me|(?:the clinic|they) (?:said|told us)|sponsored|paid partnership|in exchange for (?:a|this) review)\b",
    re.IGNORECASE,
)
QUOTED_TEXT = re.compile(r'"[^"\n]*"|“[^”\n]*”|‘[^’\n]*’|(?<!\w)\x27[^\x27\n]*\x27(?!\w)')


# The English and translated-review scripts use the original mention categories.
def legacy_event_type(text):
    if PROMOTION.search(text):
        return "프로모션"
    if DISCOUNT.search(text):
        return "할인"
    if not EVENT.search(text) and not EVENT_CONTEXT.search(text):
        return None
    for statement in STATEMENT_BREAK.split(text):
        statement = UNRELATED_EVENT.sub(" ", statement)
        if EVENT_CONTEXT.search(statement) or (EVENT.search(statement) and CLINIC_CONTEXT.search(statement)):
            return "기타"
    return None


# Existing preprocessing callers import event_type; local English runners also
# import the explicit legacy name.
event_type = legacy_event_type

BENEFIT_TOTALS_FIELD = "event_benefit_totals"
KO_OUTPUT_FIELDS = [*FIELDS, *SCHEMA["benefit_columns"]]
BENEFIT_REVIEW_PATH = ROOT / "event_benefit_reviewed.json"
BENEFIT_RULES_PATH = ROOT / "benefit_rules.py"
BENEFIT_LABEL_FLAGS = tuple(zip(BENEFIT_NAMES, BENEFIT_FLAGS, strict=True))
if list(SCHEMA["benefit_columns"]) != [*BENEFIT_FLAGS, BENEFIT_TOTALS_FIELD]:
    raise ValueError("Korean benefit schema does not match the classifier")


def load_reviewed_benefits():
    # The exact normalized and masked text determines whether a reviewed
    # correction applies. New texts use the general rules.
    data = json.loads(BENEFIT_REVIEW_PATH.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Expected benefit decisions indexed by SHA-256")
    labels = set(BENEFIT_NAMES)
    for fingerprint, changes in data.items():
        if (not re.fullmatch(r"[a-f0-9]{64}", fingerprint) or not isinstance(changes, dict)
                or not changes or not set(changes) <= labels
                or any(type(value) is not bool for value in changes.values())):
            raise ValueError("Invalid reviewed benefit decision")
    return data


def received_benefits(text, decisions):
    found = rule_benefits(text)
    key = hashlib.sha256(text.encode("utf-8")).hexdigest()
    for name, used in decisions.get(key, {}).items():
        if used:
            found.add(name)
        else:
            found.discard(name)
    return tuple(name for name in BENEFIT_NAMES if name in found)


def is_advertisement(text):
    if not CALL_TO_ACTION.search(text) or PATIENT_OR_REPORTED.search(text):
        return False
    direct_text = QUOTED_TEXT.sub(" ", text)
    if PROMOTER.search(direct_text) and CALL_TO_ACTION.search(direct_text):
        return True
    return any(
        OFFER_CONDITION.search(statement) and BOOKING_CHANNEL.search(statement) and CALL_TO_ACTION.search(statement)
        for statement in STATEMENT_BREAK.split(direct_text)
    )


# Personal-name detection and masking.
KOREAN_SURNAME = (
    r"(?:남궁|황보|제갈|선우|사공|서문|독고|동방|"
    r"[김이박최정강조윤장임한오서신권황안송전홍유류고문양손배백허남심노하곽성차주우구민진나지엄채원천방공현함변염여추도소석선설마길연위표명기반왕금옥육인맹제모탁국어은편용예경봉사부시피계복태후갈감동당])"
)
KOREAN_NAME = KOREAN_SURNAME + r"[ \t]*(?:[가-힣]{2}|[가-힣]{1,3})"
AFTER_KOREAN_NAME = (
    r"(?=$|[\W_]|(?:님(?:께|께서|이|은|을|과)?|입니다|이에요|예요|이었어요|이었습니다|"
    r"시고|께(?:서)?|한테|에게|이랑|랑|하고|은|는|이|가|을|를|와|과|의|도)(?![가-힣]))"
)
KOREAN_ROLE = (
    r"(?:(?:대표|부|담당|수석)[ \t]*)?원장(?:님|쌤)?|실장(?:님|쌤)?"
    r"|의사(?:[ \t]*선생님|[ \t]*쌤)?|선생님|교수(?:님)?|박사(?:님)?|간호사(?:님|쌤)?"
    r"|상담사(?:님)?|코디(?:네이터)?(?:님)?|의료진|주치의|담당의|쌤"
)
KOREAN_TITLE_BEFORE = re.compile(
    rf"(?<![가-힣])(?:{KOREAN_ROLE})(?:[ \t]*[:：][ \t]*|[ \t]+(?:성함|이름)(?:은|는|[ \t]*[:：])?[ \t]+)"
    rf"(?P<name>{KOREAN_NAME}){AFTER_KOREAN_NAME}"
)
KOREAN_TITLE_AFTER = re.compile(
    rf"(?<![가-힣])(?P<name>{KOREAN_NAME})(?=[ \t]*(?:\([ \t]*)?(?:{KOREAN_ROLE}))"
)
ENGLISH_NAME = r"(?:[A-Z][a-z]+|[A-Z]{2,})(?:[-'’][A-Z]?[a-z]+)?"
ENGLISH_TITLE_BEFORE = re.compile(
    rf"\b(?i:dr\.?|doctor|professor|nurse|surgeon|mr\.|mrs\.|ms\.)[ \t]+"
    rf"(?P<name>{ENGLISH_NAME}(?:[ \t]+{ENGLISH_NAME}){{0,2}})\b"
)
ROLE_HINT = re.compile(r"원장|실장|의사|선생|교수|박사|간호사|상담사|코디|의료진|주치의|담당의|쌤|\b(?:dr|doctor|professor|nurse|surgeon|mr|mrs|ms)\b", re.I)
FACILITY_AFTER_NAME = re.compile(
    r"[ \t]*(?:성형[ \t]*외과|피부[ \t]*과|병원|의원|클리닉|센터|clinic\b|hospital\b)", re.I
)
NON_NAMES = frozenset("""
정말 진짜 너무 제일 최고 매우 아주 특히 역시 항상 처음 예약 담당 대표 주치의 의료진 간호사 선생님
상담 전화 설명 친절 친절한 친절하고 친절하시고 수술 시술 진료 치료 마취 필러 보톡스 이벤트
방문 오늘 어제 이전 이번 이제 이젠 이분 이곳 여기 이쪽 이거 이건 이런 이랑 이후 일단 일주일
병원 의원 피부과 성형외과 원장님 실장님 코디님 다른 저희 우리 본원 전문 전문의 수술해
이병원 그병원 저병원 홍보 정리 안녕하세요 감사합니다 미리 많이 점심 오후 오전 모든 일반
정말로 진짜로 이번에 이전에 이젠또 첫번째 예쁜 예쁘신 한분 주신 주시는 주셨던 조금 이따가 이따
very really always thank thanks everyone great good nice best amazing friendly kind the a my your
""".split())
CONTEXT_WORD_ENDINGS = (
    "하는", "하신", "해서", "해준", "이라", "에서", "까지", "같은", "에게", "한테", "했던", "였던", "싶은", "으로",
)
CONTEXT_WORD_STARTS = (
    "시술", "수술", "진료", "상담", "치료", "예약", "방문", "설명", "이벤트", "프로모션",
    "할인", "특가", "쿠폰", "병원", "피부과", "성형외과", "원장", "실장", "선생님",
)


def title_name_spans(text):
    if not ROLE_HINT.search(text):
        return
    for pattern in (KOREAN_TITLE_AFTER, KOREAN_TITLE_BEFORE, ENGLISH_TITLE_BEFORE):
        for match in pattern.finditer(text):
            name = match.group("name")
            compact = "".join(name.casefold().split())
            if (compact in NON_NAMES or compact.startswith(CONTEXT_WORD_STARTS)
                    or compact.endswith(CONTEXT_WORD_ENDINGS)):
                continue
            if pattern == ENGLISH_TITLE_BEFORE and any(part.casefold() in NON_NAMES for part in name.split()):
                continue
            if not FACILITY_AFTER_NAME.match(text, match.end("name")):
                yield match.span("name")


def registered_people(rows):
    """Build a per-hospital list from title-qualified names, held in memory."""
    names = defaultdict(set)
    for row in rows:
        text = row["review_text"]
        for start, end in title_name_spans(text):
            name = "".join(text[start:end].split())
            if re.fullmatch(r"[가-힣]{3,4}", name):
                names[row["hospital_id"]].add(name)
    patterns = {}
    for hospital, values in names.items():
        alternatives = [r"[ \t]*".join(name) for name in sorted(values, key=lambda value: (-len(value), value))]
        patterns[hospital] = re.compile(r"(?<![가-힣])(?:" + "|".join(alternatives) + ")" + AFTER_KOREAN_NAME)
    return patterns


def mask_names(text, people=None, hospitals=None):
    spans = set(title_name_spans(text))
    if people:
        spans.update(match.span() for match in people.finditer(text) if not FACILITY_AFTER_NAME.match(text, match.end()))
    if not spans:
        return text, 0

    hospital_spans = [match.span() for match in hospitals.finditer(text)] if hospitals else []
    chunks = []
    cursor = count = 0
    for start, end in sorted(spans, key=lambda span: (span[0], -span[1])):
        if start < cursor or any(left < end and right > start for left, right in hospital_spans):
            continue
        chunks.extend((text[cursor:start], "[개인정보]"))
        cursor = end
        count += 1
    chunks.append(text[cursor:])
    return "".join(chunks), count


def timestamp():
    return datetime.now(KST).isoformat(timespec="seconds")


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def select_korean_review(text, language):
    """Return (kind, primary exclusion reason) from a normalized review."""
    if not text or text.upper() == "NULL":
        return None, "empty"
    visible = MASK.sub(" ", text)
    without_reactions, reactions = REACTION.subn(" ", visible)
    if reactions and not LETTER_OR_NUMBER.search(without_reactions):
        if HANGUL.search(visible):
            return "reaction_only", None
        return None, "emoji_only" if is_emoji_only(visible) else "other_language"
    if not LETTER.search(without_reactions):
        return None, "masked_only" if MASK.search(text) else "no_content"
    language_text = MEDICAL.sub(" ", without_reactions)
    korean = len(HANGUL.findall(language_text))
    foreign = len(LETTER.findall(language_text)) - korean
    if not korean:
        return None, "other_language"
    if not SYLLABLE.search(language_text):
        return None, "other_language" if foreign else "uninterpretable_jamo"
    if korean < foreign or (korean == foreign and language not in ("ko", "unknown", "NULL")):
        return None, "other_language"
    if is_advertisement(visible):
        return None, "advertising"
    return "ko_text", None


def mask_private_identifiers(text, people=None, hospitals=None):
    counts = Counter()
    if "@" in text:
        text, counts["email"] = EMAIL_ADDRESS.subn("[개인정보]", text)
    for kind, pattern in PRIVATE_IDENTIFIERS.items():
        replacement = r"\g<label>[개인정보]" if "label" in pattern.groupindex else "[개인정보]"
        text, number = pattern.subn(replacement, text)
        if number:
            counts[kind] = number
    text, names = mask_names(text, people, hospitals)
    if names:
        counts["name"] += names
    return text, counts


def make_kiwi(workers=4):
    from kiwipiepy import Kiwi

    kiwi = Kiwi(num_workers=workers, model_type="cong")
    for form in ("[개인정보]", "[건강정보]"):
        kiwi.add_user_word(form, "NNP", score=5.0)
    return kiwi


def hospital_name_pattern(names):
    """Match registered names and department-bearing short forms in review text."""
    by_initial = defaultdict(set)
    for name in names:
        name = " ".join(normalize(name).split())
        if not name or name.upper() == "NULL" or name.replace(" ", "") in GENERIC_HOSPITAL_NAMES:
            continue
        suffix = HOSPITAL_SUFFIX.search(name)
        if suffix:
            prefix = name[:suffix.start()].split()
            if not prefix:
                continue
            department = suffix.group(1) or suffix.group("department")
            if department:
                department_parts = ("피부", "과") if department.startswith("피부") else ("성형", "외과")
                parts = [*prefix, *department_parts]
                add_hospital_expression(by_initial, parts)
            else:
                parts = prefix
            facility = suffix.group(2)
            if facility:
                add_hospital_expression(by_initial, [*parts, facility])
        else:
            add_hospital_expression(by_initial, name.split())
    if not by_initial:
        return re.compile(r"(?!)")
    alternatives = []
    for initial, endings in sorted(by_initial.items()):
        ordered = sorted(endings, key=lambda item: (-item[0], item[1]))
        alternatives.append(re.escape(initial) + "(?:" + "|".join(piece for _, piece in ordered) + ")")
    return re.compile(r"(?<![^\W_])(?:" + "|".join(alternatives) + ")" + AFTER_HOSPITAL_NAME, re.IGNORECASE)


def add_hospital_expression(by_initial, parts):
    if not parts or "".join(parts) in GENERIC_HOSPITAL_NAMES:
        return
    first = parts[0]
    ending = r"[ \t]*".join(re.escape(part) for part in (first[1:], *parts[1:]))
    initial = first[0].lower() if first[0].isascii() else first[0]
    by_initial[initial].add((sum(map(len, parts)), ending))


def review_name_patterns(rows):
    hospitals = set()

    def with_hospital_names():
        for row in rows:
            hospitals.add(row["hospital_name"])
            yield row

    people = registered_people(with_hospital_names())
    return hospital_name_pattern(hospitals), people


def base_pos(pos):
    return pos.split("-", 1)[0]


def lemma(form, pos):
    return form + "다" if base_pos(pos) in PREDICATES else form


def comparison_terms(text, tokens, mask_spans):
    result = []
    prefixes = []
    consumed = -1
    for i, token in enumerate(tokens):
        if i == consumed:
            continue
        pos = base_pos(token.tag)
        masked = any(a < token.end and token.start < b for a, b in mask_spans)
        # Kiwi occasionally reads 불 as a verb, or attaches it to the prior
        # noun. Require both the literal source spelling and adjacent spans.
        if not masked and not prefixes and pos in POS_KEEP and i + 1 < len(tokens):
            following = tokens[i + 1]
            word = token.form[-1:] + following.form
            if (word in SPACED_COMPOUNDS and token.end == following.start
                    and text[token.start:token.end] == token.form
                    and text[token.end - 1:following.end] == word
                    and base_pos(following.tag) in POS_KEEP
                    and not any(a < following.end and following.start < b for a, b in mask_spans)):
                if len(token.form) > 1:
                    result.append(token.form[:-1])
                result.append(token.form[-1] + lemma(following.form, following.tag))
                consumed = i + 1
                continue
        if prefixes:
            last = prefixes[-1]
            gap = text[last.end:token.start]
            separate_word = prefixes[0].start == 0 or not text[prefixes[0].start - 1].isalnum()
            prefix = "".join(t.form for t in prefixes)
            spaced_compound = (gap and not gap.strip(" \t") and separate_word
                               and prefix + token.form in SPACED_COMPOUNDS)
            if (not masked and pos in POS_KEEP and pos != "W_EMOJI"
                    and (last.end == token.start or spaced_compound)):
                result.append(prefix + lemma(token.form, token.tag))
                prefixes.clear()
                continue
            if masked or pos != "XPN" or last.end != token.start:
                result.extend(t.form for t in prefixes)
                prefixes.clear()
        if not masked:
            if pos == "XPN":
                prefixes.append(token)
            elif pos in POS_KEEP:
                result.append(lemma(token.form, token.tag))
    result.extend(t.form for t in prefixes)
    return result


def morph_sentence_text(text, start, end, spans):
    """Render a sentence without placeholders, using offsets into review_text."""
    if not spans:
        return text[start:end]
    parts = []
    cursor = start
    for left, right in spans:
        parts.extend((text[cursor:max(start, left)], " "))
        cursor = min(end, right)
    parts.append(text[cursor:end])
    return normalize("".join(parts))


# 형태소 분석 결과를 CSV에 저장할 문장별 본문과 토큰으로 구성한다.
def encode_sentences(text, sentences):
    if not sentences:
        raise ValueError("Kiwi returned no sentences for a Korean review")
    # On informal endings Kiwi can assign the same syllable to adjacent
    # sentences. Group just those overlaps so every original character is used once.
    groups = []
    for sentence in sentences:
        if text[sentence.start:sentence.end] != sentence.text:
            raise ValueError("Kiwi sentence offset disagrees with the review")
        if groups and sentence.start < groups[-1][1]:
            group = groups[-1]
            group[1] = max(group[1], sentence.end)
            group[2].extend(sentence.tokens)
        else:
            groups.append([sentence.start, sentence.end, list(sentence.tokens)])
    analyses, content = [], []
    review_masks = [m.span() for m in MASK.finditer(text)]
    for i, (kiwi_start, kiwi_end, sentence_tokens) in enumerate(groups):
        start = kiwi_start if i else 0
        stop = groups[i + 1][0] if i + 1 < len(groups) else len(text)
        end = stop
        while end > start and text[end - 1].isspace():
            end -= 1
        if not start <= kiwi_start <= kiwi_end <= stop:
            raise ValueError("Kiwi sentence offset disagrees with the review")
        spans = [(a, b) for a, b in review_masks if a < end and start < b]
        if spans:
            visible_tokens = [t for t in sentence_tokens if not any(a < t.end and t.start < b for a, b in spans)]
        else:
            visible_tokens = sentence_tokens
        tokens = [[t.form, t.tag, lemma(t.form, t.tag)] for t in visible_tokens]
        analyses.append({"start": start, "end": end, "text": morph_sentence_text(text, start, end, spans), "tokens": tokens})
        content.append(comparison_terms(text, sentence_tokens, spans))
    return analyses, content


def rouge_tokens(kiwi, sentence):
    """Use identically on a reference and its prediction, one sentence at a time."""
    return [token.form for token in kiwi.tokenize(normalize(sentence))]


def semantic_checks(kiwi):
    examples = [
        ("친절하지 않았어요", "ko", "ko_text", None), ("MRI 설명이 좋았어요", "ko", "ko_text", None),
        ("HIFU 굿", "NULL", "ko_text", None), ("PDRN 괜찮아요", "NULL", "ko_text", None),
        ("LDM works very well", "NULL", None, "other_language"),
        ("할인받았어요", "ko", "ko_text", None), ("굿", "ko", "ko_text", None),
        ("별로", "ko", "ko_text", None), ("안 아파요", "ko", "ko_text", None),
        ("👍", "unknown", None, "emoji_only"), ("❤️", "unknown", None, "emoji_only"),
        ("👩🏽‍⚕️", "unknown", None, "emoji_only"), ("ㅠㅠ", "ko", "reaction_only", None),
        ("ㅋㅋ", "ko", "reaction_only", None), ("T_T", "unknown", None, "other_language"), ("[건강정보].", "ko", None, "masked_only"),
        ("ㄷㄷ", "ko", "reaction_only", None), ("ㅇㅋ", "ko", "reaction_only", None),
        ("ㄱ", "ko", None, "uninterpretable_jamo"), ("좋아요 ㅇㅇ", "ko", "ko_text", None),
        ("[개인정보] Excellent care", "ko", None, "other_language"), ("NULL", "unknown", None, "empty"),
        ("123!!", "unknown", None, "no_content"), ("…", "unknown", None, "no_content"),
        ("저희 병원으로 예약하세요", "ko", None, "advertising"),
        ("저희 아이도 다녀왔어요. 방문 전에는 예약하세요.", "ko", "ko_text", None),
        ("우리치과 다녀왔어요. 방문 전에 예약하세요.", "ko", "ko_text", None),
        ("[건강정보] 설명이 좋았어요", "ko", "ko_text", None),
    ]
    for raw, language, kind, reason in examples:
        if select_korean_review(normalize(raw), language) != (kind, reason):
            raise ValueError(f"Selection test failed for synthetic example {raw!r}")
    if normalize("  좋다\t  😊\r\n 30분!! ") != "좋다 😊\n30분!!":
        raise ValueError("Normalization regression")
    texts = ["친절하지 않았어요", "좋았어요", "좋습니다", "MRI 설명이 좋았어요",
             "안 아파요. 너무 오래 못 자요. 자리가 없어요.", "[개인정보] 설명이 좋았어요"]
    expected = [{"친절", "않다"}, {"좋다"}, {"좋다"}, {"MRI", "좋다"},
                {"안", "너무", "못", "없다"}, {"좋다"}]
    for text, required, sentences in zip(texts, expected, kiwi.split_into_sents(texts, return_tokens=True), strict=True):
        analyses, contents = encode_sentences(text, sentences)
        terms = {word for sent in contents for word in sent}
        if not required <= terms or "[개인정보]" in terms:
            raise ValueError(f"Lemma test failed: {text!r} {terms}")
        if any(t[1].startswith(("J", "E")) and t[2] in terms for s in analyses for t in s["tokens"] if t[2] == "어요"):
            raise ValueError("Ending remained in content terms")
    compounds = {"불친절해요": "불친절", "불 친절해요": "불친절", "불필요해요": "불필요",
                 "불만족": "불만족", "비급여": "비급여", "비추천": "비추천",
                 "무 성의": "무성의", "재방문": "재방문", "초음파": "초음파",
                 "너무 친절해요": "친절", "불불친절해요": "불불친절"}
    for text, sents in zip(compounds, kiwi.split_into_sents(compounds, return_tokens=True), strict=True):
        _, contents = encode_sentences(text, sents)
        words = [w for sentence in contents for w in sentence]
        if compounds[text] not in words or (compounds[text].endswith("불친절") and "친절" in words):
            raise ValueError(f"Prefix regression: {text!r}, {words!r}")
    masked_example = "[개인정보] 설명은 좋았고 [건강정보] 불친절하지 않았어요. 개인정보 보호도 좋았어요."
    analyses, terms = encode_sentences(masked_example, kiwi.split_into_sents(masked_example, return_tokens=True))
    if MASK.search(compact(analyses)) or MASK.search(compact(terms)) or "개인정보 보호" not in " ".join(s["text"] for s in analyses):
        raise ValueError("Mask removal damaged ordinary text or left a placeholder")
    if not {"불친절", "않다"} <= {t for words in terms for t in words}:
        raise ValueError("Negation or prefix lost next to a placeholder")
    private = "제 이름은 김민수입니다. 차트번호: A-1895, 010-0000-0000, user@example.invalid"
    masked, counts = mask_private_identifiers(private)
    if masked != "제 이름은 [개인정보]입니다. 차트번호: [개인정보], [개인정보], [개인정보]":
        raise ValueError("Structured personal identifier masking regression")
    if counts != {"name": 1, "record_id": 1, "phone": 1, "email": 1}:
        raise ValueError("Structured mask counts regression")
    public_review = "불친절해서 재방문 의사 없습니다. 2026-11-02에 시술 후 붓기가 있었고 30분 기다렸어요."
    if mask_private_identifiers(public_review) != (public_review, {}):
        raise ValueError("Non-identifying health experience or ordinary Korean text was masked")
    return len(examples) + len(texts) + len(compounds) + 6


def load_reviewed_masks(path):
    decisions = {}
    if not path.is_file():
        return decisions
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f, strict=True):
            spans = json.loads(row["가림_범위"])
            if spans:
                rid = row["리뷰_ID"]
                if rid in decisions:
                    raise ValueError(f"Duplicate privacy correction: {rid}")
                decisions[rid] = (row["본문_SHA256"], spans)
    return decisions


def mask_reviewed_spans(text, decision):
    digest, spans = decision
    if hashlib.sha256(text.encode()).hexdigest() != digest:
        raise ValueError("Reviewed privacy spans no longer match the source text")
    chunks = []
    end = 0
    for a, b in spans:
        if not end <= a < b <= len(text):
            raise ValueError("Invalid reviewed privacy span")
        chunks.extend((text[end:a], "[개인정보]"))
        end = b
    return "".join(chunks) + text[end:]


def analyze_reviews(kiwi, texts, hospital_pattern):
    from kiwipiepy import Sentence

    protected = {}
    plain = []
    for text in texts:
        spans = [(match.start(), match.end(), "NNP") for match in hospital_pattern.finditer(text)]
        if spans:
            protected[text] = spans
        else:
            plain.append(text)
    if plain:
        yield from zip(plain, kiwi.split_into_sents(plain, return_tokens=True), strict=True)
    if protected:
        groups = kiwi.tokenize(protected, split_sents=True, pretokenized=protected.__getitem__)
        for text, token_groups in zip(protected, groups, strict=True):
            sentences = []
            for tokens in token_groups:
                start = min(token.start for token in tokens)
                end = max(token.end for token in tokens)
                sentences.append(Sentence(text[start:end], start, end, tokens, None))
            yield text, sentences


def write_batch(kiwi, writer, batch, hospital_pattern):
    # Analyze repeated texts only once within the batch, retaining all review IDs and ordering.
    unique = dict.fromkeys(r["review_text"] for r in batch if r["text_kind"] == "ko_text")
    encoded = {}
    for text, sentences in analyze_reviews(kiwi, unique, hospital_pattern):
        morphs, content = encode_sentences(text, sentences)
        encoded[text] = compact(morphs), compact(content)
    for row in batch:
        morphs, content = encoded[row["review_text"]] if row["text_kind"] == "ko_text" else ("[]", "[]")
        writer.writerow({**row, "morphs_by_sentence": morphs, "content_tokens_by_sentence": content})


def korean_rows(source, report, hospital_pattern, people_by_hospital):
    """Yield normalized, masked rows with Korean text or a Korean written reaction."""
    seen = {}
    excluded = report["excluded"]
    decisions = load_reviewed_masks(PRIVACY_PATH)
    checked_bodies = json.loads(VERIFIED_BODIES.read_text(encoding="utf-8")) if VERIFIED_BODIES.is_file() else {}
    report["input_rows"] = 0
    report["privacy_masked_rows"] = report["privacy_masked_spans"] = 0
    report["automatic_masked_rows"] = 0
    report["automatic_masks_by_type"] = Counter()
    report["input_by_department"] = Counter()
    for n, row in enumerate(source_rows(source), 1):
        report["input_rows"] = n
        report["input_by_department"][row["department"]] += 1
        if n % 50000 == 0:
            print(f"processed {n:,} source rows", flush=True)
        rid = row["review_id"]
        signature = hashlib.sha256(compact(list(row.values())).encode()).digest()
        if rid in seen:
            if seen[rid] != signature:
                report["conflicting_review_id"] = rid
                raise ValueError(f"Conflicting records for ID {rid!r}; inspect the source")
            excluded["duplicate"] += 1
            continue
        seen[rid] = signature
        body = row["review_text"]
        if rid in decisions and hashlib.sha256(body.encode()).hexdigest() not in checked_bodies.get(rid, ()):
            body = mask_reviewed_spans(body, decisions[rid])
            report["privacy_masked_rows"] += 1
            report["privacy_masked_spans"] += len(decisions[rid][1])
        text, counts = mask_private_identifiers(
            normalize(body), people_by_hospital.get(row["hospital_id"]), hospital_pattern,
        )
        report["automatic_masked_rows"] += int(bool(+counts))
        report["automatic_masks_by_type"].update(+counts)
        kind, reason = select_korean_review(text, row["review_language"])
        if reason:
            excluded[reason] += 1
            continue
        row["review_text"], row["text_kind"], row["review_language"] = text, kind, "ko"
        yield row


def transform(source, target, kiwi, report, hospital_pattern, people_by_hospital):
    batch = []
    saved = report["saved"]
    excluded = report["excluded"]
    excluded["emoji_only"] = 0
    report["saved_by_department"] = Counter()
    with target.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in korean_rows(source, report, hospital_pattern, people_by_hospital):
            saved[row["text_kind"]] += 1
            report["saved_by_department"][row["department"]] += 1
            batch.append(row)
            if len(batch) >= 512:
                write_batch(kiwi, writer, batch, hospital_pattern)
                batch.clear()
        write_batch(kiwi, writer, batch, hospital_pattern)
        f.flush()
        os.fsync(f.fileno())
    count = report["input_rows"]
    stages = {"input": count}
    for reason, amount in excluded.items():
        count -= amount
        stages["after_" + reason] = count
    if count != sum(saved.values()):
        raise ValueError("Source and result counts disagree")
    report["stage_counts"] = stages


def refresh_benefits(path, decisions):
    """Reclassify an existing Korean CSV and verify its unchanged review data before replacement."""
    before = sha256_file(path)
    assignments = {}
    totals = dict.fromkeys(BENEFIT_NAMES, 0)
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if reader.fieldnames not in (FIELDS, KO_OUTPUT_FIELDS):
            raise ValueError("Unexpected Korean review CSV header")
        for row in reader:
            rid = row["review_id"]
            if not rid or rid in assignments or None in row or None in row.values():
                raise ValueError(f"Malformed or duplicate review: {rid}")
            labels = received_benefits(row["review_text"], decisions) if row["text_kind"] == "ko_text" else ()
            assignments[rid] = labels
            for name in labels:
                totals[name] += 1

    summary = compact(totals)
    unchanged = [key for key in FIELDS if key not in ("review_id", "event_mentioned", "event_type")]
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+".", suffix=".tmp", delete=False) as stage:
        temp = Path(stage.name)
    try:
        restrict_output(temp)
        with path.open(encoding="utf-8-sig", newline="") as source, temp.open("w", encoding="utf-8-sig", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=KO_OUTPUT_FIELDS)
            writer.writeheader()
            for index, row in enumerate(csv.DictReader(source, strict=True)):
                labels = assignments[row["review_id"]]
                row["event_mentioned"] = "TRUE" if labels else "FALSE"
                row["event_type"] = "|".join(labels) if labels else "NULL"
                row.update({col: int(name in labels) for name, col in BENEFIT_LABEL_FLAGS})
                row[BENEFIT_TOTALS_FIELD] = summary if index == 0 else ""
                writer.writerow(row)
            out.flush()
            os.fsync(out.fileno())

        counted = dict.fromkeys(BENEFIT_NAMES, 0)
        matched = multiple = saved_rows = 0
        with path.open(encoding="utf-8-sig", newline="") as source, temp.open(encoding="utf-8-sig", newline="") as out:
            result = csv.DictReader(out, strict=True)
            if result.fieldnames != KO_OUTPUT_FIELDS:
                raise ValueError("Saved header mismatch")
            pairs = zip(csv.DictReader(source, strict=True), result, strict=True)
            for index, (old, new) in enumerate(pairs):
                rid = new["review_id"]
                if new["review_id"] != old["review_id"] or any(old[key] != new[key] for key in unchanged):
                    raise ValueError(f"Non-event data changed at review {rid}")
                labels = tuple(new["event_type"].split("|")) if new["event_type"] != "NULL" else ()
                if labels != assignments[rid] or new["event_mentioned"] != ("TRUE" if labels else "FALSE"):
                    raise ValueError(f"Event fields disagree at review {rid}")
                for name, col in BENEFIT_LABEL_FLAGS:
                    if new[col] != str(int(name in labels)):
                        raise ValueError(f"Flag disagrees at review {rid}: {name}")
                    counted[name] += int(new[col])
                if new[BENEFIT_TOTALS_FIELD] != (summary if index == 0 else ""):
                    raise ValueError("Saved totals field mismatch")
                saved_rows += 1
                matched += bool(labels)
                multiple += len(labels) > 1
        if counted != totals or saved_rows != len(assignments):
            raise ValueError("Counts differ after reopening CSV")
        if sha256_file(path) != before:
            raise ValueError("Korean CSV changed during benefit processing")
        if sha256_file(temp) != before:
            temp.replace(path)
        return {"rows": saved_rows, "with_benefits": matched, "multiple_benefits": multiple, "benefits": totals}
    finally:
        temp.unlink(missing_ok=True)


# 저장된 행의 형식과 혜택 판정이 입력 기준에 맞는지 검증한다.
def verify_csv(path, hospital_pattern, benefit_decisions):
    columns = KO_OUTPUT_FIELDS
    ids = set()
    kinds = Counter()
    departments = Counter()
    languages = Counter()
    events = Counter()
    protected_hospital_mentions = 0
    sentence_count = token_count = 0
    with path.open("rb") as f:
        if f.read(3) != b"\xef\xbb\xbf":
            raise ValueError("Missing UTF-8 BOM")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        if reader.fieldnames != columns:
            raise ValueError("Unexpected output header")
        for n, row in enumerate(reader, 1):
            if None in row or None in row.values() or any(row[k] in ("", "NULL") for k in REQUIRED):
                raise ValueError(f"Missing field or malformed row {n}")
            rid, text, kind = row["review_id"], row["review_text"], row["text_kind"]
            if rid in ids:
                raise ValueError(f"Duplicate output ID at row {n}")
            ids.add(rid)
            if select_korean_review(text, row["review_language"]) != (kind, None):
                raise ValueError(f"Selection mismatch at row {n}")
            if row["department"] not in SOURCE_DEPARTMENTS or row["review_language"] != "ko":
                raise ValueError(f"Unexpected department or language at row {n}")
            labels = received_benefits(text, benefit_decisions) if kind == "ko_text" else ()
            expected_event = ("TRUE", "|".join(labels)) if labels else ("FALSE", "NULL")
            if (row["event_mentioned"], row["event_type"]) != expected_event:
                raise ValueError(f"Event fields disagree with the review at row {n}")
            events.update(labels or ("미언급",))
            morphs = json.loads(row["morphs_by_sentence"])
            contents = json.loads(row["content_tokens_by_sentence"])
            if not isinstance(morphs, list) or not isinstance(contents, list) or len(morphs) != len(contents):
                raise ValueError(f"Invalid sentence arrays at row {n}")
            if bool(morphs) != (kind == "ko_text"):
                raise ValueError(f"Wrong sentence count for {kind} at row {n}")
            hospital_matches = list(hospital_pattern.finditer(text)) if morphs else []
            match_index = 0
            prev = 0
            review_masks = [m.span() for m in MASK.finditer(text)]
            if MASK.search(row["morphs_by_sentence"]) or MASK.search(row["content_tokens_by_sentence"]):
                raise ValueError(f"Mask remained in a token column at row {n}")
            for sent, terms in zip(morphs, contents):
                start, end = sent["start"], sent["end"]
                spans = [(a, b) for a, b in review_masks if a < end and start < b]
                if not (prev <= start < end <= len(text) and morph_sentence_text(text, start, end, spans) == sent["text"] and not text[prev:start].strip()):
                    raise ValueError(f"Invalid sentence span at row {n}")
                prev = end
                tokens = sent["tokens"]
                if (not isinstance(tokens, list) or not isinstance(terms, list)
                        or not all(isinstance(t, list) and len(t) == 3 and all(isinstance(x, str) for x in t) for t in tokens)
                        or not all(isinstance(t, str) for t in terms)):
                    raise ValueError(f"Invalid tokens at row {n}")
                if match_index < len(hospital_matches) and hospital_matches[match_index].start() < end:
                    expected_names = Counter()
                    while match_index < len(hospital_matches) and hospital_matches[match_index].start() < end:
                        match = hospital_matches[match_index]
                        if not start <= match.start() < match.end() <= end:
                            raise ValueError(f"Hospital name crossed a sentence boundary at row {n}")
                        expected_names[match.group()] += 1
                        match_index += 1
                    names = Counter(form for form, pos, _ in tokens if pos == "NNP")
                    if expected_names - names or expected_names - Counter(terms):
                        raise ValueError(f"Hospital name was not preserved in both token columns at row {n}")
                    protected_hospital_mentions += expected_names.total()
                sentence_count += 1
                token_count += len(tokens)
            if morphs and text[prev:].strip():
                raise ValueError(f"Missing end of review at row {n}")
            if match_index != len(hospital_matches):
                raise ValueError(f"Unverified hospital names at row {n}")
            kinds[kind] += 1
            departments[row["department"]] += 1
            languages[row["review_language"]] += 1
    return {"rows": len(ids), "columns": len(columns), "duplicate_ids": 0, "missing_required": 0,
            "sentences": sentence_count, "morphemes": token_count, "kinds": dict(kinds),
            "departments": dict(departments), "languages": dict(languages),
            "events": dict(events), "protected_hospital_mentions": protected_hospital_mentions}


def run(source, output, log, workers):
    if len({p.resolve() for p in (source, output, log)}) != 3:
        raise ValueError("Input, output and log must be distinct files")
    report = {"started_at": timestamp(), "rules_version": SCHEMA["version"],
              "privacy_decisions_sha256": sha256_file(PRIVACY_PATH) if PRIVACY_PATH.is_file() else None,
              "verified_bodies_sha256": sha256_file(VERIFIED_BODIES) if VERIFIED_BODIES.is_file() else None,
              "email_pattern": EMAIL_ADDRESS.pattern,
              "script_sha256": sha256_file(Path(__file__)), "schema_sha256": sha256_file(SCHEMA_PATH),
              "shared_preprocess_sha256": sha256_file(ROOT / "preprocess_emoji.py"),
              "input": str(source.resolve()), "output": str(output.resolve()), "command": subprocess.list2cmdline([sys.executable, *sys.argv]),
              "python": platform.python_version(), "packages": {p: version(p) for p in PACKAGES},
              "kiwi_model_type": "cong", "workers": workers, "input_rows": 0,
              "saved": {"ko_text": 0, "reaction_only": 0}, "excluded": dict.fromkeys(REASONS, 0)}
    temp = None
    try:
        report["input_sha256"] = sha256_file(source)
        report["benefit_rules_sha256"] = sha256_file(BENEFIT_RULES_PATH)
        report["benefit_decisions_sha256"] = sha256_file(BENEFIT_REVIEW_PATH)
        benefit_decisions = load_reviewed_benefits()
        kiwi = make_kiwi(workers)
        report["semantic_checks"] = semantic_checks(kiwi)
        hospital_pattern, people_by_hospital = review_name_patterns(source_rows(source))
        with tempfile.NamedTemporaryFile(prefix=output.name + ".", suffix=".tmp", dir=output.parent, delete=False) as f:
            temp = Path(f.name)
        restrict_output(temp)
        transform(source, temp, kiwi, report, hospital_pattern, people_by_hospital)
        print("Classifying and verifying received benefits", flush=True)
        benefits = refresh_benefits(temp, benefit_decisions)
        report["benefits"] = benefits
        events = {**benefits["benefits"], "미언급": benefits["rows"] - benefits["with_benefits"]}
        report["events"] = {label: count for label, count in events.items() if count}
        print("Reopening CSV for full validation", flush=True)
        report["validation"] = verify_csv(temp, hospital_pattern, benefit_decisions)
        if report["validation"]["kinds"] != {k: v for k, v in report["saved"].items() if v}:
            raise ValueError("Written and reopened counts disagree")
        if report["validation"]["departments"] != report["saved_by_department"]:
            raise ValueError("Written and reopened department counts disagree")
        if report["validation"]["events"] != report["events"]:
            raise ValueError("Written and reopened event counts disagree")
        report["input_final_sha256"] = sha256_file(source)
        if report["input_final_sha256"] != report["input_sha256"]:
            raise ValueError("Source changed during processing")
        if (report["benefit_rules_sha256"] != sha256_file(BENEFIT_RULES_PATH)
                or report["benefit_decisions_sha256"] != sha256_file(BENEFIT_REVIEW_PATH)):
            raise ValueError("Benefit inputs changed during processing")
        report["output_sha256"] = sha256_file(temp)
        report["output_bytes"] = temp.stat().st_size
        # Before publishing, compare past successful runs with identical input, rules and environment.
        previous = None
        if log.exists():
            with log.open(encoding="utf-8") as f:
                for line in f:
                    item = json.loads(line)
                    keys = (
                        "input_sha256", "script_sha256", "schema_sha256", "shared_preprocess_sha256",
                        "privacy_decisions_sha256", "verified_bodies_sha256", "email_pattern",
                        "benefit_decisions_sha256", "benefit_rules_sha256", "packages",
                        "kiwi_model_type", "python", "workers",
                    )
                    if item.get("status") == "verified" and all(item.get(k) == report[k] for k in keys):
                        previous = item
        if previous:
            keys = ("output_sha256", "output_bytes", "saved", "excluded", "validation")
            if any(previous[k] != report[k] for k in keys):
                raise ValueError("Reproduction mismatch with the previous successful run")
            report["reproduced_run_started_at"] = previous["started_at"]
        try:
            # Publish atomically without replacing an existing CSV, even if
            # another process creates it while preprocessing runs.
            os.link(temp, output)
            report["output_action"] = "created"
        except FileExistsError:
            if sha256_file(output) != report["output_sha256"]:
                raise FileExistsError(
                    f"기존 결과와 재현한 결과가 다릅니다. 기존 파일을 보존했습니다. "
                    f"다른 --output 경로를 지정하세요. ({output})"
                )
            report["output_action"] = "identical_existing"
        report["status"] = "verified"
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
        report["finished_at"] = timestamp()
        with log.open("a", encoding="utf-8", newline="\n") as f:
            f.write(compact(report) + "\n")
            f.flush()
            os.fsync(f.fileno())
    print(json.dumps(report, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "raw.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "preprocessed_ko.csv")
    parser.add_argument("--log", type=Path, default=SCHEMA_PATH.with_name("preprocess_ko_log.jsonl"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--benefits-only", action="store_true", help="Reclassify benefits in an existing Korean --output CSV")
    args = parser.parse_args()
    if args.benefits_only:
        print(json.dumps(refresh_benefits(args.output, load_reviewed_benefits()), ensure_ascii=False, indent=2))
    else:
        run(args.input, args.output, args.log, args.workers)

