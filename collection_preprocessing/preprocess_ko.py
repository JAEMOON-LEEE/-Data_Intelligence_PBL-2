"""한국어 병원 리뷰를 선별하고 Kiwi 문장·형태소를 CSV에 저장한다."""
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
import unicodedata
from collections import Counter
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path

import regex
from kiwipiepy import Kiwi


ROOT = Path(__file__).resolve().parent
SCHEMA_PATH = ROOT / "preprocess_schema.json"
if not SCHEMA_PATH.is_file():
    SCHEMA_PATH = ROOT / "전처리" / SCHEMA_PATH.name
SCHEMA = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
FIELDS = list(SCHEMA["columns"])
SOURCE_FIELDS = FIELDS[:12]
REQUIRED = [key for key, spec in SCHEMA["columns"].items() if not spec["nullable"]]
REASONS = ("duplicate", "empty", "masked_only", "no_content", "uninterpretable_jamo", "other_language", "advertising")
KST = timezone(timedelta(hours=9))
csv.field_size_limit(128 * 1024 * 1024)
MASK = re.compile(r"\[(?:개인정보|건강정보)\]")
# Keep offline preprocessing independent of the optional collection/archive tools.
EMAIL_ADDRESS = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![A-Za-z0-9-])",
    re.ASCII | re.IGNORECASE,
)
CONTROLS = regex.compile(r"[\p{Cc}\u200b\u2060\ufeff\u00ad\u202a-\u202e\u2066-\u2069]")
HSPACE = regex.compile(r"[^\S\n]+")
REACTION = regex.compile(
    r"(?:[#*0-9]\ufe0f?\u20e3|\p{Regional_Indicator}{2}|"
    r"\p{Extended_Pictographic}(?:\ufe0f|\p{Emoji_Modifier}|[\U000e0020-\U000e007f])*"
    r"(?:\u200d\p{Extended_Pictographic}(?:\ufe0f|\p{Emoji_Modifier})*)*|"
    r"ㅂㄷ(?:ㅂㄷ)+|ㅎ?ㄷ{2,}|ㄱㅅ|ㅇㅋ|ㅇㅈ|ㅇ+|ㄴ{2,}|ㅉ{2,}|ㅊ{2,}|ㅡ{2,}|[ㅋㅎㅠㅜ]+|(?<![A-Za-z])T[_-]T(?![A-Za-z]))"
)
HANGUL = regex.compile(r"\p{Script=Hangul}")
SYLLABLE = re.compile(r"[가-힣]")
LETTER = regex.compile(r"\p{L}")
MEDICAL = re.compile(r"(?<![A-Za-z])(?:MRI|CT|X[- ]?ray|PET|ICU|ENT|IV|PCR|CCTV|PT)(?![A-Za-z])", re.I)
PROMOTER = re.compile(r"(?:저희\s*(?:병원|의원|치과|클리닉|센터|의료진)|"
                      r"저희(?:가|는)\s*(?:직접\s*)?준비한|"
                      r"(?<![가-힣])(?:본원|당원)(?:에서는|에서|으로|은))")
OFFER = re.compile(r"(?:오픈\s*(?:기념|특가)|한정\s*(?:특가|할인)|선착순\s*\d+\s*명|특별\s*할인가)")
CALL_TO_ACTION = re.compile(r"(?:예약|구매|신청|상담|문의|연락|방문)[을를]?\s*(?:해\s*주세[요용]|하세요|해보세요|주세요|바랍니다|주십시오)")
POS_KEEP = {"NNG", "NNP", "NNB", "NP", "NR", "VV", "VA", "VX", "VCP", "VCN", "MAG",
            "MM", "SL", "SH", "SN", "XR", "IC", "XSV", "XSA", "XSM", "W_EMOJI"}
PREDICATES = {"VV", "VA", "VX", "XSV", "XSA", "VCP", "VCN"}
# Attested compounds that also occur with nonstandard spacing. A prefix inside
# the previous word (e.g. the last syllable of 너무) cannot bridge that space.
SPACED_COMPOUNDS = set("불친절 불필요 불만족 불편 불가능 불충분 불쾌 불성실 불안 불합리 불명확 비급여 비추천 비위생 비효율 비양심 비협조 비수면 무성의 무책임 무관심 무통 무례 무응답 미숙 미흡 재방문 재검사 재진료 재수술 초음파 대만족".split())
PACKAGES = ("kiwipiepy", "kiwipiepy_model", "regex", "numpy")
PRIVACY_PATH = SCHEMA_PATH.with_name("개인정보_잔존후보_점검.csv")
VERIFIED_BODIES = ROOT / "보관본" / "검증된_가림본문.json"


def timestamp():
    return datetime.now(KST).isoformat(timespec="seconds")


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def sha256_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def normalize(text):
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    # Preserve line breaks and the ZWJ/variation selectors in composed emoji.
    lines = (HSPACE.sub(" ", CONTROLS.sub(" ", line)).strip() for line in text.split("\n"))
    return "\n".join(lines).strip()


def select_review(text, language):
    """Return (kind, primary exclusion reason) from a normalized review."""
    if not text or text.upper() == "NULL":
        return None, "empty"
    visible = MASK.sub(" ", text)
    without_reactions, reactions = REACTION.subn(" ", visible)
    if reactions and not regex.search(r"[\p{L}\p{N}]", without_reactions):
        return "reaction_only", None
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
    if CALL_TO_ACTION.search(visible) and (PROMOTER.search(visible) or OFFER.search(visible)):
        return None, "advertising"
    return "ko_text", None


def make_kiwi(workers=4):
    kiwi = Kiwi(num_workers=workers, model_type="cong")
    for form in ("[개인정보]", "[건강정보]"):
        kiwi.add_user_word(form, "NNP", score=5.0)
    return kiwi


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
        content.append(comparison_terms(text, sentence_tokens, [(a, b) for a, b in spans if start <= a and b <= end]))
    return analyses, content


def rouge_tokens(kiwi, sentence):
    """Use identically on a reference and its prediction, one sentence at a time."""
    return [token.form for token in kiwi.tokenize(normalize(sentence))]


def semantic_checks(kiwi):
    examples = [
        ("친절하지 않았어요", "ko", "ko_text", None), ("MRI 설명이 좋았어요", "ko", "ko_text", None),
        ("할인받았어요", "ko", "ko_text", None), ("굿", "ko", "ko_text", None),
        ("별로", "ko", "ko_text", None), ("안 아파요", "ko", "ko_text", None),
        ("👍", "unknown", "reaction_only", None), ("❤️", "unknown", "reaction_only", None),
        ("👩🏽‍⚕️", "unknown", "reaction_only", None), ("ㅠㅠ", "ko", "reaction_only", None),
        ("ㅋㅋ", "ko", "reaction_only", None), ("[건강정보].", "ko", None, "masked_only"),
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
        if select_review(normalize(raw), language) != (kind, reason):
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
    return len(examples) + len(texts) + len(compounds) + 3


def load_reviewed_masks(path):
    decisions = {}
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
            yield row


def write_batch(kiwi, writer, batch):
    # Analyze repeated texts only once within the batch, retaining all review IDs and ordering.
    unique = dict.fromkeys(r["review_text"] for r in batch if r["text_kind"] == "ko_text")
    sentence_lists = kiwi.split_into_sents(unique, return_tokens=True) if unique else ()
    encoded = {}
    for text, sentences in zip(unique, sentence_lists, strict=True):
        morphs, content = encode_sentences(text, sentences)
        encoded[text] = compact(morphs), compact(content)
    for row in batch:
        morphs, content = encoded[row["review_text"]] if row["text_kind"] == "ko_text" else ("[]", "[]")
        writer.writerow({**row, "morphs_by_sentence": morphs, "content_tokens_by_sentence": content})


def transform(source, target, kiwi, report):
    seen = {}
    batch = []
    saved = report["saved"]
    excluded = report["excluded"]
    decisions = load_reviewed_masks(PRIVACY_PATH)
    checked_bodies = json.loads(VERIFIED_BODIES.read_text(encoding="utf-8")) if VERIFIED_BODIES.is_file() else {}
    report["privacy_masked_rows"] = report["privacy_masked_spans"] = 0
    report["email_masked_rows"] = report["email_masked_spans"] = 0
    with target.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for n, row in enumerate(source_rows(source), 1):
            report["input_rows"] = n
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
            if "@" in body:
                body, number = EMAIL_ADDRESS.subn("[개인정보]", body)
                report["email_masked_rows"] += int(number != 0)
                report["email_masked_spans"] += number
            text = normalize(body)
            kind, reason = select_review(text, row["review_language"])
            if reason:
                excluded[reason] += 1
            else:
                saved[kind] += 1
                row["review_text"], row["text_kind"] = text, kind
                batch.append(row)
            if len(batch) >= 512:
                write_batch(kiwi, writer, batch)
                batch.clear()
            if n % 50000 == 0:
                print(f"processed {n:,} source rows", flush=True)
        write_batch(kiwi, writer, batch)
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


def verify_csv(path):
    ids = set()
    kinds = Counter()
    sentence_count = token_count = 0
    with path.open("rb") as f:
        if f.read(3) != b"\xef\xbb\xbf":
            raise ValueError("Missing UTF-8 BOM")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        if reader.fieldnames != FIELDS:
            raise ValueError("Unexpected output header")
        for n, row in enumerate(reader, 1):
            if None in row or None in row.values() or any(row[k] in ("", "NULL") for k in REQUIRED):
                raise ValueError(f"Missing field or malformed row {n}")
            rid, text, kind = row["review_id"], row["review_text"], row["text_kind"]
            if rid in ids:
                raise ValueError(f"Duplicate output ID at row {n}")
            ids.add(rid)
            if select_review(text, row["review_language"]) != (kind, None):
                raise ValueError(f"Selection mismatch at row {n}")
            morphs = json.loads(row["morphs_by_sentence"])
            contents = json.loads(row["content_tokens_by_sentence"])
            if not isinstance(morphs, list) or not isinstance(contents, list) or len(morphs) != len(contents):
                raise ValueError(f"Invalid sentence arrays at row {n}")
            if bool(morphs) != (kind == "ko_text"):
                raise ValueError(f"Wrong sentence count for {kind} at row {n}")
            prev = 0
            review_masks = [m.span() for m in MASK.finditer(text)]
            if MASK.search(row["morphs_by_sentence"]):
                raise ValueError(f"Mask remained in morphology at row {n}")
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
                sentence_count += 1
                token_count += len(tokens)
            if morphs and text[prev:].strip():
                raise ValueError(f"Missing end of review at row {n}")
            kinds[kind] += 1
    return {"rows": len(ids), "columns": len(FIELDS), "duplicate_ids": 0, "missing_required": 0,
            "sentences": sentence_count, "morphemes": token_count, "kinds": dict(kinds)}


def run(source, output, log, workers):
    if len({p.resolve() for p in (source, output, log)}) != 3:
        raise ValueError("Input, output and log must be distinct files")
    report = {"started_at": timestamp(), "rules_version": SCHEMA["version"],
              "privacy_decisions_sha256": sha256_file(PRIVACY_PATH),
              "verified_bodies_sha256": sha256_file(VERIFIED_BODIES) if VERIFIED_BODIES.is_file() else None,
              "email_pattern": EMAIL_ADDRESS.pattern,
              "script_sha256": sha256_file(Path(__file__)), "schema_sha256": sha256_file(SCHEMA_PATH),
              "input": str(source.resolve()), "output": str(output.resolve()), "command": subprocess.list2cmdline([sys.executable, *sys.argv]),
              "python": platform.python_version(), "packages": {p: version(p) for p in PACKAGES},
              "kiwi_model_type": "cong", "workers": workers, "input_rows": 0,
              "saved": {"ko_text": 0, "reaction_only": 0}, "excluded": dict.fromkeys(REASONS, 0)}
    temp = None
    try:
        report["input_sha256"] = sha256_file(source)
        kiwi = make_kiwi(workers)
        report["semantic_checks"] = semantic_checks(kiwi)
        with tempfile.NamedTemporaryFile(prefix=output.name + ".", suffix=".tmp", dir=output.parent, delete=False) as f:
            temp = Path(f.name)
        transform(source, temp, kiwi, report)
        print("Reopening CSV for full validation", flush=True)
        report["validation"] = verify_csv(temp)
        if report["validation"]["kinds"] != {k: v for k, v in report["saved"].items() if v}:
            raise ValueError("Written and reopened counts disagree")
        report["input_final_sha256"] = sha256_file(source)
        if report["input_final_sha256"] != report["input_sha256"]:
            raise ValueError("Source changed during processing")
        report["output_sha256"] = sha256_file(temp)
        report["output_bytes"] = temp.stat().st_size
        # Before publishing, compare past successful runs with identical input, rules and environment.
        previous = None
        if log.exists():
            with log.open(encoding="utf-8") as f:
                for line in f:
                    item = json.loads(line)
                    keys = ("input_sha256", "script_sha256", "schema_sha256", "privacy_decisions_sha256", "verified_bodies_sha256", "email_pattern", "packages", "kiwi_model_type", "python", "workers")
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
    parser.add_argument("--log", type=Path, default=SCHEMA_PATH.with_name("preprocess_log.jsonl"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.input, args.output, args.log, args.workers)

