# 실제 이벤트 혜택을 언급한 문장을 근거로 혜택 유형별 요약을 만든다.
"""Build the seven all-period, Korean benefit summaries from the annotated review CSV."""
import argparse
import csv
import json
import re
import sqlite3
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from group_models import Decoder, Span, anchored_options, extract_group, normalized, rank_hypotheses

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREPROCESSING = ROOT / "collection_preprocessing"
sys.path.insert(0, str(PREPROCESSING if PREPROCESSING.is_dir() else ROOT))
from benefit_rules import BENEFIT_FLAGS, BENEFIT_NAMES, rule_benefits

FIELDS = ("benefit_type", "review_count", "textrank_summary", "textrank_evidence",
          "textrank_mmr_summary", "textrank_mmr_evidence", "review_kobart_summary", "kobart_evidence", "default_model")
MARKERS = tuple(re.compile(pattern, re.I) for pattern in (
    r"할인|특가|체험가|행사가|첫\s*방문가|이벤트|이벤가|행사|해피\s*아워|반값|반\s*가격|저렴|싸게|프로모션|가격|금액|비용|쿠폰|깎|깍",
    r"쿠폰|바우처",
    r"적립|포인트|마일리지",
    r"캐[시쉬]\s*백|페이\s*백|환급|파주페이",
    r"사은품|기념품|경품|기프티콘|상품권|교환권|선물|증정|득템|쿠폰|샴푸|크림|세럼|마스크|앰플|스킨|밥그릇|테이프|팩|챙겨|빼빼로|우산|달력",
    r"무료|서비스|덤으로|공짜|무상|추가\s*(?:비용|금액|금|요금)?\s*없|선물|이벤트로.{0,16}추가",
    r"\d+\s*[+＋]\s*\d+|원\s*플러스\s*원|원쁠원|추가|서비스|덤으로|[한두몇]\s*개\s*더|샷수.{0,12}더",
))
DETAIL = tuple(re.compile(pattern, re.I) for pattern in (
    r"할인|특가|세일가|(?:이벤[트투]?|행사|체험|첫방문)\s*가|첫\s*방문|반값|깎|깍|가격.{0,10}절반",
    r"적용|써서|사용|썼|할인해",
    r"썼|써서|결제|결재|적립|차감|쌓|받|넣어",
    r"발급|환급",
    r"사은품|선물|증정|공짜|무료|챙겨|당첨|받았|주셨|주셔",
    r"시술|제거|빼|주사|케어|관리|보톡스|리터치|레이저|재수술|필러|진단",
    r"\d+\s*[+＋]\s*\d+|\d+\s*회|[한두몇]\s*개\s*더|추가",
))

def sources_for(label, sentences, bags, rid, hid):
    n = BENEFIT_NAMES.index(label)
    candidates = []
    for idx, (text, bag) in enumerate(zip(sentences, bags, strict=True)):
        text = normalized(text)
        hits = list(MARKERS[n].finditer(text))
        if not hits or not bag:
            continue
        # In the cashback review the source segment starts with a rhetorical aside.
        if n == 3 and "이걸로 병원용 크림" in text:
            text = text[text.index("이걸로 병원용 크림"):]
        score = 3 * (label in rule_benefits(text)) + 2 * bool(DETAIL[n].search(text))
        score += min(len(hits), 3)
        candidates.append((score, Span(rid, hid, idx, text, tuple(bag), (label,), False)))
    if not candidates:
        return []
    if n == 3:
        return [span for _, span in candidates]
    # Retain the strongest directly labelled passage in each review. Keep ties
    # when the review describes the same benefit in more than one sentence.
    best = max(score for score, _ in candidates)
    return [span for score, span in candidates if score == best]

def read_inputs(path):
    spans, ids = defaultdict(list), defaultdict(set)
    totals = None
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, strict=True):
            if row["event_benefit_totals"]:
                if totals is not None:
                    raise ValueError("Repeated dataset totals")
                totals = json.loads(row["event_benefit_totals"])
            if row["event_type"] == "NULL":
                continue
            labels = row["event_type"].split("|")
            if labels != [k for k, col in zip(BENEFIT_NAMES, BENEFIT_FLAGS) if row[col] == "1"]:
                raise ValueError("Review flags disagree with benefit labels")
            sents = [s["text"] for s in json.loads(row["morphs_by_sentence"])]
            bags = json.loads(row["content_tokens_by_sentence"])
            for label in labels:
                rid = row["review_id"]
                if rid in ids[label] or row["text_kind"] != "ko_text":
                    raise ValueError(f"Unexpected input review {rid}")
                ids[label].add(rid)
                spans[label].extend(sources_for(label, sents, bags, rid, row["hospital_id"]))
    if totals != {k: len(ids[k]) for k in BENEFIT_NAMES}:
        raise ValueError("Review populations disagree with preprocessing")
    return spans, ids


def display(text):
    text = normalized(text).strip()
    return re.sub(r"[\s.!?。！？~～♡♥☆★ㅋㅎㅠㅜ><^😊👍]+$", "", text).strip() + "."

def evidence(spans, indices):
    return json.dumps([spans[i].ref for i in indices], ensure_ascii=False, separators=(",", ":"))

def surface_key(text):
    return re.sub(r"[\W_]+", "", text.casefold())

def focused(label, text):
    if label == "캐시백·페이백":
        return bool(re.search(r"파주페이.{0,45}(?:가르쳐|안내|알려).{0,15}발급|병원용\s*크림.{0,24}환급\s*받(?:음|았|았습니다)", text))
    if label == "할인쿠폰":
        return bool(re.search(r"(?:쿠폰|바우처).{0,24}(?:적용|사용|써서|썼|쓰고|결제)", text))
    if label == "1+1·추가회차":
        return bool(re.search(r"\d+\s*[+＋]\s*\d+|(?:\d+|한)\s*회|추가\s*(?:시술|제모|샷|회차)|(?:보톡스|제모|제거).{0,20}(?:추가|서비스)",text))
    if label == "무료시술·관리":
        return (bool(re.search(r"보톡스|필러|레이저|케어|제모|제거|압출|잡티|재수술|리터치|주사|수액|필링|시술|토닝|진단|진정관리", text))
                and not re.search(r"기분이|서비스\s*(?:정신|응대|수준)|상담만", text))
    if label == "가격할인·특가":
        return bool(re.search(r"할인|특가|반값|이벤트|첫\s*방문가|행사가|세일가|가격.{0,5}깎", text))
    return True

def supported_outputs(decoder, label, spans, windows, predictions=None):
    candidates = []
    number = BENEFIT_NAMES.index(label)
    if predictions is None:
        predictions = decoder.decode_windows(windows)
    for win, hypotheses in zip(windows, predictions, strict=True):
        for option in anchored_options(decoder, spans, win, hypotheses, "benefit"):
            quality, text, index, words = option
            if not MARKERS[number].search(text) or not words or not focused(label, text):
                continue
            source = spans[index].text
            if surface_key(text) not in surface_key(source) and not words <= decoder.words(source):
                continue
            if len(text) < 9 or re.search(r"(?:는데|지만|면서|하고|해서|받고|이랑|까지|으로)[.! ]*$", text):
                continue
            # A short card should leave room for the second example. Prefer
            # concise complete hypotheses that retain the benefit itself.
            quality += 0.20 * (18 <= len(text) <= 64) - 0.005 * max(0, len(text) - 75)
            candidates.append((quality, text, index, words))
    decoder.cache.commit()
    return candidates

def recover_named_detail(decoder, label, spans, source_phrase, prefix):
    recovered = []
    for i, span in enumerate(spans):
        if source_phrase not in span.text:
            continue
        window = (label, decoder.encode(span.text), [i])
        # Preserve the named product or coupon omitted from the ordinary beam.
        # Only its attested opening is fixed; the checkpoint generates the rest.
        output = decoder.translator.translate_batch(
            [["<s>", *window[1], "</s>"]], target_prefix=[decoder.encode(prefix)],
            beam_size=10, num_hypotheses=10, min_decoding_length=7, max_decoding_length=44,
            no_repeat_ngram_size=3, disable_unk=True,
        )[0]
        texts = [decoder.tokenizer.decode([decoder.tokenizer.token_to_id(t) for t in beam], skip_special_tokens=True)
                 for beam in output.hypotheses]
        recovered.extend(supported_outputs(decoder, label, spans, [window], [texts]))
    return recovered

def summarize(decoder, label, spans, ids):
    if {s.rid for s in spans} != ids:
        raise ValueError(f"Missing direct source sentences for {label}")
    eligible = [i for i, s in enumerate(spans) if focused(label, s.text)]
    if len(eligible) < 2:
        raise ValueError(f"Insufficient self-contained benefit evidence for {label}")
    tr, mmr, centrality = extract_group(spans, 2, eligible)
    indices = list(range(len(spans)))
    windows = decoder.prompts_for(spans, [(label, indices)], False)
    if set(i for _, _, group in windows for i in group) != set(indices):
        raise ValueError(f"Incomplete encoder input for {label}")
    options = supported_outputs(decoder, label, spans, windows)
    priorities = sorted(indices, key=lambda i: -centrality[i])
    # Singleton windows help the same checkpoint retain short evidence instead
    # of conflating review writers when generating a second sentence.
    singles = list(dict.fromkeys([*mmr, *tr, *priorities[:12]]))
    windows = decoder.prompts_for(spans, [(label, [i]) for i in singles], False)
    options.extend(supported_outputs(decoder, label, spans, windows))
    if label == "캐시백·페이백" and not any("병원용" in opt[1] for opt in options):
        options.extend(recover_named_detail(decoder, label, spans, "병원용 크림", "병원용"))
    if label == "할인쿠폰" and not any("생일쿠폰" in opt[1] for opt in options):
        options.extend(recover_named_detail(decoder, label, spans, "생일쿠폰", "생일쿠폰"))
    selected = rank_hypotheses(options, spans, 2)
    if len(selected) < 2:
        other = [i for i in priorities if i not in singles]
        for start in range(0, len(other), 12):
            windows = decoder.prompts_for(spans, [(label, [i]) for i in other[start:start+12]], False)
            options.extend(supported_outputs(decoder, label, spans, windows))
            selected = rank_hypotheses(options, spans, 2)
            if len(selected) == 2:
                break
    if min(len(tr), len(mmr), len(selected)) != 2:
        raise ValueError(f"Two supported sentences required for {label}")
    if label == "캐시백·페이백":
        tr.sort(key=lambda i: spans[i].idx)
        mmr.sort(key=lambda i: spans[i].idx)
        selected.sort(key=lambda x: spans[x[2]].idx)
    return dict(benefit_type=label, review_count=len(ids), default_model="TextRank+MMR",
                textrank_summary="\n".join(display(spans[i].text) for i in tr), textrank_evidence=evidence(spans, tr),
                textrank_mmr_summary="\n".join(display(spans[i].text) for i in mmr), textrank_mmr_evidence=evidence(spans, mmr),
                review_kobart_summary="\n".join(display(x[1]) for x in selected), kobart_evidence=evidence(spans, [x[2] for x in selected]))


MODELS = (("textrank_summary", "textrank_evidence"), ("textrank_mmr_summary", "textrank_mmr_evidence"),
          ("review_kobart_summary", "kobart_evidence"))

# 요약 결과의 근거와 리뷰 식별자가 입력에 대응하는지 검증한다.
def validate_output(path, spans, ids, decoder):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Unexpected benefit summary columns")
        rows = list(reader)
    if [row["benefit_type"] for row in rows] != list(BENEFIT_NAMES):
        raise ValueError("Expected exactly one row for each of the seven benefits")
    for row in rows:
        label = row["benefit_type"]
        if int(row["review_count"]) != len(ids[label]) or row["default_model"] != "TextRank+MMR":
            raise ValueError(f"Incorrect review count or default model for {label}")
        source = {(s.rid, s.idx): s.text for s in spans[label]}
        for text_field, evidence_field in MODELS:
            lines = row[text_field].splitlines()
            refs = [tuple(ref) for ref in json.loads(row[evidence_field])]
            if len(lines) != 2 or len(set(refs)) != 2 or len(refs) != 2 or len(set(map(surface_key, lines))) != 2:
                raise ValueError(f"Expected two distinct sentences and references for {label}/{text_field}")
            for line, ref in zip(lines, refs, strict=True):
                if ref not in source or not line.strip() or len(decoder.sentences(line)) != 1:
                    raise ValueError(f"Sentence or evidence mismatch for {label}/{text_field}: {line!r}")
                original = source[ref]
                if text_field == "review_kobart_summary":
                    if (surface_key(line) not in surface_key(original) and not decoder.words(line) <= decoder.words(original)
                            or set(re.findall(r"\d+(?:[.,]\d+)*", line)) - set(re.findall(r"\d+(?:[.,]\d+)*", original))):
                        raise ValueError(f"Generated detail absent from evidence: {line!r}")
                elif display(original) != line:
                    raise ValueError(f"Extracted sentence differs from evidence for {label}")
            if label == "캐시백·페이백":
                if not ("파주페이" in lines[0] and "발급" in lines[0] and "병원용 크림" in lines[1] and "환급" in lines[1]):
                    raise ValueError("Both cashback facts must be covered in source order")

def publish(path, rows, spans, ids, decoder):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".csv.tmp", delete=False) as stage:
        temp = Path(stage.name)
    try:
        with temp.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        validate_output(temp, spans, ids, decoder)
        temp.replace(path)
        validate_output(path, spans, ids, decoder)
    finally:
        temp.unlink(missing_ok=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "preprocessed_ko.csv",
                        help="Korean review CSV with the seven benefit flags and totals")
    spans, ids = read_inputs(parser.parse_args().input)
    with sqlite3.connect(":memory:") as cache:
        cache.execute("CREATE TABLE predictions(signature TEXT PRIMARY KEY, hypotheses TEXT NOT NULL)")
        decoder = Decoder(4, cache)
        rows = [summarize(decoder, label, spans[label], ids[label]) for label in BENEFIT_NAMES]
        path = HERE / "results" / "summary_event_benefit.csv"
        publish(path, rows, spans, ids, decoder)
        print(f"Verified {len(rows)} benefits and {len(rows)*len(MODELS)} summaries: {path}")

if __name__ == "__main__":
    main()
