# 한국어 원문과 영어 리뷰 번역문을 결합하고 병원별 요약을 생성·검증한다.
"""Build the translated Korean analysis corpus and resume the changed hospital summaries.

Run with the project's reviewed-summary environment:
    python hospital.py corpus
    python hospital.py summarize --threads 2
    python hospital.py verify
    python hospital.py verify-evaluation-reuse

The hospital output is results/summary_hospital.csv.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RELEASE = HERE.parent
PREPROCESSING = ROOT / "collection_preprocessing"
sys.path.insert(0, str(PREPROCESSING if PREPROCESSING.is_dir() else ROOT))
sys.path.insert(0, str(RELEASE))

import preprocess_ko as prep
from finalize import file_hash, read_csv, require, save_csv
from generate import FOCUS_SETTINGS, REVIEW_MODELS, digest

CORPUS = HERE / "combined_reviews.csv"
HOSPITALS = HERE / "results" / "summary_hospital.csv"
PREVIOUS = RELEASE / "results" / "summary_ko.csv"
BASELINE_EVIDENCE = HERE / "baseline_kobart_evidence.csv"
CHECKPOINTS = HERE / "checkpoints" / "hospital"
MARK = re.compile(r"\[(?:PII|NAME)\]", re.I)
AUDIT_REASONS = {
    "8175a6aa05e3a6efec:1": "직접 언급된 의사 두 곳에 가림 표시가 남고 영문 뒤의 단편이 생략됨",
    "e9871c2febfd6accab:1": "집도의·원장 호칭으로 번역됐으며 실명이 드러나지 않음",
    "60ee0011290e783644:1": "중복된 영문 앞 단편이 생략되고 원장 언급 네 곳에 가림 표시가 유지됨",
    "bfc834feb3c15815aa:1": "선행 기호 단편 생략. 환급 경험에 이름이나 식별 번호가 없음",
    "3d11323025b19b6b83:1": "의사 언급에 가림 표시가 유지되고 중복 단편이 생략됨",
    "f5622d4778d40f343e:1": "실장 표지 한 건이 [NAME]으로 바뀌어 같은 가림 표시로 통일",
    "ad7c2d2a008855ec43:1": "의사와 병원 답변의 발언 주체가 호칭으로만 남음",
    "6f7cebdc47f7c4c8f5:1": "피부과 원장 호칭만 남고 실명 노출 없음",
    "acb401e7c8e98a02de:1": "원장·전문의 호칭만 남고 실명 노출 없음",
    "2090eb0d1b531b2f7b:1": "반복 단편 생략. 불편 증상과 병원 대응에 실명 노출 없음",
    "165176aaf2dd16377a:1": "여자 원장님들이라는 호칭만 남고 실명 노출 없음",
}
csv.field_size_limit(128 * 1024 * 1024)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream, strict=True)


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(data, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    temp.replace(path)


def iso(raw):
    if raw in ("", "NULL"):
        return "NULL"
    return date.fromisoformat(raw).isoformat()


def prepare_translations(input_dir):
    translations = {r["review_id"]: r for r in rows(input_dir / "preprocessed_en_ko.csv")}
    english = {r["review_id"]: r for r in rows(input_dir / "preprocessed_en.csv")}
    require(english.keys() == translations.keys() and len(english) == 233, "Translation IDs differ from English input")
    raw = {}
    names = set()
    for r in rows(input_dir / "raw.csv"):
        names.add(r["hospital_name"])
        if r["review_id"] in english:
            require(r["review_id"] not in raw, "Duplicate raw review")
            raw[r["review_id"]] = r
    require(raw.keys() == english.keys(), "Missing original metadata")
    hospital_pattern = prep.hospital_name_pattern(names)
    records, audit = [], []
    for rid, tr in translations.items():
        en, src = english[rid], raw[rid]
        require(en["text_model"] == tr["text_model"] and en["hospital_id"] == tr["hospital_id"] == src["hospital_id"],
                f"Translated source mismatch: {rid}")
        source_marks = tr["text_model"].count("[PII]")
        translation_marks = tr["text_ko"].count("[PII]")
        text = prep.normalize(MARK.sub("[개인정보]", tr["text_ko"]))
        text, masked = prep.mask_private_identifiers(text, hospitals=hospital_pattern)
        require(text and prep.SYLLABLE.search(text), f"Empty Korean translation: {rid}")
        if source_marks != translation_marks:
            reason = AUDIT_REASONS.get(rid[-20:])
            require(reason, f"New marker discrepancy: {rid}")
            audit.append(dict(review_id=rid, hospital_id=src["hospital_id"], en_pii=source_marks,
                              ko_pii=translation_marks, ko_name=tr["text_ko"].count("[NAME]"),
                              extra_masks=sum(masked.values()), ai_review=reason, human_review="미검수"))
        record = {k: src.get(k, "") for k in prep.FIELDS}
        record.update(review_text=text, text_kind="ko_text", review_language="ko", source_language="en",
                      review_date=iso(src["review_date"]), event_mentioned=en["event_mentioned"].upper(),
                      event_type=en["event_type"] or "NULL")
        records.append(record)
    require(len(audit)==len(AUDIT_REASONS), "PII audit coverage changed")
    kiwi = prep.make_kiwi(workers=1)
    parsed = {}
    for text, sentences in prep.analyze_reviews(kiwi, dict.fromkeys(r["review_text"] for r in records), hospital_pattern):
        analyses, words = prep.encode_sentences(text, sentences)
        parsed[text] = (prep.compact(analyses), prep.compact(words))
    for r in records:
        r["morphs_by_sentence"], r["content_tokens_by_sentence"] = parsed[r["review_text"]]
    return records, audit


# 번역 처리 결과와 한국어 전처리본을 통합 말뭉치로 구성한다.
def build_corpus(input_dir=ROOT):
    translated, audit = prepare_translations(input_dir)
    seen, counts, event_counts = set(), Counter(), Counter()
    def combined():
        for r in rows(input_dir / "preprocessed_ko.csv"):
            if r["text_kind"] == "ko_text":
                require(r["review_id"] not in seen, "Duplicate Korean ID")
                seen.add(r["review_id"])
                counts["ko"] += 1
                if r["event_mentioned"]=="TRUE":
                    event_counts[r["event_type"]]+=1
                yield {**r, "review_date": iso(r["review_date"]), "source_language": "ko"}
        for r in translated:
            require(r["review_id"] not in seen, "Duplicated translated ID")
            seen.add(r["review_id"])
            counts["en"] += 1
            if r["event_mentioned"]=="TRUE":
                event_counts[r["event_type"]]+=1
            yield r
        require(counts=={"ko":138809, "en":233} and len(seen)==139042, f"Corpus counts changed: {counts}")
        require(event_counts=={"기타":1421,"할인":438,"프로모션":366}, f"Unexpected events: {event_counts}")
    fields = [*prep.FIELDS, "source_language"]
    save_csv(CORPUS, combined(), fields)
    save_csv(HERE/"translation_marker_audit.csv", audit, tuple(audit[0]))
    file_list = [input_dir/p for p in ("preprocessed_ko.csv","preprocessed_en.csv","preprocessed_en_ko.csv","raw.csv")]
    atomic_json(HERE/"corpus_manifest.json", {
        "inputs":{p.name:file_hash(p) for p in file_list}, "sha256":file_hash(CORPUS),
        "review_counts":counts, "events":event_counts, "pii_marker_reviews":len(audit)})
    print("corpus", counts, "events", event_counts, "pii", len(audit), flush=True)


def ref_evidence():
    evidence = {}
    for row in rows(BASELINE_EVIDENCE):
        hid = row["hospital_id"]
        require(hid not in evidence, f"Duplicate archived model record: {hid}")
        evidence[hid] = row
    return evidence


def source_hashes(reviews):
    return digest(rid for rid,_ in reviews), digest(json.dumps(pair, ensure_ascii=False) for pair in reviews)


def read_sources():
    import extract
    meta, originals, texts = {}, defaultdict(list), defaultdict(list)
    for row in rows(CORPUS):
        hid = row["hospital_id"]
        meta[hid] = (row["hospital_name"],row["department"])
        pair=(row["review_id"],row["review_text"].strip())
        texts[hid].append(pair)
        if row["source_language"]=="ko":
            originals[hid].append(pair)
    baseline={r["hospital_id"]:r for r in rows(PREVIOUS)}
    require(baseline.keys()=={h for h,g in originals.items() if len(g)>=2}, "Existing hospital roster changed")
    for hid,r in baseline.items():
        ids,body=source_hashes(sorted(originals[hid]))
        require((ids,body)==(r["source_review_ids_sha256"],r["source_content_sha256"]),f"Original hashes changed: {hid}")
    eligible={h:sorted(g) for h,g in texts.items() if len(g)>=2}
    changed={hid for hid,g in eligible.items() if len(g)>len(originals[hid])}
    require(len(eligible)==4032 and len(changed)==196 and len(changed-baseline.keys())==2, "Unexpected combined roster")
    names, offsets=extract.index_groups(CORPUS,"ko")
    require(eligible.keys()==offsets.keys(),"Corpus index inconsistency")
    return baseline,eligible,changed,names,offsets


def inference_result(hid, items, handle, names, decoder, short, tokenizer, threads):
    import extract
    from generate import ShortEvidenceDecoder, brief_praise
    candidates,reviews,meta=extract.read_bundle(hid,items,handle,names,"ko",None,None)
    texts=[s for _,s in reviews]
    baseline=extract.select_textrank(hid,items,candidates,texts,"ko")
    generic=brief_praise(texts,"ko")
    predictions=extract.summarize(candidates,generic,baseline)
    try:
        pred,_,ev,*_=decoder.focused_summary(hid,reviews)
    except ValueError:
        if short is None:
            short=ShortEvidenceDecoder("ko",threads,tokenizer)
        pred,_,ev,*_=short.focused_summary(hid,reviews)
    ids,body=source_hashes(reviews)
    evidence=[e["review_id"] for e in ev] or [r for r,_ in reviews]
    r={"language":"ko","hospital_id":hid,**meta,"input_review_count":len(items),
       "source_review_ids_sha256":ids,"source_content_sha256":body,"brief_praise":generic,
       "textrank_summary":predictions["TextRank"]["summary"],
       "textrank_review_id_sentence_index":prep.compact(predictions["TextRank"]["evidence"]),
       "textrank_mmr_summary":predictions["TextRank+MMR"]["summary"],
       "textrank_mmr_review_id_sentence_index":prep.compact(predictions["TextRank+MMR"]["evidence"]),
       "review_kobart_summary":pred,"generation_failure_reason":"","checkpoint":decoder.model,
       "model_revision":decoder.revision,"generation_settings":FOCUS_SETTINGS,
       "kobart_evidence_review_ids":prep.compact(evidence), "kobart_evidence_scope":"focus" if ev else "input",
       "summary_origin":"regenerated"}
    return r,short


# 병원별 요약 결과의 리뷰 근거가 해당 병원의 입력과 일치하는지 확인한다.
def validate_record(r, reviews):
    ids,body=source_hashes(reviews)
    require((ids,body)==(r["source_review_ids_sha256"],r["source_content_sha256"]),"Stale cache content")
    require(int(r["input_review_count"])==len(reviews) and r["generation_settings"]==FOCUS_SETTINGS and
            (r["checkpoint"],r["model_revision"])==REVIEW_MODELS["ko"][:2],"Checkpoint mismatch")
    sources={rid for rid,_ in reviews}
    for col in ("textrank_summary","textrank_mmr_summary","review_kobart_summary"):
        require(1<=len(r[col].splitlines())<=2 and r[col].strip(),"Invalid summary length")
    for kind in ("textrank","textrank_mmr"):
        refs=json.loads(r[kind+"_review_id_sentence_index"])
        require(len(refs)==len(r[kind+"_summary"].splitlines()) and all(rid in sources and i>=0 for rid,i in refs),
                "Wrong extract evidence")
    gen_ev=json.loads(r["kobart_evidence_review_ids"])
    require(bool(gen_ev) and not (set(gen_ev)-sources),"Wrong generation evidence")


def verify_extracted_sentences(records):
    expected = defaultdict(list)
    for hid, r in records.items():
        for name in ("textrank", "textrank_mmr"):
            refs = json.loads(r[name + "_review_id_sentence_index"])
            for (rid, index), sentence in zip(refs, r[name + "_summary"].splitlines(), strict=True):
                expected[rid].append((hid, index, sentence))
    matches = 0
    for row in rows(CORPUS):
        requests = expected.pop(row["review_id"], None)
        if requests:
            sentences = json.loads(row["morphs_by_sentence"])
            for hid, index, output in requests:
                require(hid == row["hospital_id"] and 0 <= index < len(sentences)
                        and " ".join(sentences[index]["text"].split()) == output,
                        f"Extracted text or hospital mismatch: {hid}/{row['review_id']}/{index}")
                matches += 1
    require(not expected, "Extracted evidence IDs missing from source")
    return matches


def run_hospitals(threads, verify_only=False):
    from generate import FocusDecoder, prepare_review_models
    from score import make_scorer
    manifest=json.loads((HERE/"corpus_manifest.json").read_text(encoding="utf-8"))
    require(file_hash(CORPUS)==manifest["sha256"],"Corpus checksum changed")
    base,groups,changed,names,offsets=read_sources()
    histories=ref_evidence()
    rows_by_id={}
    before=time.perf_counter()
    short=decoder=tokenizer=None
    if verify_only:
        records={}
        for r in rows(HOSPITALS):
            require(r["hospital_id"] not in records, f"Duplicate published hospital: {r['hospital_id']}")
            records[r["hospital_id"]]=r
        require(records.keys()==groups.keys(),"Published hospital roster mismatch")
    with CORPUS.open("rb") as src:
        # Regenerate the changed evaluation hospital first to release its reference validation early.
        for hid in sorted(groups,key=lambda h:(h!="14087",h not in changed,int(h))):
            reviews=groups[hid]
            if hid not in changed:
                r=base[hid].copy()
                archived = histories[hid]
                evidence = json.loads(archived["kobart_evidence_review_ids"])
                summary_hash = hashlib.sha256(r["review_kobart_summary"].encode("utf-8")).hexdigest()
                require(archived["summary_sha256"]==summary_hash and
                        archived["source_content_sha256"]==r["source_content_sha256"], f"Incorrect archived output: {hid}")
                r.update(kobart_evidence_review_ids=prep.compact(evidence),
                         kobart_evidence_scope=archived["kobart_evidence_scope"],summary_origin="reused")
            else:
                checkpoint=CHECKPOINTS/(hid+".json")
                if checkpoint.exists():
                    r=json.loads(checkpoint.read_text(encoding="utf-8"))
                    validate_record(r,reviews)
                elif verify_only:
                    r=records[hid]
                    require(r["summary_origin"]=="regenerated",f"Unexpected summary origin: {hid}")
                else:
                    if decoder is None:
                        prepare_review_models("ko")
                        _,tokenizer=make_scorer("ko")
                        decoder=FocusDecoder("ko",threads,tokenizer)
                    r,short=inference_result(hid,offsets[hid],src,names,decoder,short,tokenizer,threads)
                    validate_record(r,reviews)
                    atomic_json(checkpoint,r)
                    print(f"hospital {hid}: {len(list(CHECKPOINTS.glob('*.json')))}/{len(changed)} "
                          f"elapsed {time.perf_counter()-before:.1f}s",flush=True)
            validate_record(r,reviews)
            if verify_only:
                require(records[hid]=={k:str(v) for k,v in r.items()},f"Published row differs: {hid}")
            rows_by_id[hid]=r
    ordered=[rows_by_id[h] for h in sorted(groups,key=int)]
    if not verify_only:
        save_csv(HOSPITALS,ordered,tuple(ordered[0]))
        for disk,expected in zip(rows(HOSPITALS),ordered,strict=True):
            require(disk=={k:str(v) for k,v in expected.items()},"CSV write/read mismatch")
    matched_sentences=verify_extracted_sentences(rows_by_id)
    atomic_json(HERE/"hospital_validation.json", {"hospital_count":len(ordered),"reused":len(base)-len(base.keys() & changed),
                "regenerated":len(changed),"new_hospitals":sorted(changed-base.keys()),
                "source_reviews":sum(map(len,groups.values())),"verified_extracted_sentences":matched_sentences,
                "sha256":file_hash(HOSPITALS)})
    print("Verified hospitals:",len(ordered),"regenerated:",len(changed),flush=True)


def verify_evaluation_reuse():
    from finalize import EXTRACT_COLUMNS, GENERATIVE_COLUMNS, GENERATIVE_MODELS
    from score import FLAGS, METRICS, make_scorer, self_check

    ref_dir = RELEASE / "reference_validation_v2"
    ref_path = ref_dir / "reference_summaries_ko.csv"
    locked_ref = json.loads((ref_dir / "v2_reference_lock.json").read_text(encoding="utf-8"))
    require(locked_ref["sha256"]["ko"] == file_hash(ref_path), "Frozen reference changed")
    refs = {r["hospital_id"]: r for r in rows(ref_path)}
    published = {r["hospital_id"]: r for r in rows(HOSPITALS)}
    old = {r["hospital_id"]: r for r in rows(PREVIOUS)}
    unchanged = {hid for hid in refs if published[hid]["summary_origin"] == "reused"}
    require(len(unchanged) == 49 and set(refs) - unchanged == {"14087"}, "Unexpected evaluation roster")
    owners = defaultdict(set)
    for r in rows(CORPUS):
        if r["hospital_id"] in unchanged:
            owners[r["hospital_id"]].add(r["review_id"])

    audit_path = RELEASE / "results" / "evaluation_by_hospital.csv"
    columns = {**EXTRACT_COLUMNS, GENERATIVE_MODELS["ko"]: GENERATIVE_COLUMNS["ko"]}
    scorer, tokenizer = make_scorer("ko")
    self_check(scorer, tokenizer, "ko")
    seen = set()
    max_delta = 0.0
    for row in rows(audit_path):
        hid = row["hospital_id"]
        if row["language"] != "ko" or hid not in unchanged:
            continue
        model = row["model"]
        key = (hid, model)
        require(key not in seen, f"Duplicate audited output: {key}")
        seen.add(key)
        now, previous, ref = published[hid], old[hid], refs[hid]
        for field in ("input_review_count", "source_review_ids_sha256"):
            require(now[field] == previous[field] == ref[field] == row[field], f"Changed {field}: {key}")
        require(now["source_content_sha256"] == previous["source_content_sha256"], f"Changed input text: {key}")
        pred = now[columns[model]]
        require(pred == previous[columns[model]] == row["model_summary"], f"Changed prediction: {key}")
        ev = json.loads(row["evidence_review_ids"])
        require(all(rid in owners[hid] for rid in ev), f"Audit evidence from another hospital: {key}")
        require(all(row[f] in ("0", "1") for f in FLAGS), f"Invalid audit flags: {key}")
        require(row["reference_version"] == ref["reference_version"] == "v2", f"Changed reference version: {key}")
        scores = scorer.score(ref["reference_summary"], pred)
        for metric in METRICS:
            max_delta = max(max_delta, abs(scores[metric].fmeasure - float(row[metric + "_f1"])))
    require(seen == {(hid, model) for hid in unchanged for model in columns}, "Incomplete audit roster")
    require(max_delta <= 1e-9, f"Recalculated scores differ: {max_delta}")
    result = {"unchanged_hospitals": len(unchanged), "hospital_model_pairs": len(seen),
              "rouge_values_recalculated": len(seen) * len(METRICS),
              "maximum_absolute_rouge_difference": max_delta, "changed_evaluation_hospital": "14087",
              "locked_ko_reference_sha256": file_hash(ref_path), "original_audit_sha256": file_hash(audit_path),
              "new_hospital_result_sha256": file_hash(HOSPITALS), "checked_hospital_ids": sorted(unchanged, key=int),
              "status": "AI 작성·AI 검토, 사람 미검수"}
    atomic_json(HERE / "evaluation" / "hospital_reuse_validation.json", result)
    print("Verified evaluation reuse:", len(unchanged), "hospitals,", len(seen), "outputs, max delta", max_delta)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("corpus","summarize","verify","verify-evaluation-reuse"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--input-dir",type=Path,default=ROOT,help="Directory with the four private source CSV files")
    args=p.parse_args()
    if args.action=="corpus":
        build_corpus(args.input_dir)
    elif args.action=="verify-evaluation-reuse":
        verify_evaluation_reuse()
    else:
        run_hospitals(args.threads,verify_only=args.action=="verify")
