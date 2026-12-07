# 병원별 요약 모델 준비, 한국어·영어 요약 생성 및 성능 검증 명령을 제공한다.
"""Run or verify the Korean and English hospital review summaries."""

import argparse
import json
from pathlib import Path

from finalize import GENERATIVE_COLUMNS, HERE, LANGUAGES, require, save_csv

FIELDS = (
    "language", "hospital_id", "hospital_name", "department", "input_review_count",
    "source_review_ids_sha256", "source_content_sha256", "brief_praise",
    "textrank_summary", "textrank_review_id_sentence_index",
    "textrank_mmr_summary", "textrank_mmr_review_id_sentence_index",
)
GENERATION_FIELDS = ("generation_failure_reason", "checkpoint", "model_revision", "generation_settings")


# 병원별 리뷰를 읽어 추출형·생성형 결과와 근거 정보를 저장한다.
def summarize(lang, source, output, threads, hospital_id=None, limit=None):
    import extract
    from generate import (
        FOCUS_SETTINGS, FocusDecoder, ShortEvidenceDecoder, brief_praise, digest, prepare_review_models,
    )
    from score import make_scorer

    require(output.resolve() != source.resolve(), "Choose an output that is separate from the input CSV.")
    require(output.resolve() not in {(HERE / "results" / f"summary_{x}.csv").resolve() for x in LANGUAGES},
            "Choose an output that is separate from the bundled results.")
    names, groups = extract.index_groups(source, lang)
    require(groups, f"No eligible hospitals in {source}")
    if hospital_id:
        require(hospital_id in groups, f"No eligible hospital with ID {hospital_id}")
        groups = {hospital_id: groups[hospital_id]}
    if limit is not None:
        from itertools import islice
        groups = dict(islice(groups.items(), limit))
    prepare_review_models(lang)
    _, tokenizer = make_scorer(lang)
    decoder = FocusDecoder(lang, threads, tokenizer)
    short_decoder = None
    nlp = None
    if lang == "en":
        import spacy
        nlp = spacy.load("en_core_web_sm", disable=["ner"])
    column = GENERATIVE_COLUMNS[lang]
    failed = 0

    def rows():
        nonlocal short_decoder, failed
        with source.open("rb") as handle:
            for number, (hid, items) in enumerate(groups.items(), 1):
                candidates, reviews, metadata = extract.read_bundle(
                    hid, items, handle, names, lang, nlp, extract.clean_tokens if nlp else None
                )
                baseline = extract.select_textrank(hid, items, candidates, [text for _, text in reviews], lang)
                generic = brief_praise([text for _, text in reviews], lang)
                selected = extract.summarize(candidates, generic, baseline)
                failure = ""
                try:
                    prediction, *_ = decoder.focused_summary(hid, reviews)
                except ValueError as error:
                    prediction, failure = "", str(error)
                    if lang == "ko":
                        if short_decoder is None:
                            short_decoder = ShortEvidenceDecoder(lang, threads, tokenizer)
                        try:
                            prediction, *_ = short_decoder.focused_summary(hid, reviews)
                            failure = ""
                        except ValueError as retry_error:
                            failure = str(retry_error)
                failed += bool(failure)
                if number % 100 == 0:
                    print(f"{lang}: {number}/{len(groups)}", flush=True)
                yield {
                    "language": lang, "hospital_id": hid, **metadata, "input_review_count": len(items),
                    "source_review_ids_sha256": baseline["source_review_ids_sha256"],
                    "source_content_sha256": digest(json.dumps(row, ensure_ascii=False) for row in reviews),
                    "brief_praise": generic,
                    "textrank_summary": selected["TextRank"]["summary"],
                    "textrank_review_id_sentence_index": json.dumps(selected["TextRank"]["evidence"]),
                    "textrank_mmr_summary": selected["TextRank+MMR"]["summary"],
                    "textrank_mmr_review_id_sentence_index": json.dumps(selected["TextRank+MMR"]["evidence"]),
                    column: prediction, "generation_failure_reason": failure, "checkpoint": decoder.model,
                    "model_revision": decoder.revision, "generation_settings": FOCUS_SETTINGS,
                }

    save_csv(output, rows(), (*FIELDS, column, *GENERATION_FIELDS))
    print(f"{lang}: {len(groups)} hospitals, {failed} generation failures → {output.resolve()}")
    return failed


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("Enter an integer greater than zero.")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify-references", help="Check v2 references and the saved AI review records.")
    score = commands.add_parser("evaluate", help="Recompute ROUGE and verify the bundled score tables.")
    score.add_argument("--output-dir", type=Path, default=None)
    prepare = commands.add_parser("prepare", help="Download the pinned review checkpoint and convert it to INT8.")
    prepare.add_argument("language", choices=(*LANGUAGES, "both"))
    run = commands.add_parser("summarize", help="Run TextRank, TextRank+MMR and KoBART/BART on a preprocessed CSV.")
    run.add_argument("language", choices=LANGUAGES)
    run.add_argument("--input", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--hospital-id")
    run.add_argument("--limit", type=positive_int)
    run.add_argument("--threads", type=positive_int, default=4)
    args = parser.parse_args()
    if args.command in ("verify-references", "evaluate"):
        from revalidate import verify_references

        references = verify_references()
        print("Verified v2 references: " + ", ".join(f"{k}={len(v)}" for k, v in references.items()))
        if args.command == "evaluate":
            from score import evaluate

            rows, totals = evaluate(references, args.output_dir, check_saved=True)
            print(f"Reproduced {len(rows)} hospital/model scores and {len(totals)} model aggregates")
            for r in totals:
                selected = " [final]" if r["final_selected"] else ""
                print(f"{r['language']}  {r['model']}{selected}  ROUGE-Lsum {r['rougeLsum_f1']:.4f}")
    elif args.command == "prepare":
        from generate import REVIEW_MODELS, prepare_review_models

        for language in LANGUAGES if args.language == "both" else (args.language,):
            prepare_review_models(language)
            print(f"{language}: {REVIEW_MODELS[language][0]} @ {REVIEW_MODELS[language][1]}")
    else:
        failures = summarize(args.language, args.input, args.output, args.threads, args.hospital_id, args.limit)
        return int(failures != 0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
