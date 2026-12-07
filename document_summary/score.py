# 언어별 토큰화로 병원 요약의 ROUGE 점수를 계산하고 집계한다.
"""Calculate and verify ROUGE for the released hospital summaries."""

import math
import unicodedata
from collections import defaultdict
from statistics import mean

from finalize import (
    EXTRACT_COLUMNS, GENERATIVE_COLUMNS, GENERATIVE_MODELS, HERE, LANGUAGES,
    index_rows, read_csv, require, save_csv,
)

METRICS = ("rouge1", "rouge2", "rougeL", "rougeLsum")


class KiwiTokens:
    def __init__(self):
        from kiwipiepy import Kiwi
        self.kiwi = Kiwi(num_workers=1, model_type="cong")

    def tokenize(self, text):
        return [
            token.form.casefold()
            for token in self.kiwi.tokenize(unicodedata.normalize("NFKC", text))
            if any(c.isalnum() for c in token.form)
        ]


# 한국어와 영어에 맞는 토큰화 방식으로 ROUGE 평가기를 초기화한다.
def make_scorer(lang):
    from rouge_score import rouge_scorer, tokenizers

    tokenizer = KiwiTokens() if lang == "ko" else tokenizers.DefaultTokenizer(use_stemmer=True)
    return rouge_scorer.RougeScorer(METRICS, tokenizer=tokenizer, split_summaries=False), tokenizer


def self_check(scorer, tokenizer, lang):
    text = "간호사가 친절했습니다.\n오래 기다렸습니다." if lang == "ko" else "Care was kind.\nThe wait was long."
    units = tokenizer.tokenize(text)
    if len(units) < 3:
        raise AssertionError(f"Empty or ineffective {lang} tokenizer")
    identity = scorer.score(text, text)
    if not all(math.isclose(identity[m].fmeasure, 1) for m in METRICS):
        raise AssertionError(f"Identity failed for {lang}")
    reverse = scorer.score(text, "\n".join(reversed(text.splitlines())))
    if not (reverse["rougeL"].fmeasure < reverse["rougeLsum"].fmeasure and
            math.isclose(reverse["rougeLsum"].fmeasure, 1)):
        raise AssertionError(f"Lsum sentence boundary check failed for {lang}")
    if lang == "en" and scorer.score("good", "good")["rouge2"].fmeasure != 0:
        raise AssertionError("Unexpected convention for an empty bigram denominator")


SCORE_COLUMNS = tuple(metric + "_f1" for metric in METRICS)
FLAGS = ("unsupported", "reversal", "omission", "repetition", "complaint_omitted",
         "factual_or_reversal", "complaint_present")
RESULTS = HERE / "results"


def aggregate(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["language"], row["model"]].append(row)

    aggregates = {}
    for (lang, model), cases in grouped.items():
        counts = {flag: sum(int(row[flag]) for row in cases) for flag in FLAGS}
        aggregates[lang, model] = {
            "language": lang, "model": model, "hospitals": len(cases),
            "input_reviews": sum(int(row["input_review_count"]) for row in cases),
            **{column: mean(float(row[column]) for row in cases) for column in SCORE_COLUMNS},
            **{f"{flag}_hospitals": counts[flag] for flag in FLAGS},
            "complaint_omitted_rate": counts["complaint_omitted"] / counts["complaint_present"]
            if counts["complaint_present"] else "",
        }
    ordered = []
    for lang in LANGUAGES:
        final_model = GENERATIVE_MODELS[lang]
        rows_for_language = sorted(
            (row for (language, _), row in aggregates.items() if language == lang),
            key=lambda row: (row["factual_or_reversal_hospitals"], row["omission_hospitals"],
                             -row["rougeLsum_f1"], row["model"]),
        )
        require(any(row["model"] == final_model for row in rows_for_language), f"Missing final model: {lang}")
        for rank, row in enumerate(rows_for_language, 1):
            ordered.append({**row, "fidelity_first_rank": rank, "final_selected": int(row["model"] == final_model)})
    return ordered


# 요약과 참조를 병원별로 비교하고 점수표를 생성하거나 저장본을 확인한다.
def evaluate(references, output, check_saved=False):
    frozen_audit = index_rows(read_csv(RESULTS / "evaluation_by_hospital.csv"),
                             "language", "hospital_id", "model")
    rows = []
    for lang, refs in references.items():
        scorer, tokenizer = make_scorer(lang)
        self_check(scorer, tokenizer, lang)
        summaries = index_rows(read_csv(RESULTS / f"summary_{lang}.csv"), "hospital_id")
        columns = {**EXTRACT_COLUMNS, GENERATIVE_MODELS[lang]: GENERATIVE_COLUMNS[lang]}
        expected = {(lang, k[0], model) for k in refs for model in columns}
        require(expected == {k for k in frozen_audit if k[0] == lang}, f"Audit coverage mismatch: {lang}")
        for key, ref in refs.items():
            summary_row = summaries[key]
            for model, column in columns.items():
                audit = frozen_audit[lang, key[0], model]
                summary = summary_row[column]
                require(
                    summary and audit["reference_version"] == ref["reference_version"] == "v2"
                    and audit["source_review_ids_sha256"] == ref["source_review_ids_sha256"]
                    == summary_row["source_review_ids_sha256"]
                    and audit["input_review_count"] == ref["input_review_count"] == summary_row["input_review_count"]
                    and audit["model_summary"] == summary,
                    f"Changed evaluated input or prediction: {lang}/{key[0]}/{model}",
                )
                require(all(audit[f] in ("0", "1") for f in FLAGS)
                        and int(audit["complaint_omitted"]) <= int(audit["complaint_present"])
                        and int(audit["factual_or_reversal"]) ==
                        bool(int(audit["unsupported"]) or int(audit["reversal"])), f"Invalid audit flags: {key}")
                values = scorer.score(ref["reference_summary"], summary)
                fresh = {m + "_f1": values[m].fmeasure for m in METRICS}
                tokens = {"reference_tokens": len(tokenizer.tokenize(ref["reference_summary"])),
                          "summary_tokens": len(tokenizer.tokenize(summary))}
                if check_saved:
                    require(all(math.isclose(float(audit[k]), v, abs_tol=1e-9) for k, v in (fresh | tokens).items()),
                            f"Saved scores did not reproduce: {lang}/{key[0]}/{model}")
                rows.append({**audit, **fresh, **tokens})
    totals = aggregate(rows)
    if check_saved:
        saved = index_rows(read_csv(RESULTS / "evaluation_by_model.csv"), "language", "model")
        require(set(saved) == {(r["language"], r["model"]) for r in totals}, "Model table roster mismatch")
        for r in totals:
            prior = saved[r["language"], r["model"]]
            require(all(math.isclose(float(prior[k]), v, abs_tol=1e-9) if isinstance(v, (float, int))
                        else prior[k] == v for k, v in r.items()), f"Model table mismatch: {r['model']}")
    if output is not None:
        require(output.resolve() != RESULTS.resolve(), "Choose an output directory separate from the bundled results.")
        save_csv(output / "evaluation_by_hospital.csv", rows, tuple(rows[0]))
        save_csv(output / "evaluation_by_model.csv", totals, tuple(totals[0]))
    return rows, totals
