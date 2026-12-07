# 통합 요약 결과를 참조 요약과 비교해 지표를 집계하고 공개 평가표를 검증한다.
"""Recalculate Kiwi ROUGE and join independently recorded AI judgments for six tasks."""
import argparse
import csv
import json
import math
import sqlite3
import sys
from collections import defaultdict
from statistics import mean

from evaluation_sources import BASE, FAMILIES, FILE_NAMES, HERE, WORK, digest, read_csv, write_csv
from reference_review import reference_signature
sys.path.insert(0,str(BASE))
from score import METRICS, make_scorer, self_check

METHODS={"TextRank":"textrank_summary","TextRank+MMR":"textrank_mmr_summary","KoBART (수정)":"review_kobart_summary"}
FLAGS=("unsupported","reversal","omission","repetition")
METRIC_COLS=tuple(k+"_f1" for k in METRICS)
OUT=WORK/"results"
MODEL_IDS={"Codex GPT-6.2-Astra":"gpt-6.2-astra","Codex (GPT-6.2-Astra)":"gpt-6.2-astra"}


def unique(rows,fields):
    found={}
    for row in rows:
        k=tuple(row[f] for f in fields)
        if k in found: raise ValueError(f"Duplicate input {k}")
        found[k]=row
    return found


def load_reference(sample,old,old_audits):
    family=sample["family"]; key=sample["key"]; tag=sample["tag"]
    if family=="hospital" and sample["reused_v2"]=="1":
        prior=old[key,]; a=old_audits[key,]
        assert prior["source_review_ids_sha256"]==sample["input_ids_sha256"]==a["input_ids_sha256"]
        return {"reference_summary":prior["reference_summary"],"source_count":int(sample["input_review_count"]),
                "inspected_reviews":int(sample["input_review_count"]),"model":prior["generator_model"],
                "effort":prior["reasoning_effort"],"verification_label":prior["adjudicator"],"status":a["status"],
                "review_note":a["reason"],"claims":json.loads(a["claims_and_evidence"]),
                "reference_origin":"v2_reused","input_ids_sha256":sample["input_ids_sha256"]}
    path=WORK/"validated"/(tag+".json")
    if not path.is_file(): return None
    ref=json.loads(path.read_text(encoding="utf-8"))
    assert ref["key"]==key and ref["family"]==family and ref["input_ids_sha256"]==sample["input_ids_sha256"]
    if family!="hospital":
        packet=json.loads((WORK/"source_packets"/(tag+".json")).read_text(encoding="utf-8"))
        source=packet.pop("리뷰")
        packet.pop("id_map")
        if ref.get("packet_hash")!=reference_signature(packet,source):
            return None
        independent=WORK/"separate_reviews"/(tag+".json")
        if independent.is_file() and not allow_reference_match(ref,independent):
            raise ValueError(f"Independent reference was superseded; re-run import_verified_reference.py --publish-all ({tag})")
    return {**ref,"reference_origin":"combined_new"}


def allow_reference_match(reference,path):
    reviewed=json.loads(path.read_text(encoding="utf-8"))
    return (reference.get("verification_model")==reviewed["model"]
            and reference["reference_summary"]=="\n".join(s["text"] for s in reviewed["sentences"]))


def load_audits(sample,legacy):
    if sample["family"]=="hospital":
        if sample["reused_v2"]=="1":
            return {m:legacy[sample["key"],m] for m in METHODS}
        path=WORK/"hospital_14087_audit.json"
    else: path=WORK/"error_audits"/(sample["tag"]+".json")
    if not path.is_file(): return {}
    result=json.loads(path.read_text(encoding="utf-8"))
    assert result.get("input_ids_sha256",result.get("source_review_ids_sha256"))==sample["input_ids_sha256"]
    return {r["model"]:r for r in result["judgments"]}


# 평가 표본별 모델 결과와 참조를 연결해 그룹별 점수를 계산한다.
def score_families(families,allow_partial):
    scorer,tokenizer=make_scorer("ko"); self_check(scorer,tokenizer,"ko")
    old=unique(read_csv(BASE/"reference_validation_v2"/"reference_summaries_ko.csv"),["hospital_id"])
    old_au=unique(read_csv(BASE/"reference_validation_v2"/"validation_audit_ko.csv"),["hospital_id"])
    legacy=unique((r for r in read_csv(BASE/"results"/"evaluation_by_hospital.csv") if r["language"]=="ko"),
                  ["hospital_id","model"])
    results=[]; refs=[]; expected=0
    for family in families:
        samples=list(read_csv(WORK/"samples"/(family+".csv"))); expected+=len(samples)*3
        path=HERE/"results"/("summary_"+FILE_NAMES[family]+".csv")
        group_rows=unique(read_csv(path),["hospital_id" if family=="hospital" else "key"]) if path.exists() else {}
        if family=="region" and group_rows and not all(r.get("group_model_input_protocol") for r in group_rows.values()):
            if not allow_partial:
                raise ValueError("The final common-input region CSV has not been published yet")
            frozen={s["key"] for s in samples}
            with sqlite3.connect((HERE/"checkpoints/group_models.sqlite").as_uri()+"?mode=ro",uri=True) as db:
                saved=(json.loads(value) for key,value in db.execute("SELECT key,row FROM results WHERE family='region'") if key in frozen)
                group_rows={(r["key"],):r for r in saved if r["summary_status"]=="ok" and
                            r.get("group_model_input_protocol")=="identical-candidate-sentences-aspect-windows-v2"}
        for s in samples:
            key=s["key"]
            ref=load_reference(s,old,old_au)
            if not ref: continue
            author=ref["model"]
            verifier=ref.get("verification_model",author if family!="hospital" else "")
            refs.append({"family":family,"key":key,"input_review_count":s["input_review_count"],
                         "input_ids_sha256":s["input_ids_sha256"],"reference_summary":ref["reference_summary"],
                         "reference_origin":ref["reference_origin"],"authoring_model":MODEL_IDS.get(author,author),
                         "verification_model":MODEL_IDS.get(verifier,verifier),
                         "authoring_effort":ref.get("effort",""), "verification_label":ref.get("verification_label",""),
                         "inspected_reviews":ref["inspected_reviews"],"verification":ref["status"],
                         "review_note":ref["review_note"],"claims":json.dumps(ref["claims"],ensure_ascii=False)})
            if (key,) not in group_rows: continue
            pred=group_rows[key,]
            assert pred["source_review_ids_sha256"]==s["input_ids_sha256"]
            judgments=load_audits(s,legacy)
            for method,col in METHODS.items():
                hyp=pred[col]; reference=ref["reference_summary"]
                score=scorer.score(reference,hyp)
                judgment=judgments.get(method)
                row={"family":family,"key":key,"model":method,"input_review_count":s["input_review_count"],
                     "input_ids_sha256":s["input_ids_sha256"],"reference_origin":ref["reference_origin"],
                     "reference_summary":reference,"model_summary":hyp,
                     **{k+"_f1":score[k].fmeasure for k in METRICS},
                     "generation_empty":int(not bool(hyp.strip())),
                     "summary_status":"ok" if hyp.strip() else pred.get("summary_status","generation_failure"),
                     "generation_failure_reason":pred.get("generation_failure_reason","") if not hyp.strip() else ""}
                if judgment:
                    if "model_summary" in judgment: assert hyp==judgment["model_summary"]
                    elif digest(hyp)!=judgment["summary_sha256"]:
                        if not allow_partial:
                            raise ValueError(f"Stale source judgment: {family}/{key}/{method}")
                        judgment=None
                if judgment:
                    if s["reused_v2"]=="1":
                        assert all(math.isclose(float(judgment[f]),row[f],abs_tol=1e-10) for f in METRIC_COLS)
                    note=judgment.get("audit_note",judgment.get("reason",""))
                    assert note and all(int(judgment[f]) in (0,1) for f in FLAGS)
                    evidence=judgment["evidence_review_ids"]
                    if isinstance(evidence,str): evidence=json.loads(evidence)
                    assert evidence
                    row.update({f:int(judgment[f]) for f in FLAGS},audit_note=note,
                               uncertain=judgment.get("uncertain",""),
                               evidence_review_ids=json.dumps(evidence,ensure_ascii=False),audit_status="AI 원문 대조·사람 미검수")
                else: row.update({f:"" for f in FLAGS},audit_note="",uncertain="",evidence_review_ids="",audit_status="대기")
                results.append(row)
    audited=sum(r["audit_status"]!="대기" for r in results)
    print(f"References {len(refs)}/{expected//3}; ROUGE {len(results)}/{expected}; source audits {audited}/{expected}",flush=True)
    if not allow_partial and (expected!=len(results) or audited!=expected):
        raise ValueError("Missing predictions, references, or audits. Frozen sample must be fully evaluated.")
    complete_six=not allow_partial and set(families)==set(FAMILIES) and len(results)==expected and audited==expected
    dest=OUT if complete_six else WORK/"progress"/("-".join(families))
    if refs: write_csv(dest/"reference_summaries.csv",refs,tuple(refs[0]))
    if results: write_csv(dest/"evaluation_by_group.csv",results,tuple(results[0]))
    collected, overall = evaluation_tables(results, complete_six)
    if collected: write_csv(dest/"evaluation_by_type.csv",collected,tuple(collected[0]))
    if overall: write_csv(dest/"evaluation_overall.csv",overall,tuple(overall[0]))
    return dest


def evaluation_tables(results, complete_six):
    by_key=defaultdict(list)
    for row in results: by_key[row["family"],row["model"]].append(row)
    collected=[]
    for (family,method),rows in by_key.items():
        done=[r for r in rows if r["audit_status"]!="대기"]
        collected.append({"family":family,"model":method,"groups":len(rows),"audited":len(done),
            "empty_summaries":sum(r["generation_empty"] for r in rows),
            **{f:mean(r[f] for r in rows) for f in METRIC_COLS},
            **{f+"_groups":sum(r[f] for r in done) for f in FLAGS},
            "uncertainty_assessed_groups":sum(r["uncertain"]!="" for r in done),
            "uncertain_groups":sum(int(r["uncertain"]) for r in done if r["uncertain"]!="")})
    overall=[]
    if complete_six:
        for model in METHODS:
            rows=[r for r in collected if r["model"]==model]
            assert len(rows)==6
            overall.append({"model":model,"types":len(rows),"sample_groups":sum(r["groups"] for r in rows),
                            "empty_summaries":sum(r["empty_summaries"] for r in rows),
                            **{f:mean(r[f] for r in rows) for f in METRIC_COLS},
                            **{f+"_macro_rate":mean(r[f+"_groups"]/r["audited"] for r in rows) for f in FLAGS}})
    return collected, overall


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare_values(row, expected, context):
    require(row.keys() == expected.keys(), f"Column mismatch: {context}")
    for name, value in expected.items():
        if isinstance(value, float):
            matches = math.isclose(float(row[name]), value, rel_tol=0, abs_tol=1e-12)
        else:
            matches = row[name] == str(value)
        require(matches, f"Published value differs: {context}/{name}")


def verify_published():
    """Check final scores from only samples, references, predictions and fixed judgments."""
    scorer, tokenizer = make_scorer("ko")
    self_check(scorer, tokenizer, "ko")
    references = unique(read_csv(OUT/"reference_summaries.csv"), ("family", "key"))
    archived = unique(read_csv(OUT/"evaluation_by_group.csv"), ("family", "key", "model"))
    results = []
    seen = set()
    for family in FAMILIES:
        identifier = "hospital_id" if family == "hospital" else "key"
        path = HERE/"results"/("summary_"+FILE_NAMES[family]+".csv")
        predictions = unique(read_csv(path), (identifier,))
        for sample in read_csv(WORK/"samples"/(family+".csv")):
            key = sample["key"]
            source_key = (family, key)
            require(sample["family"] == family and source_key not in seen, f"Invalid sample: {source_key}")
            seen.add(source_key)
            ref = references[source_key]
            prediction = predictions[key,]
            source_hash = sample["input_ids_sha256"]
            require(ref["input_ids_sha256"] == prediction["source_review_ids_sha256"] == source_hash,
                    f"Input snapshot differs: {source_key}")
            require(ref["input_review_count"] == prediction["input_review_count"] == sample["input_review_count"],
                    f"Input review count differs: {source_key}")
            for method, column in METHODS.items():
                case = (*source_key, method)
                row = archived[case]
                summary = prediction[column]
                reference = ref["reference_summary"]
                require(row["model_summary"] == summary and row["reference_summary"] == reference,
                        f"Frozen summary differs: {case}")
                require(row["input_ids_sha256"] == source_hash and
                        row["input_review_count"] == sample["input_review_count"] and
                        row["reference_origin"] == ref["reference_origin"], f"Judgment input differs: {case}")
                require(row["audit_status"] != "대기" and row["audit_note"] and
                        json.loads(row["evidence_review_ids"]) and
                        all(row[flag] in ("0", "1") for flag in FLAGS), f"Invalid fixed judgment: {case}")
                scores = scorer.score(reference, summary)
                recalculated = {metric+"_f1": scores[metric].fmeasure for metric in METRICS}
                empty = int(not summary.strip())
                compare_values(row, {**row, **recalculated, "generation_empty":empty}, case)
                results.append({**row, **recalculated, "generation_empty":empty,
                                **{flag:int(row[flag]) for flag in FLAGS}})

    require(len(seen) == 230 and seen == references.keys() and len(archived) == len(results) == 690,
            "The published evaluation must contain 230 groups and 690 model judgments")
    per_type, overall = evaluation_tables(results, complete_six=True)
    for filename, columns, expected in (
        ("evaluation_by_type.csv", ("family", "model"), per_type),
        ("evaluation_overall.csv", ("model",), overall),
    ):
        rows = unique(read_csv(OUT/filename), columns)
        require(len(rows) == len(expected), f"Published row count differs: {filename}")
        for row in expected:
            key = tuple(row[column] for column in columns)
            compare_values(rows[key], row, (filename, *key))
    print("Verified 230 reference groups, 690 model scores and fixed judgments, 18 type rows, and 3 overall rows.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("families",nargs="*",metavar="FAMILY")
    p.add_argument("--allow-partial",action="store_true")
    p.add_argument("--verify-published", action="store_true",
                   help="Recalculate the published ROUGE scores without private review inputs")
    a=p.parse_args()
    if a.verify_published:
        if a.families or a.allow_partial:
            p.error("--verify-published verifies all six families on its own")
        verify_published()
    else:
        if not a.families or len(a.families) != len(set(a.families)) or set(a.families) - set(FAMILIES):
            p.error("Specify distinct families: "+", ".join(FAMILIES))
        print(score_families(a.families,a.allow_partial))
