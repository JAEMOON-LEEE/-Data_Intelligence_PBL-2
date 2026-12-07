# 그룹 요약의 모델 입력, 근거 문장과 결과 파일이 일치하는지 검사한다.
"""Verify dashboard summary joins, source evidence, event coverage and output counts."""

import csv
import json
from collections import Counter
from pathlib import Path

from group_models import CACHE, FAMILIES, HERE, MANIFESTS, RESULTS, digest, normalized, open_db, require
from finalize import file_hash
from shared_group_inputs import MODEL_HASH_FIELDS, PROTOCOL


# 그룹 유형별로 공개 요약을 말뭉치 및 입력 기록과 대조한다.
def verify_family(family, corpus):
    manifest_path=MANIFESTS/f"{family}.jsonl"
    summary_path=RESULTS/f"summary_{FAMILIES[family]}.csv"
    counts=Counter()
    hospital_counts=Counter()
    with manifest_path.open(encoding="utf-8") as manifests, summary_path.open(encoding="utf-8-sig",newline="") as stream:
        rows=csv.DictReader(stream,strict=True)
        keys=set()
        for line,r in zip(manifests,rows,strict=True):
            m=json.loads(line)
            key=m["key"]
            require(r["family"]==m["family"]==family and r["key"]==key and key not in keys,f"Output key mismatch {family}/{key}")
            keys.add(key)
            population=set(m["review_ids"])
            population_sha=digest(sorted(population))
            require(len(population)==int(r["input_review_count"]) and
                    population_sha==r["source_review_ids_sha256"]==m["source_review_ids_sha256"],
                    f"Group population mismatch: {family}/{key}")
            require(r["coverage_complete"]==str(m["coverage_complete"]) and r["status"]==m["status"],
                    f"Group scope/status mismatch: {family}/{key}")
            require(r['group_model_input_protocol']==PROTOCOL and
                    int(r['encoder_candidate_sentences'])==int(r['candidate_sentences']) and
                    int(r['encoder_review_count'])==int(r['candidate_review_count']) and
                    all(r[field]==r['candidate_source_sha256'] for field in MODEL_HASH_FIELDS),
                    f"Models did not receive identical candidate sentences: {family}/{key}")
            if family in ("negative", "regional_procedure", "hospital_procedure"):
                require(m["analysis_population"] == r["analysis_population"] == "ko_original"
                        and m["translated_reviews"] == int(r["translated_reviews"]) == 0
                        and m["coverage_complete"] == 1,
                        f"Sentiment group includes an out-of-scope population: {family}/{key}")
            if family=="event":
                require(len(population)==int(m["event_reviews"]),f"Event count mismatch: {key}")
                if population:
                    require(int(r["encoder_review_count"])==len(population) and r["encoder_review_ids_sha256"]==population_sha,
                            f"Event model/graph ID mismatch: {key}")
                if m["period_kind"]=="month":
                    counts["monthly_event_reviews"]+=len(population)
            all_refs={}
            for model,textfield in (("textrank","textrank_summary"),("textrank_mmr","textrank_mmr_summary"),
                                    ("kobart","review_kobart_summary")):
                pred=r[textfield].splitlines()
                evidence=json.loads(r[f"{model}_evidence"])
                require(len(pred)==len(evidence)<= (2 if family=="hospital_procedure" else 3),
                        f"Sentence/evidence length mismatch: {family}/{key}/{model}")
                if len(population)==1:
                    require(len(pred)<=1,f"Single review represented as multiple summaries: {family}/{key}")
                for text,(rid,index) in zip(pred,evidence,strict=True):
                    require(rid in population,f"Foreign evidence: {family}/{key}")
                    if rid not in all_refs:
                        hid,raw=corpus.execute("SELECT hid,spans FROM sources WHERE rid=?",(rid,)).fetchone()
                        all_refs[rid]=(hid,{i:(s,alias) for i,s,alias,_ in json.loads(raw)})
                    hid,sentences=all_refs[rid]
                    require(index in sentences,f"Unknown source sentence: {family}/{key}/{rid}/{index}")
                    src,alias=sentences[index]
                    if model!="kobart":
                        require(src==text,f"Extracted sentence altered: {family}/{key}/{model}")
                    if family in ("hospital_procedure","regional_procedure"):
                        allowed={normalized(s) for s in m["eligible_spans"].get(rid,[])}
                        require(src in allowed or alias in allowed,f"Off-topic procedure evidence: {key}/{rid}")
                    if family=="hospital_procedure":
                        require(hid==m["hospital_id"],f"Wrong hospital for {key}/{rid}")
                    hospital_counts[model]+=1
                if r["summary_status"]=="ok":
                    require(pred,f"No prediction for {family}/{key}/{model}")
                if r["summary_status"] in ("no_reviews", "no_eligible_evidence"):
                    require(not pred, f"Output without eligible evidence: {family}/{key}/{model}")
                if r["summary_status"] == "generation_failure":
                    require(bool(pred) == (model != "kobart") and r["generation_failure_reason"],
                            f"Missing failure metadata or extracted result: {family}/{key}/{model}")
            counts[r["summary_status"]]+=1
            counts["rows"]+=1
            counts["inputs_without_complete_sentiment"]+=not bool(m["coverage_complete"])
    if family=="event":
        require(counts["monthly_event_reviews"]==2225,"Monthly graph event counts do not reproduce")
    return {**dict(counts), "verified_model_sentence_refs":dict(hospital_counts),
            "summary_csv_sha256":file_hash(summary_path), "group_manifest_sha256":file_hash(manifest_path),
            "group_model_input_protocol":PROTOCOL}


def main():
    corpus=open_db(CACHE/"group_sentences.sqlite")
    report={family:verify_family(family,corpus) for family in FAMILIES}
    path=RESULTS/"group_summary_validation.json"
    tmp=path.with_suffix(".pending")
    tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    tmp.replace(path)
    for family,result in report.items():
        print(family,result,flush=True)


if __name__=="__main__":
    main()
