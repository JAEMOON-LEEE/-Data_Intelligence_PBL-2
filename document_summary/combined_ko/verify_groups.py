# 그룹 집계와 그룹에 속한 리뷰가 원본 자료와 일치하는지 검증한다.
"""Independently compare persisted group membership with review rows and sentiment scores."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import duckdb

from groups import END, HERE, ROOT, START, csv_rows, region_paths


# 그룹별 산출물의 구성과 참조하는 리뷰를 대조한다.
def verify(directory, repo):
    original = {
        r["review_id"]: (r["hospital_id"], r["department"], region_paths(r["address"]),
                         r["review_date"], r["event_mentioned"]=="TRUE", r["source_language"],
                         r["review_text"], {s["text"] for s in json.loads(r["morphs_by_sentence"])})
        for r in csv_rows(directory/"combined_reviews.csv")
    }
    assert len(original)==139042
    parquet=repo/"sentiment/out/koelectra_all.parquet"
    probabilities=dict(duckdb.read_parquet(str(parquet)).project("review_id, prob_neg").fetchall())
    regions=defaultdict(set)
    negative=defaultdict(set)
    events=defaultdict(set)
    window=f"{START}..{END}"
    for rid, (_,dept,paths,day,event,lang,_,_) in original.items():
        for path in paths:
            for scope in (dept,"전체"):
                key=" / ".join(path)+"|"+scope
                regions[key].add(rid)
                if lang=="ko" and START<=day<=END and probabilities[rid]>=.5:
                    negative[key+"|"+window].add(rid)
        if event:
            events[day[:7]].add(rid)
            if START<=day<=END:
                events[window].add(rid)
    report={}
    for path in sorted((directory/"manifests").glob("*.jsonl")):
        family=path.stem
        counts=Counter()
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                group=json.loads(line)
                ids=group["review_ids"]
                membership=set(ids)
                assert len(ids)==len(membership)==group["input_review_count"]
                assert group["coverage_complete"]==1
                assert hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()==group["source_review_ids_sha256"]
                assert set(group["eligible_spans"])<=membership
                for rid in membership:
                    hospital,dept,paths,_,_,lang,_,_=original[rid]
                    if family in ("negative","hospital_procedure","regional_procedure"):
                        assert lang=="ko"
                    if family in ("hospital_procedure","regional_procedure"):
                        assert probabilities[rid]<.5
                    if family=="hospital_procedure":
                        assert hospital==group["hospital_id"] and group["review_count"]>=5
                        assert group["unscored_reviews"]==0 and group["ranking_complete"]==1
                    if "region_path" in group and family!="hospital_procedure":
                        assert tuple(group["region_path"].split(" / ")) in paths and group["dept_scope"] in (dept,"전체")
                key=group["key"]
                if family=="event":
                    assert membership==events[key]
                elif family=="region":
                    assert membership==regions[key]
                elif family=="negative":
                    assert membership==negative[key] and group["negative_reviews"]==len(ids)
                for rid,spans in group["eligible_spans"].items():
                    body,original_sentences=original[rid][-2:]
                    assert spans and all(s==body or s in original_sentences for s in spans)
                counts["groups"]+=1
                counts[group["status"]]+=1
        report[family]=dict(counts)
    assert set(report)=={"region","regional_procedure","negative","event","hospital_procedure"}
    report.update(combined_count=len(original),combined_events=sum(x[4] for x in original.values()),
                  sentiment_korean_count=sum(x[5]=="ko" for x in original.values()),
                  negative_source_period=[START,END],event_6m=len(events[window]))
    destination=directory/"aggregates"/"membership_verification.json"
    tmp=destination.with_suffix(".new")
    tmp.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    tmp.replace(destination)
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory",type=Path,default=HERE)
    p.add_argument("--team-repo",type=Path,default=ROOT)
    args=p.parse_args()
    verify(args.directory,args.team_repo)
