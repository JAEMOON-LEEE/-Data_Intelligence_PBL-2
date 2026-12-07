# 요약 평가 대상 그룹을 표본 추출하고 참조 작성에 사용할 원문 근거를 준비한다.
"""Blind reference creation and independent verification for the combined Korean experiment."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections import Counter, defaultdict, deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE.parent
WORK = HERE / "evaluation"
FAMILIES = ("hospital", "region", "regional_procedure", "negative", "event", "hospital_procedure")
FILE_NAMES = {"hospital":"hospital", "region":"region", "regional_procedure":"region_procedure",
              "negative":"region_negative", "event":"event", "hospital_procedure":"hospital_procedure"}
LABELS = {"hospital":"병원 전체 방문 경험", "region":"지역 여러 병원의 공통 경험",
          "regional_procedure":"이 지역의 해당 시술에 직접 연결되는 호평",
          "negative":"해당 지역·최근 6개월의 실제 불만", "event":"이벤트를 언급한 리뷰들의 내용과 이용 경험",
          "hospital_procedure":"이 병원의 해당 시술에 직접 연결되는 호평"}
SALT = "DATAWAVE-20261203-combined-reference-v1"
AI_MODEL = "gpt-6.1-sol"
AI_EFFORT = "xhigh"
TOPICS = {
    "대기":r"대기|기다[리렸림]|기다려|예약시간",
    "응대":r"친절|불친절|응대|말투|무례|상냥|직원",
    "설명·상담":r"설명|상담|안내|강요|권유|강매",
    "비용":r"가격|비용|추가금|결제|환불|비싸|저렴",
    "시술경험":r"효과|자연스|만족|붓기|통증|흉터|재수술|부작용",
    "관리":r"사후|경과|관리|소독|재방문|재진",
    "시설·접근":r"주차|위치|청결|깔끔|시설",
    "구체적 문제":r"불만|불친절|불쾌|실망|부족|불편|아쉬|화가|강매|환불|불안|누락|후회",
}
TOPICS = {k:re.compile(v) for k,v in TOPICS.items()}
csv.field_size_limit(128*1024*1024)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f, strict=True)


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".new")
    with temp.open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(temp,path)


def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,
                                     prefix=path.name+".",suffix=".new",delete=False) as handle:
        temp=Path(handle.name)
        try:
            json.dump(obj,handle,ensure_ascii=False,indent=2)
        except BaseException:
            handle.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def stable(key):
    return digest(SALT+"|"+key)


def inputs_hash(ids):
    return digest("\n".join(sorted(ids)))


def old_references():
    return {r["hospital_id"]: r for r in read_csv(BASE/"reference_validation_v2"/"reference_summaries_ko.csv")}


def hospital_groups():
    by_hospital = defaultdict(list)
    for r in read_csv(HERE/"combined_reviews.csv"):
        by_hospital[r["hospital_id"]].append(r["review_id"])
    return [{"family":"hospital","key":hid,"review_ids":sorted(by_hospital[hid]),"status":"ready",
             "name":r["hospital_name"], "department":r["department"]}
            for hid,r in old_references().items()]


def read_groups(family):
    if family=="hospital":
        return hospital_groups()
    with (HERE/"manifests"/(family+".jsonl")).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def stratum(row):
    if row["family"]=="event":
        return "period" if row.get("period_kind")=="six_complete_months" else "month"
    if row["family"]=="hospital_procedure":
        return row.get("procedure", "")
    return row.get("admin_level", row.get("region_level",row.get("level","")))


# 그룹 특성별로 표본을 분산해 평가 대상이 한 범주에 편중되는 것을 줄인다.
def balanced(rows, count):
    strata=defaultdict(list)
    for row in rows:
        strata[stratum(row)].append(row)
    pools=[]
    for label,group in sorted(strata.items()):
        ordered=sorted(group,key=lambda r:(len(r["review_ids"]),stable(str(r["key"]))))
        n=len(ordered); buckets=[]
        for i in range(3):
            portion=ordered[i*n//3:(i+1)*n//3]
            buckets.append(deque(sorted(portion,key=lambda r:stable(str(r["key"])))))
        queue=deque()
        while any(buckets):
            for bucket in buckets:
                if bucket: queue.append(bucket.popleft())
        pools.append(queue)
    chosen=[]
    while len(chosen)<count and any(pools):
        for pool in pools:
            if pool and len(chosen)<count:
                chosen.append(pool.popleft())
    return chosen


def sample(family):
    groups=read_groups(family)
    if family=="hospital": return groups
    # Freeze membership before seeing predictions. A group missing sentiment is
    # never silently replaced by a successfully decoded one.
    eligible=[g for g in groups if g["review_ids"] and g.get("status") not in ("no_evidence","no_reviews")]
    if family=="region":
        scopes=defaultdict(list)
        for g in eligible: scopes[g["dept_scope"]].append(g)
        assert len(scopes)==3, scopes.keys()
        return [g for scope,group in sorted(scopes.items()) for g in balanced(group,20)]
    return balanced(eligible,30)


def source_excerpts(group,source):
    ids=sorted(group["review_ids"])
    evidence=group.get("eligible_spans") or {}
    rid_rows=[]
    for rid in ids:
        hid,body=source[rid]
        spans=evidence.get(rid, [])
        if group["family"] in ("regional_procedure","hospital_procedure"):
            if not spans: continue
            snippets=[s if isinstance(s,str) else s.get("text",s.get("sentence","")) for s in spans]
            text=" ".join(s for s in snippets if s)
        else: text=body
        if text.strip():
            rid_rows.append((rid,hid,text))
    return rid_rows


def choose_evidence(family,rows):
    # Events use the full monthly source; large dossiers are summarized chunk by chunk.
    if family=="event" or sum(len(r[2]) for r in rows)<11500:
        return rows,{}
    topic_rows=defaultdict(list); topic_n={}
    for label,pat in TOPICS.items():
        candidates=[r for r in rows if pat.search(r[2])]
        topic_n[label]=(len(candidates),len({r[1] for r in candidates}))
        topic_rows[label]=sorted(candidates,key=lambda r:stable(r[0]))
    selected={}; by_h=Counter()
    distinct_hospitals=len({r[1] for r in rows})
    per_hospital=max(2,(42+distinct_hospitals-1)//max(1,distinct_hospitals))
    for _ in range(4):
        for pool in topic_rows.values():
            for row in pool:
                if row[0] not in selected and by_h[row[1]]<per_hospital:
                    selected[row[0]]=row; by_h[row[1]]+=1; break
    for row in sorted(rows,key=lambda r:stable(r[0])):
        if len(selected)>=42: break
        if row[0] not in selected and by_h[row[1]]<per_hospital:
            selected[row[0]]=row; by_h[row[1]]+=1
    return list(selected.values()), topic_n


def make_packet(group,source):
    rows=source_excerpts(group,source)
    chosen,topics=choose_evidence(group["family"],rows)
    return {"family":group["family"],"key":group["key"],"목적":LABELS[group["family"]],
            "region":group.get("region_path",""),"시술":group.get("procedure",""),
            "입력리뷰수":len(group["review_ids"]),"근거후보수":len(rows),"검토리뷰수":len(chosen),
            "주제언급_리뷰수_병원수":topics,
            "reference_input_sha256":inputs_hash(group["review_ids"]),
            "source_text_sha256":digest(json.dumps(rows,ensure_ascii=False)),
            "리뷰":[{"id":str(i+1),"hospital":h,"text":text} for i,(_,h,text) in enumerate(chosen)],
            "id_map":{str(i+1):rid for i,(rid,_,_) in enumerate(chosen)}}


def prepare(family):
    selected=sample(family)
    needed={rid for g in selected for rid in g["review_ids"]}
    source={r["review_id"]:(r["hospital_id"],r["review_text"]) for r in read_csv(HERE/"combined_reviews.csv")
            if r["review_id"] in needed}
    assert source.keys()==needed
    roster=[]
    old=old_references() if family=="hospital" else {}
    for group in selected:
        key=str(group["key"]); oldrow=old.get(key)
        ids_hash=inputs_hash(group["review_ids"])
        tag=digest(family+"|"+key)[:16]
        reused=bool(oldrow and oldrow["source_review_ids_sha256"]==ids_hash)
        roster.append({"family":family,"key":key,"tag":tag,"status":group.get("status","ready"),
                       "input_review_count":len(group["review_ids"]),"input_ids_sha256":ids_hash,
                       "reused_v2":int(reused)})
        if not reused:
            packet=make_packet(group,source)
            write_json(WORK/"source_packets"/(tag+".json"),packet)
    write_csv(WORK/"samples"/(family+".csv"),roster,tuple(roster[0]))
    print(family, "sampled",len(roster),"new",sum(not r["reused_v2"] for r in roster),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("family",choices=FAMILIES)
    prepare(p.parse_args().family)
