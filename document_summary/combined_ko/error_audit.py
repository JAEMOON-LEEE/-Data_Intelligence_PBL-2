# 모델 요약과 원문 근거를 비교해 평가 표본의 오류를 검토하고 기록한다.
"""Blind each model's name and grade its summary against processed source reviews.

The hospital results are handled in score_combined.py; this job audits the five
additional tasks. Only finished family CSVs are eligible. Journals bind each
judgment to the exact source population, inspected dossier and prediction text.
"""
import argparse
import concurrent.futures
import json
import re
import sqlite3
import time

from evaluation_sources import (AI_EFFORT, AI_MODEL, FILE_NAMES, HERE, WORK,
                                choose_evidence, digest, read_csv, source_excerpts, write_json)
from reference_review import invoke

MODELS = {"TextRank": ("textrank_summary", "textrank_evidence"),
          "TextRank+MMR": ("textrank_mmr_summary", "textrank_mmr_evidence"),
          "KoBART (수정)": ("review_kobart_summary", "kobart_evidence")}
FAMILIES = [f for f in FILE_NAMES if f != "hospital"]
FLAGS = ("unsupported", "reversal", "omission", "repetition")
VERSION = "2026-12-03-error-source-audit-v1"


def obj(fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def arr(item):
    return {"type": "array", "items": item}


STRING = {"type": "string"}
JUDGMENT = obj({"slot": STRING, **{f: {"type": "boolean"} for f in FLAGS},
                "cited": arr(STRING), "note": STRING, "uncertain": {"type": "boolean"}})
SCHEMA = obj({"groups": arr(obj({"tag": STRING, "judgments": arr(JUDGMENT)}))})
RULE = """서로 독립인 각 리뷰 묶음 안에서 익명의 후보 문장들을 실제 원문과 대조하여 오류를 검증하라.
참조요약, 별점, 모델 이름은 제공되지 않는다. 다른 묶음의 리뷰나 외부 지식은 사용하지 말 것.
같은 문구에는 같은 판정을 한다. 사실 오류와 주제 적합성을 구분한다.
unsupported: 원문에 없는 사실·빈도·결합·발언 주체·시술을 주장했거나, 희망/계획을 실제 경험으로 단정한 경우.
reversal: 같은 주장에 대해 긍부정·발언 주체·의미·조건을 반대로 전한 경우.
omission: 제시된 목적과 분량에서 반드시 필요한 공통 경험, 사건 핵심 또는 중요한 반례를 누락한 경우.
병원 답변·광고·단순 희망·포부를 직접 시술 호평으로 제시하거나, 다른 시술 효과만 있는 문장으로 대상 시술을 설명할 경우,
직접 근거가 있는 핵심의 누락 또는 목적 불충족으로 판정하고 그 이유를 명시한다. 단지 효과를 원한다고 쓴 그대로 인용한 문장은
그 자체로 희망을 효과로 바꾼 것은 아니므로, 의미반전과 목적 불충족을 구별하라.
repetition: 같은 핵심을 새 정보 없이 재진술. 여러 출처에서 같은 일이 있었다는 것만으로 반복 오류가 아니다.
이벤트 요약은 감성을 한정하지 않는다. 할인 조건·가격·시술효과를 별개 리뷰로 연결하지 않는다.
출력이 비었고 과제에 맞는 근거가 있으면 omission=true로 판정한다. 원문 표본만 본 대형 묶음은
표본에 없다는 이유만으로 unsupported를 참으로 단정하지 말 것. 확인 불충분은 uncertain=true와 이유를 기록한다.
모든 판단에 대해 실제로 확인한 근거 id를 1~5개만 인용하고 한국어로 구체적인 판단 근거를 한두 문장 쓴다.
주제 비율 통계는 어휘 언급 건수로만 해석한다. 요약 분량상 중요하지 않은 세부사항 생략은 오류가 아니다.
익명 후보 슬롯은 묶음마다 다르다. 모든 입력 태그와 각 묶음의 모든 고유 슬롯을 정확히 한 번씩 반환한다."""


def directory():
    return WORK / "error_audits"


def packed(o):
    return json.dumps(o, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def terms(s):
    return set(re.findall(r"[가-힣a-zA-Z0-9]{2,}", s.casefold()))


# 검토할 모델 출력과 해당 출력의 원문 근거를 묶는다.
def select_dossier(sample, group, pred, corpus, packet):
    ids = group["review_ids"]
    targets = group["eligible_spans"] if group["family"] in ("regional_procedure", "hospital_procedure") else {}
    domain = list(targets) if targets else ids
    domain_set = set(domain)
    assert packet["reference_input_sha256"] == sample["input_ids_sha256"] == pred["source_review_ids_sha256"]
    source = {r: corpus[r] for r in domain}
    rows = source_excerpts(group, corpus)
    if digest(json.dumps(rows, ensure_ascii=False)) != packet["source_text_sha256"]:
        raise ValueError(f"Frozen source packet and current eligible source sentences differ: {sample['tag']}")
    anchors = set()
    for _, field in MODELS.values():
        anchors.update(r for r, _ in json.loads(pred[field]))
    if not anchors <= domain_set:
        raise ValueError(f"Prediction evidence outside eligible reviews: {sample['tag']}")
    explicit = sorted(anchors)
    full = sum(len(body) for _, body in source.values()) <= 15000
    if full:
        chosen = sorted(domain)
    else:
        # These independent sources were frozen without reference to predictions.
        frozen = list(packet["id_map"].values())
        if len(frozen) > 42:
            rows = [(r, *source[r]) for r in frozen]
            frozen = [r for r, _, _ in choose_evidence("region", rows)[0]]
        chosen = list(dict.fromkeys(explicit + frozen))
        unique_text = sorted({pred[f] for f, _ in MODELS.values() if pred[f]})
        claims = [terms(s) for t in unique_text for s in t.splitlines() if terms(s)]
        bags = {r: terms(t) for r, (_, t) in source.items()}
        for claim in claims:
            nearest = sorted((r for r in bags if bags[r] & claim), key=lambda r: (
                -len(bags[r] & claim)/len(claim | bags[r]), r))[:2]
            chosen.extend(r for r in nearest if r not in chosen)
    idmap = {str(i): r for i, r in enumerate(chosen, 1)}
    dossier = [{"id": a, "hospital": source[r][0], "text": source[r][1],
                **({"검출된후보문장": targets[r]} if targets else {})} for a,r in idmap.items()]
    # Identical outputs are assessed just once; no model identity or ROUGE leaks.
    texts = sorted({pred[field] for field, _ in MODELS.values()},
                   key=lambda t: digest(sample["tag"] + t))
    slots = {f"S{i}": t for i,t in enumerate(texts, 1)}
    item = {"tag": sample["tag"], "목적": packet["목적"], "시술": packet["시술"],
            "대상_전체리뷰": len(ids), "목적에맞는_후보리뷰": len(domain),
            "검토한리뷰": len(idmap), "범위": "근거후보 전수" if len(domain)==len(chosen) else "근거후보 표본",
            "원문": dossier, "익명요약": slots}
    sig = digest(packed(item) + VERSION + AI_MODEL + AI_EFFORT)
    return {"sample": sample, "pred": pred, "item": item, "sig": sig, "slots": slots,
            "idmap": idmap}


def save(job, results):
    item, slots, sample = job["item"], job["slots"], job["sample"]
    verdict = {r["slot"]:r for r in results}
    if len(verdict) != len(results) or verdict.keys()!=slots.keys():
        raise ValueError("Missing or duplicate candidate slot")
    for r in verdict.values():
        if not r["note"].strip() or not r["cited"] or not set(r["cited"]) <= job["idmap"].keys():
            raise ValueError("Invalid source note or evidence ID")
    by_summary = {text: verdict[k] for k,text in slots.items()}
    judgments = []
    for model,(field,_) in MODELS.items():
        text=job["pred"][field]
        r=by_summary[text]
        judgments.append({"model":model, "summary_sha256":digest(text),
                          **{flag:int(r[flag]) for flag in FLAGS}, "uncertain":int(r["uncertain"]),
                          "evidence_review_ids":[job["idmap"][i] for i in dict.fromkeys(r["cited"])],
                          "audit_note":r["note"]})
    write_json(directory()/(sample["tag"]+".json"),
               {"family":sample["family"],"key":sample["key"],"input_ids_sha256":sample["input_ids_sha256"],
                "audit_hash":job["sig"],"reviewer":AI_MODEL,"reasoning":AI_EFFORT,
                "status":"AI 원문 대조·사람 미검수","scope":item["범위"],
                "eligible_reviews":item["목적에맞는_후보리뷰"],"inspected_reviews":len(job["idmap"]),
                "inspected_review_ids":list(job["idmap"].values()),"judgments":judgments})


def audit_batch(batch):
    try:
        output = invoke(RULE,{"묶음":[job["item"] for job in batch]},SCHEMA)
        bytag={g["tag"]:g["judgments"] for g in output["groups"]}
        if set(bytag)!={job["sample"]["tag"] for job in batch} or len(bytag)!=len(output["groups"]):
            raise ValueError("Missing or duplicate group tag")
        for job in batch:
            save(job,bytag[job["sample"]["tag"]])
        print("audited",len(batch),[job["sample"]["key"] for job in batch],flush=True)
    except Exception as exc:
        if any(s in str(exc) for s in ("usage_limit_reached","insufficient_quota","model_not_found")):
            raise
        if len(batch)==1: raise
        for job in batch: audit_batch([job])


def collect(families, selected_keys=(), checkpoint=False):
    case_rows=[]
    for family in families:
        preds=HERE/"results"/("summary_"+FILE_NAMES[family]+".csv")
        if not checkpoint and not preds.exists():
            print("awaiting exported predictions",family,flush=True)
            continue
        chosen={s["key"]:s for s in read_csv(WORK/"samples"/(family+".csv"))
                if not selected_keys or s["key"] in selected_keys}
        if checkpoint:
            db_path=HERE/"checkpoints"/"group_models.sqlite"
            with sqlite3.connect(db_path.as_uri()+"?mode=ro",uri=True) as db:
                preds_ready=(json.loads(v) for k,v in db.execute(
                    "SELECT key,row FROM results WHERE family=?",(family,)) if k in chosen)
                predictions={r["key"]:r for r in preds_ready if r["summary_status"]=="ok"
                             and r.get("group_model_input_protocol")=="identical-candidate-sentences-aspect-windows-v2"}
        else:
            predictions={r["key"]:r for r in read_csv(preds) if r["key"] in chosen}
        with (HERE/"manifests"/(family+".jsonl")).open(encoding="utf-8") as f:
            for line in f:
                m=json.loads(line)
                if m["key"] in chosen and m["key"] in predictions:
                    s=chosen[m["key"]]
                    assert predictions[m["key"]]["source_review_ids_sha256"]==m["source_review_ids_sha256"]==s["input_ids_sha256"]
                    case_rows.append((s,m,predictions[m["key"]]))
    if not case_rows:
        return []
    wanted={rid for _,m,_ in case_rows for rid in m["review_ids"]}
    corpus={r["review_id"]:(r["hospital_id"],r["review_text"]) for r in read_csv(HERE/"combined_reviews.csv") if r["review_id"] in wanted}
    if set(corpus)!=wanted: raise ValueError("Missing originals")
    jobs=[]
    for s,m,pred in case_rows:
        packet=json.loads((WORK/"source_packets"/(s["tag"]+".json")).read_text(encoding="utf-8"))
        job=select_dossier(s,m,pred,corpus,packet)
        dest=directory()/(s["tag"]+".json")
        if dest.exists() and json.loads(dest.read_text(encoding="utf-8")).get("audit_hash")==job["sig"]:
            continue
        jobs.append(job)
    return jobs


def batches(jobs):
    current=[]; size=0
    for job in sorted(jobs, key=lambda j:(j["sample"]["family"],len(packed(j["item"])),j["sample"]["key"])):
        n=len(packed(job["item"]))
        if current and (len(current)>=4 or n+size>12500):
            yield current; current=[]; size=0
        current.append(job); size+=n
    if current: yield current


def follow(family, workers):
    """Start audits as model groups finish; wait for recovery on failed predictions."""
    sampled={s["key"] for s in read_csv(WORK/"samples"/(family+".csv"))}
    handled=set()
    db_path=(HERE/"checkpoints"/"group_models.sqlite").as_uri()+"?mode=ro"
    outfile=HERE/"results"/("summary_"+FILE_NAMES[family]+".csv")
    proto="identical-candidate-sentences-aspect-windows-v2"
    while handled!=sampled:
        pending=sampled-handled
        # Non-OK statuses may still be recovered, so take them from the final export.
        export_ready=set()
        if outfile.exists():
            exported=[r for r in read_csv(outfile) if r["key"] in sampled]
            if len(exported)==len(sampled) and all(r.get("group_model_input_protocol")==proto for r in exported):
                export_ready=pending
        if export_ready:
            ready=export_ready
        else:
            with sqlite3.connect(db_path,uri=True) as db:
                ready={key for key,raw in db.execute("SELECT key,row FROM results WHERE family=?",(family,))
                       if key in pending and (r:=json.loads(raw)).get("group_model_input_protocol")==proto
                       and r["summary_status"]=="ok"}
        if not ready:
            time.sleep(45)
            continue
        work=collect([family],ready,not bool(export_ready))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(audit_batch,batches(work)))
        handled.update(ready)
        print("audited or reused",family,len(handled),"/",len(sampled),flush=True)


# 검토 결과의 누락과 원본 연결 상태를 확인한다.
def verify(families, checkpoint=False):
    """Validate output text, inspected IDs and cited IDs against immutable source memberships."""
    stats={}
    for family in families:
        samples={r["key"]:r for r in read_csv(WORK/"samples"/(family+".csv"))}
        if checkpoint:
            with sqlite3.connect((HERE/"checkpoints/group_models.sqlite").as_uri()+"?mode=ro",uri=True) as db:
                preds={k:json.loads(v) for k,v in db.execute("SELECT key,row FROM results WHERE family=?",(family,))
                       if k in samples}
            assert all(r.get("group_model_input_protocol")=="identical-candidate-sentences-aspect-windows-v2"
                       and r["summary_status"]=="ok" for r in preds.values())
        else:
            preds={r["key"]:r for r in read_csv(HERE/"results"/("summary_"+FILE_NAMES[family]+".csv")) if r["key"] in samples}
        assert preds.keys()==samples.keys()
        totals={"groups":0,"judgments":0,"full_eligible_source_groups":0,"sampled_eligible_source_groups":0,
                "uncertain_judgments":0,"empty_predictions":0}
        with (HERE/"manifests"/(family+".jsonl")).open(encoding="utf-8") as f:
            for line in f:
                group=json.loads(line)
                if group["key"] not in samples: continue
                key=group["key"]; sample=samples[key]; pred=preds[key]
                row=json.loads((directory()/(sample["tag"]+".json")).read_text(encoding="utf-8"))
                assert (row["family"],row["key"])==(family,key)
                assert row["input_ids_sha256"]==sample["input_ids_sha256"]==pred["source_review_ids_sha256"]==group["source_review_ids_sha256"]
                domain=set(group["eligible_spans"] if family in ("regional_procedure","hospital_procedure") else group["review_ids"])
                inspected=set(row["inspected_review_ids"])
                assert row["eligible_reviews"]==len(domain) and row["inspected_reviews"]==len(inspected)
                assert inspected and inspected<=domain and row["reviewer"]==AI_MODEL and row["reasoning"]==AI_EFFORT
                assert {r["model"] for r in row["judgments"]}==MODELS.keys() and len(row["judgments"])==len(MODELS)
                totals["groups"]+=1
                totals["full_eligible_source_groups" if inspected==domain else "sampled_eligible_source_groups"]+=1
                for verdict in row["judgments"]:
                    text_field,source_field=MODELS[verdict["model"]]
                    assert verdict["summary_sha256"]==digest(pred[text_field])
                    assert {r for r,_ in json.loads(pred[source_field])}<=inspected
                    assert verdict["evidence_review_ids"] and set(verdict["evidence_review_ids"])<=inspected
                    assert verdict["audit_note"] and all(verdict[f] in (0,1) for f in (*FLAGS,"uncertain"))
                    totals["judgments"]+=1
                    totals["uncertain_judgments"]+=verdict["uncertain"]
                    totals["empty_predictions"]+=int(not pred[text_field].strip())
        assert totals["groups"]==len(samples)
        print(family,totals,flush=True)
        stats[family]=totals
    if checkpoint:
        dest=WORK/"progress"/("checkpoint_audit_verification_"+"-".join(families)+".json")
    else:
        dest=WORK/("error_audit_verification.json" if set(families)==set(FAMILIES)
                   else "progress/error_audit_verification_"+"-".join(families)+".json")
    write_json(dest,stats)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("families",choices=FAMILIES,nargs="+")
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--keys",nargs="+",help="Audit only these frozen group keys")
    p.add_argument("--checkpoint",action="store_true",
                   help="Before export, allow completed common-input predictions with no recovery pending")
    p.add_argument("--follow",action="store_true",help="Continue until a whole sampled family is audited")
    p.add_argument("--verify",action="store_true",help="Check all judgments against final exported predictions and memberships")
    args=p.parse_args()
    if args.verify:
        verify(args.families,args.checkpoint)
        raise SystemExit(0)
    if args.follow:
        if len(args.families)!=1 or args.keys or args.checkpoint:
            p.error("--follow handles one entire family")
        follow(args.families[0],args.workers)
        raise SystemExit(0)
    jobs=collect(args.families,args.keys,args.checkpoint); units=list(batches(jobs))
    print("pending error audits",len(jobs),"in",len(units),"calls",flush=True)
    failures=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        fs={pool.submit(audit_batch,b):[j["sample"]["tag"] for j in b] for b in units}
        for f in concurrent.futures.as_completed(fs):
            try: f.result()
            except Exception as exc:
                reason=str(exc)[:400]
                if any(s in reason for s in ("usage_limit_reached","insufficient_quota","model_not_found")):
                    for wait in fs: wait.cancel()
                failures.append((fs[f],reason)); print("ERROR",fs[f],reason,flush=True)
    if failures: raise SystemExit(1)
