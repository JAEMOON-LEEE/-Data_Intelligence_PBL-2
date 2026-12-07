# 평가 그룹의 참조 요약을 묶음 단위로 작성하고 이미 검증된 결과를 재사용한다.
"""Review small independent dossiers together, with group-specific source IDs."""
import argparse
import concurrent.futures
import json

from evaluation_sources import AI_EFFORT, AI_MODEL, FAMILIES, WORK, read_csv, write_json
from reference_review import ANSWER_SCHEMA, REFERENCE_STATUS, invoke, public_review_note, reference, reference_signature, validate


def load_group(tag):
    packet = json.loads((WORK/"source_packets"/(tag+".json")).read_text(encoding="utf-8"))
    source, idmap = packet.pop("리뷰"), packet.pop("id_map")
    signature = reference_signature(packet,source)
    return {"tag":tag, "info":packet, "source":source, "idmap":idmap, "sig":signature,
            "limit":2 if packet["family"] in ("hospital", "hospital_procedure") else 3}


def valid_cache(folder, group):
    path = WORK/folder/(group["tag"]+".json")
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("packet_hash") == group["sig"]:
            return data


def ai_batch(groups, drafts=None):
    packed = []
    for group in groups:
        tag = group["tag"]
        rows = [{**row, "id":tag+"/"+row["id"]} for row in group["source"]]
        item = {**group["info"], "묶음":tag,"최대문장수":group["limit"], "근거":rows}
        if drafts is not None:
            draft = drafts[tag]
            item["초안"] = {"review_note":draft["review_note"],"sentences":[
                {**s,"ids":[tag+"/"+i for i in s["ids"]]} for s in draft["sentences"]]}
        packed.append(item)
    entry = {"type":"object", "properties":{"tag":{"type":"string"}, **ANSWER_SCHEMA["properties"]},
             "required":["tag", *ANSWER_SCHEMA["required"]], "additionalProperties":False}
    schema = {"type":"object","properties":{"answers":{"type":"array","items":entry}},
              "required":["answers"],"additionalProperties":False}
    task = ("각 묶음의 원문만 읽고 독립적인 참조 요약을 작성한다." if drafts is None else
            "각 초안을 독립적으로 검증한다. 모든 주장과 빈도·주체·누락을 해당 묶음 원문과 대조하고 필요한 점을 수정해 확정한다.")
    prompt = (task+" 모든 묶음에 한 항목씩 답하라. 묶음 간 근거를 섞지 않는다. 각 문장에 같은 묶음의 정확한 id들을 붙인다. "
              "review_note에는 각 묶음별 판단 근거 또는 수정 이유를 구체적으로 쓰고 비워두지 않는다. "
              "자료가 한 건이면 한 사례로 쓰고, 짧고 같은 내용은 한 문장이면 충분하다.")
    result = invoke(prompt, packed, schema)["answers"]
    answers = {r["tag"]:r for r in result}
    if len(result)!=len(groups) or {g["tag"] for g in groups}!=set(answers):
        raise ValueError("Incomplete batch keys")
    for g in groups:
        tag = g["tag"]
        row = answers[tag]
        local = {"review_note":row["review_note"],"sentences":[]}
        for s in row["sentences"]:
            if any(not i.startswith(tag+"/") for i in s["ids"]):
                raise ValueError("Cross-group citation in "+tag)
            local["sentences"].append({**s,"ids":[i.split("/",1)[1] for i in s["ids"]]})
        validate(local,set(g["idmap"]),g["limit"])
        answers[tag] = local
    return answers


# 그룹별 캐시를 확인하고 필요한 참조 요약을 생성·검증한다.
def run_batch(groups):
    groups = [g for g in groups if not valid_cache("validated", g)]
    if not groups:
        return
    drafts = {}; needed = []
    for group in groups:
        cached = valid_cache("drafts", group)
        if cached: drafts[group["tag"]] = cached["draft"]
        else: needed.append(group)
    if needed:
        drafts.update(ai_batch(needed))
        for g in needed:
            write_json(WORK/"drafts"/(g["tag"]+".json"), {"packet_hash":g["sig"],
                       "model":AI_MODEL,"effort":AI_EFFORT,"draft":drafts[g["tag"]]})
    checks = ai_batch(groups, drafts)
    for g in groups:
        tag = g["tag"]; info = g["info"]; answer = checks[tag]
        if load_group(tag)["sig"]!=g["sig"]:
            raise ValueError("Source changed during batch: "+tag)
        if valid_cache("validated",g):
            continue
        write_json(WORK/"validated"/(tag+".json"), {
            "family":info["family"],"key":info["key"],"packet_hash":g["sig"],
            "input_ids_sha256":info["reference_input_sha256"],"source_count":info["입력리뷰수"],
            "inspected_reviews":len(g["source"]),"map_blocks":1,"model":AI_MODEL,"effort":AI_EFFORT,
            "draft":drafts[tag],"reference_summary":"\n".join(s["text"] for s in answer["sentences"]),
            "claims":[{"text":s["text"],"review_ids":[g["idmap"][i] for i in s["ids"]]}
                      for s in answer["sentences"]],"review_note":public_review_note(answer["review_note"]),
            "status":REFERENCE_STATUS})
    print("verified batch",groups[0]["info"]["family"],len(groups),flush=True)


def run_job(groups):
    if len(groups)==1 and sum(len(r["text"]) for r in groups[0]["source"])>12500:
        reference(groups[0]["tag"])
        return
    try:
        run_batch(groups)
    except ValueError:
        if len(groups)==1:
            reference(groups[0]["tag"])
        else:
            half=len(groups)//2
            run_job(groups[:half])
            run_job(groups[half:])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("families",nargs="+",choices=FAMILIES)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--mode",choices=("all","large","small"),default="all")
    a=p.parse_args(); jobs=[]
    for fam in a.families:
        batch=[]; chars=0
        for r in read_csv(WORK/"samples"/(fam+".csv")):
            if r["reused_v2"]=="1": continue
            g=load_group(r["tag"])
            if valid_cache("validated",g): continue
            size=sum(len(row["text"])+24 for row in g["source"])
            large=size>12500
            if (a.mode=="large" and not large) or (a.mode=="small" and large): continue
            if batch and (size+chars>12500 or len(batch)>=6):
                jobs.append(batch); batch=[]; chars=0
            if large: jobs.append([g])
            else: batch.append(g); chars+=size
        if batch: jobs.append(batch)
    print("pending batches",len(jobs),"groups",sum(map(len,jobs)),flush=True)
    if jobs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            fs={pool.submit(run_job,job):job for job in jobs}
            failed=0
            for fut in concurrent.futures.as_completed(fs):
                try: fut.result()
                except Exception as exc:
                    print("FAILED",[g["tag"] for g in fs[fut]],str(exc)[:400],flush=True); failed+=1
        if failed: raise SystemExit(1)
