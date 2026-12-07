# 검토를 거친 참조 요약과 판정 기록을 평가용 파일로 반영한다.
"""Publish a separately authored and source-checked AI reference checkpoint."""
import argparse
import concurrent.futures
import json
import sys

from batch_references import load_group
from evaluation_sources import AI_MODEL, WORK, write_json
from reference_review import REFERENCE_STATUS, invoke, public_review_note, validate


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def publish(tag):
    group = load_group(tag)
    info = group["info"]
    draft = read(WORK/"source_only_drafts"/(tag+".json"))
    check = read(WORK/"separate_reviews"/(tag+".json"))
    for record in (draft, check):
        assert record["key"] == info["key"] and record["family"] == info["family"]
        assert record["source_text_sha256"] == info["source_text_sha256"]
        assert record["input_ids_sha256"] == info["reference_input_sha256"]
        assert record["model"].strip()
        validate(record,set(group["idmap"]),group["limit"])
    assert check["independent_session"] and check["review_note"].strip()
    # The packet fingerprint is shared with the standalone backend, so that a
    # rerun recognizes the same reviewed content.
    out = {
        "family":info["family"],"key":info["key"],"packet_hash":group["sig"],
        "input_ids_sha256":info["reference_input_sha256"],"source_text_sha256":info["source_text_sha256"],
        "source_count":info["입력리뷰수"],"inspected_reviews":len(group["source"]),
        "map_blocks":draft.get("map_blocks",1),
        "model":draft["model"],"verification_model":check["model"],"protocol":"two_independent_codex_sessions",
        "draft":{"sentences":draft["sentences"],"review_note":draft["review_note"]},
        "reference_summary":"\n".join(s["text"] for s in check["sentences"]),
        "claims":[{"text":s["text"],"review_ids":[group["idmap"][i] for i in s["ids"]]} for s in check["sentences"]],
        "review_note":public_review_note(check["review_note"]),"status":REFERENCE_STATUS
    }
    if draft.get("map_blocks",1)>1:
        out["source_review_method"]=draft.get("source_review_method","원문 구간별 검토 후 인용 원문 재대조")
        out["map_model"]=draft.get("map_model","")
    if "review_method" in draft:
        method=draft["review_method"]
        out.update(map_blocks=len(method["map_files_read"]),map_model=method["map_model"],
                   source_review_method=method["description"],review_method=method)
    write_json(WORK/"validated"/(tag+".json"),out)


def record(decision):
    tag=decision["tag"]
    group=load_group(tag)
    info=group["info"]
    assert decision["key"]==info["key"]
    draftpath=WORK/"source_only_drafts"/(tag+".json")
    if not draftpath.exists():
        prior=read(WORK/"drafts"/(tag+".json"))
        if prior["packet_hash"]!=group["sig"]:
            raise ValueError("Draft was written for different evidence")
        write_json(draftpath,{"family":info["family"],"key":info["key"],
            "source_text_sha256":info["source_text_sha256"],"input_ids_sha256":info["reference_input_sha256"],
            "model":prior["model"],**prior["draft"]})
    draft=read(draftpath)
    out={"family":info["family"],"key":info["key"],"source_text_sha256":info["source_text_sha256"],
         "input_ids_sha256":info["reference_input_sha256"], "model":decision["model"],
         "independent_session":True,"sentences":decision.get("sentences", draft["sentences"]),
         "review_note":decision["review_note"]}
    write_json(WORK/"separate_reviews"/(tag+".json"),out)
    publish(tag)


# 작성한 참조 요약과 검토 기록 사이의 연결을 확인한다.
def verify_authored(tag):
    group=load_group(tag)
    if (WORK/"validated"/(tag+".json")).is_file():
        prior=read(WORK/"validated"/(tag+".json"))
        if prior.get("packet_hash")==group["sig"]:
            return
    draft=read(WORK/"source_only_drafts"/(tag+".json"))
    assert draft["source_text_sha256"]==group["info"]["source_text_sha256"]
    answer=invoke("다른 AI가 작성한 참조 요약을 독립 검증하라. 모든 원문과 근거 ID, 병원별 반복 여부, "
                  "중요한 반대 경험, 주체와 시점, 주제 통계가 전체인지 표본인지 대조한다. "
                  "묶음별 최대 문장 수를 지키고 각 문장의 실제 출처와 review_note에 수정·유지 이유를 명시한다.",
                  {**group["info"],"최대문장수":group["limit"],"근거":group["source"],
                   "초안":draft["sentences"]})
    validate(answer,set(group["idmap"]),group["limit"])
    record({"tag":tag,"key":group["info"]["key"],"model":AI_MODEL,**answer})
    print("verified source-only draft",tag,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="*"); p.add_argument("--record-stdin",action="store_true")
    p.add_argument("--verify-authored",action="store_true"); p.add_argument("--publish-all",action="store_true")
    p.add_argument("--workers",type=int,default=2); a=p.parse_args()
    if a.record_stdin:
        for row in json.load(sys.stdin): record(row)
    elif a.verify_authored:
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            list(pool.map(verify_authored,a.tags))
    elif a.publish_all:
        verified=sorted((WORK/"separate_reviews").glob("*.json"))
        for path in verified: publish(path.stem)
        print("Published independent source judgments",len(verified),flush=True)
    else:
        for tag in a.tags: publish(tag)
