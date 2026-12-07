# 비교 대상 모델의 그룹별 입력 근거를 맞추고 공통 입력 정보를 기록한다.
"""Make every Korean group model consume the same retained source sentences."""

import json
from collections import defaultdict

import group_models as gm


PROTOCOL = "identical-candidate-sentences-aspect-windows-v2"
MODEL_HASH_FIELDS = ("textrank_input_sha256", "textrank_mmr_input_sha256", "kobart_input_sha256")


def common_metadata(row, spans, actual_positions):
    if sorted(actual_positions) != list(range(len(spans))):
        raise ValueError(f"Encoder lost candidate sentences in {row['key']}")
    signature = gm.digest(gm.compact([s.rid,s.idx,s.text]) for s in spans)
    gm.require(signature == row['candidate_source_sha256'], "Model candidate sentence ordering mismatch")
    review_ids = sorted({s.rid for s in spans})
    row.update(group_model_input_protocol=PROTOCOL, encoder_candidate_sentences=len(spans),
               encoder_review_count=len(review_ids), encoder_review_ids_sha256=gm.digest(review_ids))
    for field in MODEL_HASH_FIELDS:
        row[field] = signature


# 그룹의 공통 근거를 구성하고 결과와 입력 출처를 연결한다.
def align(db,corpus,read,family,sha,version,decoder,threads):
    queued=[]
    changed=0
    reused=0
    checked=0
    for m in read():
        stamp=gm.group_stamp(m,sha,version)
        saved=db.execute("SELECT row FROM results WHERE family=? AND key=? AND stamp=?",(family,m['key'],stamp)).fetchone()
        if not saved:
            raise ValueError(f"Run primary summaries first: {family}/{m['key']}")
        row=json.loads(saved[0])
        if row.get('group_model_input_protocol')==PROTOCOL:
            continue
        checked+=1
        # The source stamp already ties the candidate set, sentence text and
        # original model routines to this exact corpus and manifest.
        if row['candidate_sentences']:
            if decoder is None:
                decoder=gm.Decoder(threads,db)
            job=gm.prepare_job(corpus,m,stamp)
            spans=job['spans']
            windows=decoder.prompts_for(spans,job['groups'],family=='event')
            original={i for _,_,positions in windows for i in positions}
        else:
            spans=[]
            windows=[]
            original=set()
        missing=[i for i in range(len(spans)) if i not in original]
        if not missing:
            common_metadata(row,spans,original)
            db.execute("UPDATE results SET row=? WHERE family=? AND key=? AND stamp=?",(gm.compact(row),family,m['key'],stamp))
            reused+=1
        else:
            # Preserve original focused windows and their model hypotheses.
            # Distribute the rest by topic. Each remaining original sentence
            # enters the encoder once (or more segments if longer than its cap).
            groups=defaultdict(list)
            for i in missing:
                s=spans[i]
                tag='specific_issue' if s.issue else s.topics[0]
                groups[tag].append(i)
            windows+=decoder.prompts_for(spans,list(groups.items()),False)
            actual={i for _,_,positions in windows for i in positions}
            common_metadata(job['row'],spans,actual)
            job['windows']=windows
            queued.append(job)
            changed+=1
        if len(queued)>=6:
            gm.run_batch(decoder,queued)
            queued=[]
        if checked%40==0:
            db.commit()
            print(f"{family} common candidates: {checked} checked; {changed} redecoded",flush=True)
    if queued:
        gm.run_batch(decoder,queued)
    db.commit()
    print(f"{family} common candidates complete: checked={checked}, expanded={changed}, unchanged={reused}",flush=True)
    return decoder
