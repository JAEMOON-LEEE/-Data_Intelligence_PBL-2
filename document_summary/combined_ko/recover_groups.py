# 생성형 요약을 얻지 못한 그룹을 찾아 원문 근거로 다시 생성한다.
"""Retry abstained KoBART summaries using short, observed source prefixes.

Each retry conditions the same review-tuned model on a source sentence or a
contiguous clause from that sentence. At most four initial source tokens (and
at most one third of the input) are supplied as a decoder prefix. The rest is
genuine beam decoding. A failed grounding check stays visible as an abstention.
"""

import argparse
import csv
import json
import re
from dataclasses import replace
from pathlib import Path

import group_models as gm
from shared_group_inputs import align


RECOVERY = "anchored-source-prefix-beam6-v1"
CLAUSES = re.compile(r"(?:[,;；]|\s+(?:하지만|그런데|반면에)\s+|(?<=되서)\s+|(?<=돼서)\s+|(?<=해서)\s+|(?<=라서)\s+)")
ENDING = re.compile(r"(?:요|다|음|임|함|듯|죠|용|네|어요|예요|니다|드림|없음|있음)[.。!！?？~…ㅋㅎㅠㅜ\s]*$")
INTENT = re.compile(r"(?:원했|원하(?:는|고)|바랬|바라는|기대[하했]|아직.{0,8}(?:상담|고민)|알아보는\s*중)")
RECOMMEND = re.compile(r"추천|권장")
NEG_RECOMMEND = re.compile(r"비추천|추천.{0,4}(?:안|않|못)")


def focus_texts(family, text):
    candidates = [text]
    if family in ("negative", "event"):
        matcher = gm.ISSUE_RX if family == "negative" else gm.EVENT
        parts = [part.strip() for part in CLAUSES.split(text) if part.strip()]
        candidates.extend(part for part in parts if len(part) >= 5 and matcher.search(part))
    return list(dict.fromkeys(candidates))


def decode(decoder, windows):
    token_lists = [decoder.encode(text)[:360] for _, text in windows]
    positions = [i for i,tokens in enumerate(token_lists) if len(tokens) >= 3]
    prefix = [token_lists[i][:min(4,max(1,len(token_lists[i])//3))] for i in positions]
    hyps = [[] for _ in windows]
    if not positions:
        return hyps
    generated = decoder.translator.translate_batch(
        [["<s>", *token_lists[i], "</s>"] for i in positions], target_prefix=prefix,
        beam_size=6, num_hypotheses=6, min_decoding_length=4,
        max_decoding_length=65, max_batch_size=550, batch_type="tokens",
        no_repeat_ngram_size=3, disable_unk=True,
    )
    for i, start, result in zip(positions,prefix,generated,strict=True):
        for tokens in result.hypotheses:
            if len([token for token in tokens[len(start):] if token not in {"</s>", "<s>"}]) < 1:
                continue
            decoded = decoder.tokenizer.decode([decoder.tokenizer.token_to_id(t) for t in tokens],skip_special_tokens=True)
            for s in decoder.sentences(decoded):
                s=gm.normalized(s)
                if ENDING.search(s) and s not in hyps[i]:
                    hyps[i].append(s)
    return hyps


# 선택한 근거 구간에서 생성 가능한 대안을 모은다.
def get_options(decoder,spans,indices,family):
    windows = [(i,part) for i in indices for part in focus_texts(family,spans[i].text)]
    options=[]
    for (i,source),hyps in zip(windows,decode(decoder,windows),strict=True):
        observed=replace(spans[i],text=source)
        for text in hyps:
            if bool(INTENT.search(text)) != bool(INTENT.search(source)):
                continue
            if bool(NEG_RECOMMEND.search(text)) != bool(NEG_RECOMMEND.search(source)):
                continue
            if RECOMMEND.search(text) and not RECOMMEND.search(source):
                continue
            # An aspiration is insufficient evidence of a positive outcome.
            if family in ("hospital_procedure", "regional_procedure") and INTENT.search(source):
                continue
            comparisons=gm.anchored_options(decoder,[observed],("evidence",[],[0]),[text],family)
            if not comparisons and family in ("regional_procedure","hospital_procedure"):
                # The initial regex understands colloquial 추천해요 while the
                # model can inflect the exact same recommendation as 추천한다.
                # Check that inflection on both sides and retain all other guards.
                if RECOMMEND.search(text) and RECOMMEND.search(source) and not gm.NEGATED.search(text):
                    comparisons=gm.anchored_options(decoder,[observed],("evidence",[],[0]),[text],"region")
            for quality,claim,_,words in comparisons:
                if len(words & decoder.words(source))/max(len(words),1) >= .73:
                    options.append((quality,claim,i,words))
    return options


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--families",nargs="+",choices=gm.FAMILIES,default=list(gm.FAMILIES))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--priority-keys", type=Path,
                   help="A key-column CSV to schedule a fixed sample first. Requires one family; only keys are used.")
    args=p.parse_args()
    priority=set()
    if args.priority_keys:
        if len(args.families)!=1:
            p.error("--priority-keys requires exactly one family")
        with args.priority_keys.open(encoding="utf-8-sig",newline="") as stream:
            priority={r["key"] for r in csv.DictReader(stream)}
    version=gm.digest((gm.file_hash(Path(gm.__file__)),gm.file_hash(gm.RELEASE/"extract.py"),gm.file_hash(gm.RELEASE/"generate.py")))
    db=gm.checkpoint_db()
    corpus=gm.open_db(gm.CACHE/"group_sentences.sqlite")
    sha=corpus.execute("SELECT sha FROM stamp").fetchone()[0]
    decoder=None
    for family in args.families:
        path=gm.MANIFESTS / f"{family}.jsonl"
        def read():
            with path.open(encoding="utf-8-sig") as stream:
                for line in stream:
                    if line.strip():
                        yield json.loads(line)
        def scheduled():
            if not priority:
                yield from read()
                return
            for is_priority in (True,False):
                for manifest in read():
                    if (manifest["key"] in priority)==is_priority:
                        yield manifest
        decoder=align(db,corpus,scheduled,family,sha,version,decoder,args.threads)
        repaired=0
        tried=0
        for m in read():
            stamp=gm.group_stamp(m,sha,version)
            match=db.execute("SELECT row FROM results WHERE family=? AND key=? AND stamp=?",(family,m['key'],stamp)).fetchone()
            if not match:
                raise ValueError(f"Run primary model to completion first: {family}/{m['key']}")
            row=json.loads(match[0])
            if row["summary_status"] != "generation_failure" or row.get("generation_recovery")==RECOVERY:
                continue
            tried+=1
            if decoder is None:
                decoder=gm.Decoder(args.threads,db)
            spans,_=gm.collect(corpus,m)
            tr,mmr,_=gm.extract_group(spans,2 if family=="hospital_procedure" else 3)
            ids=list(dict.fromkeys(tr+mmr+list(range(min(6,len(spans))))))[:8]
            limit=1 if len(m['review_ids'])<=1 else (2 if family=="hospital_procedure" else 3)
            best=gm.rank_hypotheses(get_options(decoder,spans,ids,family),spans,limit)
            row['generation_recovery']=RECOVERY
            if best:
                row.update(review_kobart_summary="\n".join(text for _,text,_,_ in best),
                           kobart_evidence=gm.compact([spans[i].ref for _,_,i,_ in best]),
                           summary_status="ok",generation_failure_reason="")
                repaired+=1
            else:
                row['generation_failure_reason']="원문 문장과 짧은 근거 접두어로 재생성한 후보도 사실·범위 대조 기준을 충족하지 못함"
            db.execute("UPDATE results SET row=? WHERE family=? AND key=? AND stamp=?",(gm.compact(row),family,m['key'],stamp))
            db.commit()
        counts=gm.export(db,read(),sha,version,family)
        print(f"{family} checked={tried}, recovered={repaired}, final={counts}",flush=True)


if __name__=="__main__":
    main()
