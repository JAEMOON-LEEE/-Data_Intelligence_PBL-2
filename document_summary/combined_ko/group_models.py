# 지역·시술·불만·이벤트 그룹에 대해 추출형과 생성형 리뷰 요약을 만든다.
"""Summarize the five dashboard group types from their complete review-ID manifests.

The shared candidate index keeps Korean sentence offsets and content tokens. For
large non-event groups a deterministic hospital-balanced/topic-stratified pool
bounds inference cost. Every event review contributes source text to the real
KoBART encoder; the same complete event-sentence pool is used for extraction.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
RELEASE = HERE.parent
sys.path.insert(0, str(RELEASE))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

from extract import canonical, centrality
from finalize import file_hash, require, save_csv
from generate import ASPECTS, FOCUS_SETTINGS, ISSUE, REPLY, REVIEW_MODELS, FocusDecoder, digest
from groups import EVENT, NEGATED, PRAISE

FAMILIES = {"event": "event", "region": "region", "negative": "region_negative",
            "regional_procedure": "region_procedure", "hospital_procedure": "hospital_procedure"}
MARKERS = {k: re.compile(v[0]) for k, v in ASPECTS.items()}
MARKERS["event"] = re.compile(r"이벤트|프로모션|체험단|쿠폰|할인|혜택|첫방문가|행사가|특가|선착순|패키지|증정|사은품|공짜|무료")
ISSUE_RX = re.compile(ISSUE[0] + r"|별로|최악|불쾌|비추천|불편|늦어|피해|망했|후회|불안|부당|오진|짜증|화가 나|불만족|강매|차별|강요|기분.{0,5}나빴|설명.{0,5}부족|기다.{0,8}(?:분|시간)|대기.{0,5}(?:분|시간)")
REPLY_RX = re.compile(REPLY[0])
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
SPACE = re.compile(r"\s+")
NEGATE = re.compile(r"않|없|못[하했해]|안\s*(?:되|돼|했|해|좋|낫)")
RECIPE = "combined-ko-hospital-balanced-aspect-beam4x4-v1"
CACHE = HERE / "checkpoints"
RESULTS = HERE / "results"
MANIFESTS = HERE / "manifests"
csv.field_size_limit(128 * 1024 * 1024)


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def normalized(text):
    return SPACE.sub(" ", text).strip()


def open_db(path):
    conn = sqlite3.connect(path, timeout=90)
    conn.execute("PRAGMA busy_timeout=90000")
    conn.execute("PRAGMA cache_size=-12000")
    return conn


def build_corpus(path):
    target = CACHE / "group_sentences.sqlite"
    source_sha = file_hash(path)
    if target.exists():
        with open_db(target) as existing:
            if existing.execute("SELECT sha FROM stamp").fetchone() == (source_sha,):
                return target, source_sha
    stage = target.with_name(f"{target.name}.{os.getpid()}.building")
    with open_db(stage) as db, path.open(encoding="utf-8-sig", newline="") as stream:
        db.execute("CREATE TABLE sources (rid TEXT PRIMARY KEY, hid TEXT NOT NULL, is_reply INTEGER NOT NULL, spans TEXT NOT NULL) WITHOUT ROWID")
        db.execute("CREATE TABLE stamp (sha TEXT NOT NULL)")
        for row in csv.DictReader(stream, strict=True):
            body = row["review_text"]
            spans = []
            for i, (m, bag) in enumerate(zip(json.loads(row["morphs_by_sentence"]), json.loads(row["content_tokens_by_sentence"]), strict=True)):
                display = normalized(body[m["start"]:m["end"]])
                aliased = normalized(m["text"])
                if display and canonical(aliased):
                    spans.append([i, display, aliased if aliased != display else "", bag])
            db.execute("INSERT INTO sources VALUES (?, ?, ?, ?)", (
                row["review_id"], row["hospital_id"], bool(REPLY_RX.search(body)), compact(spans),
            ))
        db.execute("INSERT INTO stamp VALUES (?)", (source_sha,))
    db.close()
    stage.replace(target)
    return target, source_sha


@dataclass(slots=True)
class Span:
    rid: str
    hid: str
    idx: int
    text: str
    bag: tuple
    topics: tuple
    issue: bool

    @property
    def ref(self):
        return [self.rid, self.idx]


def topic_labels(text):
    return tuple(k for k, q in MARKERS.items() if q.search(text)) or ("general",)


def hash_order(rid, idx):
    return hashlib.blake2b(f"{rid}/{idx}".encode(), digest_size=8).digest()


class BalancedPool:
    """Keep diverse topics and hospitals; measure topic support over all input."""
    def __init__(self):
        self.support = defaultdict(set)
        self.samples = defaultdict(dict)
        self.n = 0

    def add(self, span):
        self.n += 1
        topics = (*span.topics, "specific_issue") if span.issue else span.topics
        for topic in topics:
            self.support[topic].add(span.hid)
            hospitals = self.samples[topic]
            order = hash_order(span.hid, topic)
            # Fixed-size bottom-k sampling of hospitals per topic, then retain
            # three evidence spans per sampled hospital. No input order bias.
            if span.hid not in hospitals and len(hospitals) >= 16:
                worst = max(hospitals, key=lambda hid: hospitals[hid][0])
                if order >= hospitals[worst][0]:
                    continue
                del hospitals[worst]
            _, options = hospitals.setdefault(span.hid, (order, []))
            item = (min(len(set(span.bag)), 16), -abs(len(span.text)-70),
                    hash_order(span.rid, span.idx))
            options.append((item, span))
            options.sort(key=lambda entry: entry[0], reverse=True)
            del options[3:]

    def select(self):
        topics = sorted(self.samples, key=lambda k: (-len(self.support[k]), k))
        if "specific_issue" in topics:
            topics.remove("specific_issue")
            topics.insert(min(len(topics), 3), "specific_issue")
        streams = []
        for topic in topics:
            hospitals = sorted(self.samples[topic].values(), key=lambda x: x[0])
            streams.append([choices[i][1] for i in range(3) for _, choices in hospitals if i < len(choices)])
        result, seen = [], set()
        for i in range(48):
            for options in streams:
                if i >= len(options):
                    continue
                s = options[i]
                if (s.rid, s.idx) not in seen:
                    seen.add((s.rid, s.idx))
                    result.append(s)
                    if len(result) >= 96:
                        return result
        return result


# 그룹에 속한 리뷰에서 요약 모델이 사용할 근거 문장을 모은다.
def collect(db, manifest):
    family = manifest["family"]
    ids = manifest["review_ids"]
    require(len(set(ids)) == len(ids), f"Duplicate input review IDs: {manifest['key']}")
    allowed = manifest.get("eligible_spans", {})
    direct = family in ("regional_procedure", "hospital_procedure")
    event = family == "event"
    pool = BalancedPool()
    small = []
    matched_read = 0
    seen_event_ids = set()
    for pos in range(0, len(ids), 250):
        chunk = ids[pos:pos+250]
        placeholders = ",".join("?" for _ in chunk)
        for rid, hid, reply, raw in db.execute(
            f"SELECT rid,hid,is_reply,spans FROM sources WHERE rid IN ({placeholders}) ORDER BY rid", chunk
        ):
            matched_read += 1
            if reply and not event:
                continue
            permitted = {normalized(s) for s in allowed.get(rid, [])}
            if direct and not permitted:
                continue
            spans = []
            raw_spans = json.loads(raw)
            for i, display, alias, bag in raw_spans:
                if direct and not ({display,alias} & permitted):
                    continue
                if event and permitted and not ({display,alias} & permitted):
                    continue
                is_issue = bool(ISSUE_RX.search(display))
                if family == "negative" and not is_issue:
                    continue
                if event and not permitted and not MARKERS["event"].search(display):
                    continue
                spans.append(Span(rid,hid,i,display,tuple(bag),topic_labels(display),is_issue))
            if event and not spans:
                # The row's checked event flag is authoritative; use every
                # available source sentence when no exact event span is found.
                spans = [Span(rid,hid,i,txt,tuple(words),topic_labels(txt),bool(ISSUE_RX.search(txt)))
                         for i,txt,_,words in raw_spans]
            for s in spans:
                if event:
                    small.append(s)
                    seen_event_ids.add(rid)
                else:
                    pool.add(s)
                    if len(small) <= 96:
                        small.append(s)
    require(matched_read == len(ids), f"Unknown input IDs in {manifest['key']}")
    if event:
        require(seen_event_ids == set(ids), f"Missing event source coverage: {manifest['key']}")
    return (small if event or pool.n<=96 else pool.select()), (len(small) if event else pool.n)


def similarity(c1, c2):
    common = sum(v*c2[k] for k,v in c1.items() if k in c2)
    if not common:
        return 0.
    return common/math.sqrt(sum(v*v for v in c1.values())*sum(v*v for v in c2.values()))


def extract_group(spans, limit, eligible_indices=None):
    scores = centrality([s.bag for s in spans])
    candidates = range(len(spans)) if eligible_indices is None else eligible_indices
    order = sorted(candidates, key=lambda i: (-round(float(scores[i]),12),i))
    keys = [canonical(s.text) for s in spans]
    tr, used = [], set()
    for i in order:
        if keys[i] and keys[i] not in used:
            used.add(keys[i])
            tr.append(i)
            if len(tr) == limit:
                break
    require(tr, "No extractable sentence")
    mmr = [tr[0]]
    counts = [Counter(s.bag) for s in spans]
    span = np.ptp(scores)
    relevance = (scores - scores.min())/span if span>1e-12 else np.zeros_like(scores)
    while len(mmr)<limit:
        used = {keys[i] for i in mmr}
        remaining = [i for i in order if keys[i] and keys[i] not in used]
        if not remaining:
            break
        mmr.append(max(remaining, key=lambda i: round(0.7*float(relevance[i])
                     -0.3*max(similarity(counts[i], counts[j]) for j in mmr),12)))
    return tr, mmr, scores


def focus_sets(spans, scores, limit):
    buckets = defaultdict(list)
    for i,s in enumerate(spans):
        for topic in s.topics:
            buckets[topic].append(i)
        if s.issue:
            buckets["specific_issue"].append(i)
    ranked = sorted(buckets, key=lambda k: (-len({spans[i].hid for i in buckets[k]}),
                          -len({spans[i].rid for i in buckets[k]}),k))
    if "specific_issue" in ranked and len(ranked)>limit:
        ranked.remove("specific_issue")
        ranked.insert(limit-1, "specific_issue")
    groups=[]
    signatures=set()
    for topic in ranked:
        options=sorted(buckets[topic],key=lambda i:(-round(float(scores[i]),10),i))
        selected=[]
        for i in options:
            if all(spans[i].hid != spans[j].hid for j in selected):
                selected.append(i)
                if len(selected)>=3:
                    break
        for i in options:
            if len(selected)>=3:
                break
            if all(spans[i].rid != spans[j].rid for j in selected):
                selected.append(i)
        signature=tuple(sorted(selected))
        if signature not in signatures:
            signatures.add(signature)
            groups.append((topic,selected))
        if len(groups)>=limit:
            break
    return groups


def group_stamp(manifest, corpus_sha, version):
    return digest((version,corpus_sha,compact(manifest)))


def metadata(manifest, spans, raw_n):
    ids=manifest["review_ids"]
    return {
        **{k:v for k,v in manifest.items() if k not in ("review_ids","eligible_spans","metadata")
           and isinstance(v,(str,int,float,bool))},
        **manifest.get("metadata",{}),
        "input_review_count":len(ids), "source_review_ids_sha256":digest(sorted(ids)),
        "eligible_source_sentences":raw_n, "candidate_sentences":len(spans),
        "candidate_review_count":len({s.rid for s in spans}),
        "candidate_source_sha256":digest(compact([s.rid,s.idx,s.text]) for s in spans),
        "textrank_summary":"", "textrank_evidence":"[]","textrank_mmr_summary":"",
        "textrank_mmr_evidence":"[]", "review_kobart_summary":"","kobart_evidence":"[]",
        "summary_status":"ok","generation_failure_reason":"","encoder_review_count":0,
        "encoder_review_ids_sha256":"","generation_settings":RECIPE,
        "model_revision":REVIEW_MODELS["ko"][1],"default_model":"수정 KoBART",
    }


# 중간 결과를 SQLite에 저장해 재실행 때 사용할 수 있게 한다.
def checkpoint_db():
    db=open_db(CACHE/"group_models.sqlite")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS results (family TEXT, key TEXT, stamp TEXT, row TEXT, PRIMARY KEY (family,key))")
    db.execute("CREATE TABLE IF NOT EXISTS predictions (signature TEXT PRIMARY KEY, hypotheses TEXT NOT NULL)")
    db.commit()
    return db


class Decoder(FocusDecoder):
    def __init__(self,threads,cache):
        super().__init__("ko",threads,None)
        self.words=lru_cache(8000)(self.words)
        self.encode=lru_cache(4096)(self.encode)
        self.cache=cache

    def prompts_for(self, spans, groups, event):
        windows=[]
        if event:
            # Group adjacent reviews by focus while covering all review IDs.
            topics=defaultdict(list)
            for i,s in enumerate(spans):
                tag="event" if "event" in s.topics else s.topics[0]
                topics[tag].append(i)
            groups=list(topics.items())
        for name,indices in groups:
            tokens=[]
            sources=[]
            for i in indices:
                s=spans[i]
                words=self.encode(s.text)
                if not words:
                    continue
                # A very long user sentence can occupy multiple model windows.
                for begin in range(0,len(words),360):
                    part=words[begin:begin+360]
                    if tokens and (len(tokens)+len(self.separator)+len(part)>360 or len(sources)>=6):
                        windows.append((name,tokens,sources))
                        tokens,sources=[],[]
                    if tokens:
                        tokens+=self.separator
                    tokens+=part
                    sources.append(i)
            if tokens:
                windows.append((name,tokens,sources))
        return windows

    def decode_windows(self, windows):
        # Bind cached model outputs to source token payload, revision and all decoder options.
        outputs={}
        missing=defaultdict(list)
        for _,tokens,_ in windows:
            sig=digest((RECIPE,FOCUS_SETTINGS,self.revision,compact(tokens)))
            if sig in outputs:
                continue
            found=self.cache.execute("SELECT hypotheses FROM predictions WHERE signature=?", (sig,)).fetchone()
            if found:
                outputs[sig]=json.loads(found[0])
            else:
                outputs[sig]=None
                cutoff=min(12,max(4,len(tokens)//3))
                missing[cutoff].append((sig,tokens))
        for cutoff,batch in missing.items():
            decoded=self.translator.translate_batch(
                [["<s>",*words,"</s>"] for _,words in batch],
                beam_size=4,num_hypotheses=4,min_decoding_length=cutoff,max_decoding_length=58,
                no_repeat_ngram_size=3, disable_unk=True, max_input_length=1024,
                max_batch_size=900,batch_type="tokens",
            )
            for (sig,_),result in zip(batch,decoded,strict=True):
                hypotheses=[]
                for hypothesis in result.hypotheses:
                    text=self.tokenizer.decode([self.tokenizer.token_to_id(t) for t in hypothesis],skip_special_tokens=True)
                    hypotheses.extend(self.sentences(text))
                outputs[sig]=list(dict.fromkeys(normalized(s) for s in hypotheses if s.strip()))
                self.cache.execute("INSERT OR REPLACE INTO predictions VALUES (?,?)",(sig,compact(outputs[sig])))
        return [outputs[digest((RECIPE,FOCUS_SETTINGS,self.revision,compact(tokens)))] for _,tokens,_ in windows]


def anchored_options(decoder, spans, window, hypotheses, family):
    name,_,indices=window
    options=[]
    is_target=family in ("hospital_procedure","regional_procedure","negative","event")
    for text in hypotheses:
        if family in ("hospital_procedure","regional_procedure") and (
                not PRAISE.search(text) or NEGATED.search(text)):
            continue
        if family == "event" and not (EVENT.search(text) or re.search(
                r"가격|비용|저렴|예약금|지원받|적립|당첨|첫\s*방문가|결제|혜택|후기\s*작성", text)):
            continue
        words=decoder.words(text)
        best=None
        for i in set(indices):
            s=spans[i]
            exact=canonical(s.text)==canonical(text)
            if not exact and (not words or not decoder.words(s.text)):
                continue
            overlap=len(words & decoder.words(s.text))/max(len(words),1)
            if not exact and overlap<0.52:
                continue
            if set(NUMBER.findall(text))-set(NUMBER.findall(s.text)):
                continue
            if bool(NEGATE.search(text)) != bool(NEGATE.search(s.text)) and not exact:
                continue
            if family=="negative" and not ISSUE_RX.search(text):
                continue
            if is_target and not exact and len(words)<2:
                continue
            quality=overlap + 0.08*bool(name in topic_labels(text)) + 0.012*min(len(words),14) + 0.12*exact
            if text[-1:] in ".?!。？！":
                quality+=0.04
            candidate=(quality,text,i,words)
            if best is None or quality>best[0]:
                best=candidate
        if best:
            options.append(best)
    return options


def rank_hypotheses(options, spans, limit):
    selected=[]
    for quality,text,i,words in sorted(options,key=lambda row:(-row[0],row[2],row[1])):
        if any(j==i or canonical(other)==canonical(text) or
               (words and other_words and len(words & other_words)/min(len(words),len(other_words))>=0.65)
               for _,other,j,other_words in selected):
            continue
        selected.append((quality,text,i,words))
        if len(selected)==limit:
            break
    return selected


def run_batch(decoder, jobs):
    windows=[w for j in jobs for w in j["windows"]]
    all_outputs=iter(decoder.decode_windows(windows))
    for job in jobs:
        row,spans=job["row"],job["spans"]
        windows=job["windows"]
        options=[]
        for window in windows:
            options.extend(anchored_options(decoder,spans,window,next(all_outputs),row["family"]))
        best=rank_hypotheses(options,spans,job["limit"])
        if not best and windows:
            # The original short evidence recovery recipe accepts source-identical
            # model output on short reviews. Give individual source spans a new beam.
            indices=list(dict.fromkeys(job['mmr']+job['tr']))[:4]
            extra=decoder.prompts_for(spans,[(f"source_{i}",[i]) for i in indices],False)
            for window,hyp in zip(extra,decoder.decode_windows(extra),strict=True):
                options.extend(anchored_options(decoder,spans,window,hyp,row["family"]))
            best=rank_hypotheses(options,spans,job["limit"])
        if best:
            row["review_kobart_summary"]="\n".join(text for _,text,_,_ in best)
            row["kobart_evidence"]=compact([spans[i].ref for _,_,i,_ in best])
        elif windows:
            row["summary_status"]="generation_failure"
            row["generation_failure_reason"]="모델 생성 후보 중 원문과 대조 가능한 문장이 없음"
        require(len(row["review_kobart_summary"].splitlines())<=job["limit"],"Generated too many sentences")
        decoder.cache.execute("INSERT OR REPLACE INTO results VALUES (?,?,?,?)",
                     (row["family"],row["key"],job["stamp"],compact(row)))
    decoder.cache.commit()


def prepare_job(corpus,manifest,stamp):
    spans,raw_n=collect(corpus,manifest)
    row=metadata(manifest,spans,raw_n)
    one= len(manifest["review_ids"])<=1 or len({canonical(s.text) for s in spans})<=1
    limit=1 if one else (2 if row["family"]=="hospital_procedure" else 3)
    if not spans:
        row["summary_status"]="no_reviews" if not manifest["review_ids"] else "no_eligible_evidence"
        return dict(row=row,spans=[],stamp=stamp,limit=limit,windows=[],tr=[],mmr=[])
    tr,mmr,scores=extract_group(spans,limit)
    for prefix,indices in (("textrank",tr),("textrank_mmr",mmr)):
        row[prefix+"_summary"]="\n".join(spans[i].text for i in indices)
        row[prefix+"_evidence"]=compact([spans[i].ref for i in indices])
    groups=focus_sets(spans,scores,limit)
    return dict(row=row,spans=spans,stamp=stamp,limit=limit,groups=groups,tr=tr,mmr=mmr)


def export(db,records,corpus_sha,version,family):
    rows=[]
    for m in records:
        saved=db.execute("SELECT stamp,row FROM results WHERE family=? AND key=?", (family,m["key"])).fetchone()
        require(saved and saved[0]==group_stamp(m,corpus_sha,version), f"Incomplete group: {family}/{m['key']}")
        row=json.loads(saved[1])
        require(row["source_review_ids_sha256"]==digest(sorted(m["review_ids"])), "Mismatched summary inputs")
        ids=set(m["review_ids"])
        for prefix in ("textrank","textrank_mmr","kobart"):
            refs=json.loads(row[prefix+"_evidence"])
            text=row["review_kobart_summary" if prefix=="kobart" else prefix+"_summary"]
            require(len(text.splitlines())==len(refs) and all(rid in ids for rid,_ in refs),"Incorrect summary evidence")
        if family=="event":
            require(row["encoder_review_ids_sha256"]==row["source_review_ids_sha256"] or not ids, "Missing event encoder evidence")
        rows.append(row)
    require(len(rows)==len({r["key"] for r in rows}), f"Duplicate output keys: {family}")
    if rows:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        save_csv(RESULTS / f"summary_{FAMILIES[family]}.csv",rows,fields)
    return dict(Counter(r["summary_status"] for r in rows))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--families",nargs="+",choices=FAMILIES,default=list(FAMILIES))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--index-only",action="store_true")
    args=p.parse_args()
    require(args.batch>0 and args.threads>0,"Batch/threads must be positive")
    CACHE.mkdir(parents=True,exist_ok=True)
    RESULTS.mkdir(parents=True,exist_ok=True)
    corpus_path,corpus_sha=build_corpus(HERE/"combined_reviews.csv")
    if args.index_only:
        print("Indexed combined Korean reviews",corpus_sha,flush=True)
        return
    version=digest((file_hash(Path(__file__)),file_hash(RELEASE/"extract.py"),file_hash(RELEASE/"generate.py")))
    corpus=open_db(corpus_path)
    db=checkpoint_db()
    decoder=Decoder(args.threads,db)
    for family in args.families:
        path=MANIFESTS/f"{family}.jsonl"
        def records():
            with path.open(encoding="utf-8-sig") as stream:
                yield from (json.loads(line) for line in stream if line.strip())
        with path.open("rb") as stream:
            n_groups=sum(1 for line in stream if line.strip())
        start=time.monotonic()
        jobs=[]
        for j,manifest in enumerate(records(),1):
            require(manifest["family"]==family,"Unexpected family")
            stamp=group_stamp(manifest,corpus_sha,version)
            check=db.execute("SELECT stamp FROM results WHERE family=? AND key=?",(family,manifest["key"])).fetchone()
            if not check or check[0]!=stamp:
                job=prepare_job(corpus,manifest,stamp)
                if job["spans"]:
                    windows=decoder.prompts_for(job["spans"],job["groups"],family=="event")
                    job["windows"]=windows
                    used=sorted({job["spans"][i].rid for _,_,indices in windows for i in indices})
                    job["row"]["encoder_review_count"]=len(used)
                    job["row"]["encoder_review_ids_sha256"]=digest(used)
                    if family=="event":
                        require(used==sorted(manifest["review_ids"]),f"Incomplete event encoder input: {manifest['key']}")
                jobs.append(job)
            if jobs and (len(jobs)>=args.batch or j==n_groups):
                run_batch(decoder,jobs)
                jobs=[]
                print(f"{family} {j}/{n_groups}, {(time.monotonic()-start):.1f}s",flush=True)
        counts=export(db,records(),corpus_sha,version,family)
        print(f"{family} published: {counts}",flush=True)


if __name__=="__main__":
    main()
