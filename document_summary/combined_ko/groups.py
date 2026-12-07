# 통합 리뷰를 지역·시술·불만·이벤트 기준으로 묶고 요약용 멤버십과 통계를 만든다.
"""Build the review ID populations behind summaries and dashboard statistics."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
START, END = "2026-06-01", "2026-11-30"
ALL = "전체"
NULLS = {"", "NULL", "null"}
EVENTS = ("할인", "프로모션", "기타")
csv.field_size_limit(128 * 1024 * 1024)


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream, strict=True)


def write_rows(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".building")
    try:
        with tmp.open("w", encoding="utf-8-sig" if fields else "utf-8", newline="") as f:
            if fields:
                writer = csv.DictWriter(f, fields)
                writer.writeheader()
                writer.writerows(rows)
            else:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            f.flush()
            os.fsync(f.fileno())
        if path.exists():
            with path.open("rb") as current, tmp.open("rb") as incoming:
                if hashlib.file_digest(current, "sha256").digest() == hashlib.file_digest(incoming, "sha256").digest():
                    return
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def table(folder, name, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"Unexpected empty table: {name}")
    write_rows(folder / f"{name}.csv", rows, tuple(rows[0]))


def load_team(repo):
    """Use the team's original procedure dictionary and 2018 map crosswalk."""
    from importlib.util import module_from_spec, spec_from_file_location

    def load(name):
        path = repo / "sentiment" / f"{name}.py"
        spec = spec_from_file_location(f"dashboard_{name}", path)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return load("procedures"), load("geo")


def region_paths(address):
    pieces = address.split()
    if not pieces:
        raise ValueError("Missing address")
    parts = ["경기도" if pieces[0] == "경기" else pieces[0]]
    if not parts[0].endswith(("도", "시")):
        raise ValueError(f"Unknown province: {parts[0]}")
    paths = [tuple(parts)]
    for token in pieces[1:3]:
        if not token.endswith(("시", "군", "구")):
            break
        parts.append(token)
        paths.append(tuple(parts))
    return paths


def region_meta(path, department):
    return {"region_path": " / ".join(path), "region_level": "시도" if len(path) == 1 else path[-1][-1],
            "dept_scope": department}


def read_probabilities(repo, translated_ids):
    import duckdb
    source = repo / "sentiment/out/koelectra_all.parquet"
    rows = duckdb.read_parquet(str(source)).project("review_id, prob_neg").fetchall()
    scores = {}
    for rid, value in rows:
        # This parquet covers raw Korean *and* original foreign-language inputs.
        # The latter predictions cannot stand in for new translated inputs.
        if rid in translated_ids:
            continue
        if rid in scores or not 0 <= float(value) <= 1:
            raise ValueError(f"Invalid source probability: {rid}")
        scores[rid] = float(value)
    return scores


SKIN_DEVICE = re.compile(r"\b(?:IPL|LDM)\b|브이빔|엑셀브이|포텐자|실펌|아그네스|아쿠아필|압출", re.I)
SKIN_DISEASE_ONLY = re.compile(r"여드름|흉터|모공|기미|잡티")
SKIN_TREATMENT = re.compile(r"(?:여드름|흉터|모공|기미|잡티).{0,12}(?:치료|진료|시술|레이저|관리|제거|압출|개선)|"
                            r"(?:치료|시술|레이저|관리|압출).{0,12}(?:여드름|흉터|모공|기미|잡티)")
EYE_CONTEXT = re.compile(r"눈|쌍꺼풀|쌍수|상안검|하안검|트임")


def tag_text(text, team):
    tags = set(team.tag_procedures(text))
    if "눈" in tags and "절개" in text and not EYE_CONTEXT.search(text):
        tags.discard("눈")
    if "피부/레이저" in tags and "피부/레이저" not in team.tag_procedures(SKIN_DISEASE_ONLY.sub(" ", text)):
        if not SKIN_TREATMENT.search(text):
            tags.discard("피부/레이저")
    if SKIN_DEVICE.search(text):
        tags.add("피부/레이저")
    if "가슴" in tags and re.search(r"유방암|유방검진|유방\s*초음파", text) and not re.search(r"가슴\s*(?:성형|수술|확대|축소|재)|모티바|보형물",text):
        tags.discard("가슴")
    return tags


PRAISE = re.compile(r"만족|맘에\s*들|마음에\s*들|자연스[러럽]|(?:효과|라인|모양|결과|경과|경험|피부|피붓결).{0,8}(?:좋|만족|확실|훌륭|예쁘|있어|있었)|"
                    r"(?:너무|정말|더|아주)\s*(?:예[뻐쁘]|예뻤|이[뻐쁘])|(?:잘\s*(?:됐|되었|나왔|나와|받았|받고)|추천(?:해요|합니다|드려|하고))|"
                    r"(?:많이|확실히|눈에\s*띄게)\s*(?:줄|개선|나아|좋아)|매끈해|깨끗해|깨끗해졌")
NEGATED = re.compile(r"불만족|아쉽|실망|부작용|비추천|후회|이상해|망했|최악|만족.{0,6}(?:못|않|없)|"
                     r"(?:효과|변화).{0,4}(?:없|못)|(?:안|못)\s*(?:예쁘|좋|추천)|좋지\s*않|잘못")
CLINIC = re.compile(r"(?:안녕하세요.{0,35}(?:의원|클리닉|병원|피부과|성형외과).{0,10}(?:입니다|입니다만)|"
                   r"고객님[,.! ]|소중한\s*(?:리뷰|후기|의견).{0,8}(?:감사|남겨)|병원\s*측\s*답변)")
EVENT = re.compile(r"이벤트|할인|쿠폰|패키지|패키쥐|행사|프로모션|혜택|체험단|특가|공짜|무료|사은|증정|"
                   r"포인트|멤버십|리뷰.{0,8}(?:작성|쓰면)|promotion|discount|coupon|event|special offer", re.I)

# Source-grounding adjudication is limited to the listed (review, exact
# sentence digest, procedure) tuples. Survey membership and sentiment scores are
# unaffected, as are all other sentences from these same reviews.
PRAISE_EXCLUSIONS = {
    "local:c46d63bf783bd32c745ea9efdbe42e95c73c3c7121098f8fa81a02970b585d3b:1":
        ("36c7052854a67a11efcb79c77aceeaba231a6cad800fe2cb1e98c6a5cb88f6f7", {"눈"}),
    "local:df82fd655b30c18b4d31045e4054a546ae216c870d02148836d73b5831a94e58:1":
        ("053e549de06908297001179b762e97efd43fb3c752c9225af969269d9519e304", {"지방", "필러/보톡스"}),
    "local:dd1979f127f76db8bdf31dc10a9dce11a28600dadd161156ccc9a2740246abd8:1":
        ("01205d1c980f8e32296f34a9b342cbaec8996821bf68893c32143f368b5bbc77", {"리프팅", "필러/보톡스"}),
    "local:96d941d8d71e2b6bd9f68c4bed5a3152e541145579b2ece7c45af7720722d1a3:1":
        ("4abb5e47bb6d12cf86d1529cb92cd52ecee706d17d661f0a8ef0171af748d486", {"필러/보톡스"}),
    "local:a449a2177d0f5598e1842613f909b62d6aed9ba0c9762038815ddcb511db935d:1":
        ("f58a72f84dc9ff9f5f923568cf9016a74d3e703a55f9a8c284b9fc37020869af", {"가슴", "지방"}),
    "local:a8ced42aa912451c2863767b867a52fcaceb78ec3c386fa98afdf9e94df5f718:1":
        ("c982fb54e989537937590d1e8356c9b3a10a23733cafe7960fa79abb97ad2bf9", {"가슴", "지방"}),
    "local:e0cbd9eb7f0cace5b25ab43295254b7a4f25ceefd2ea5dd5cb0f5a7944ce38ee:1":
        ("b464938191c916e16a74b3460524884d30654bf5792692a60f0a500e0164ce84", {"가슴", "지방"}),
}


def direct_praise(sentence, tagger):
    # Keep the claim in the same clause as its procedure. Do not transfer
    # general compliments on staff or scheduling to a treatment outcome.
    if CLINIC.search(sentence) or NEGATED.search(sentence):
        return set()
    procedures = set()
    for clause in re.split(r"[,;；]|(?:하지만|반면|그런데)|(?<=[가-힣])(?:지만|는데)\s+", sentence):
        if PRAISE.search(clause):
            procedures.update(tagger(clause))
    return procedures


@dataclass
class Review:
    rid: str
    hospital: str
    name: str
    dept: str
    address: str
    day: str
    event: str
    language: str
    prob: float | None
    tags: set
    praise: dict
    event_spans: list


def source_rows(combined):
    for row in csv_rows(combined):
        yield row, row["review_text"], [s["text"] for s in json.loads(row["morphs_by_sentence"])]


def review_data(team, combined, scores, translations, raw_path=ROOT/"raw.csv"):
    metadata = {row["review_id"]: (row["hospital_id"],row["department"],row["address"],row["review_date"])
                for row in csv_rows(raw_path)}
    reviews = {}
    tagger = lambda value: tag_text(value, team)
    for row, body, sentences in source_rows(combined):
        rid = row["review_id"]
        hospital, dept, address, day = metadata[rid]
        if rid in reviews or (hospital,dept,address) != (row["hospital_id"],row["department"],row["address"]):
            raise ValueError(f"Duplicate review ID or inconsistent hospital metadata: {rid}")
        if day not in NULLS:
            date.fromisoformat(day)
        event = row["event_type"] if row["event_mentioned"].upper() == "TRUE" else ""
        if event and event not in EVENTS:
            raise ValueError(f"Unknown event type {event}")
        tags = tagger(body)
        praise = defaultdict(list)
        if tags and scores.get(rid,1) < .5 and not CLINIC.search(body):
            for sentence in sentences:
                candidates = direct_praise(sentence,tagger) & tags
                omission = PRAISE_EXCLUSIONS.get(rid)
                if omission and hashlib.sha256(sentence.encode("utf-8")).hexdigest() == omission[0]:
                    candidates.difference_update(omission[1])
                for tag in candidates:
                    praise[tag].append(sentence)
        mentioned = [s for s in sentences if EVENT.search(s)] if event else []
        if event and not mentioned:
            mentioned = list(sentences) or [body]
        reviews[rid] = Review(rid,hospital,row["hospital_name"],dept,address,day,event,
                              "en" if rid in translations else "ko",scores.get(rid),tags,dict(praise),mentioned)
    if not (len(reviews)==139042 and translations<=reviews.keys()
            and all(r.prob is not None or r.language=="en" for r in reviews.values())):
        raise ValueError("Unexpected corpus or prediction coverage")
    return reviews


def group(family, key, reviews, meta, spans=None, complete=True):
    ids = sorted(r.rid for r in reviews)
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate group member: {key}")
    status = "ready" if complete else "partial_sentiment"
    if not ids:
        status = "no_reviews"
    elif spans is not None and not spans:
        status = "no_evidence"
    return {"family":family,"key":key,**meta,"input_review_count":len(ids),
            "source_review_ids_sha256":hashlib.sha256("\n".join(ids).encode()).hexdigest(),
            "status":status,"coverage_complete":int(complete),"review_ids":ids,"eligible_spans":spans or {}}


# 리뷰의 지역과 시술 속성으로 그룹을 구성할 인덱스를 만든다.
def index_reviews(reviews, geo):
    regions, hosp_proc, monthly = defaultdict(list), defaultdict(list), defaultdict(list)
    cross = Counter()
    for r in reviews.values():
        paths = region_paths(r.address)
        geo_sido, geo_sgg = geo.map_address(r.address)
        for path in paths:
            cross[path, geo_sido or "", geo_sgg or ""] += 1
            for dept in (ALL,r.dept):
                regions[path,dept].append(r)
        if r.language == "ko":
            for tag in r.tags:
                hosp_proc[r.hospital,tag].append(r)
        if r.day not in NULLS:
            monthly[r.day[:7]].append(r)
        elif r.event:
            raise ValueError(f"Undated event needs an explicit bucket: {r.rid}")
    if len(regions)!=570:
        raise ValueError(f"Unexpected region coverage: {len(regions)}")
    return regions,hosp_proc,monthly,cross


def wilson(success,total):
    if not total:
        return None
    z = 1.959963984540054
    p = success / total
    return (p+z*z/(2*total)-z*math.sqrt(p*(1-p)/total + z*z/(4*total*total)))/(1+z*z/total)


def nonnegative(rows):
    return [r for r in rows if r.prob is not None and r.prob < .5]


def positive_spans(rows, category):
    return {r.rid:r.praise[category] for r in rows if category in r.praise}


def review_counts(rows):
    translated = sum(r.language=="en" for r in rows)
    return {"review_count":len(rows),"hospital_count":len({r.hospital for r in rows}),
            "korean_reviews":len(rows)-translated,"translated_reviews":translated}


def sentiment_counts(rows):
    scored=sum(r.prob is not None for r in rows)
    negative=sum(r.prob is not None and r.prob>=.5 for r in rows)
    return {"scored_reviews":scored,"unscored_reviews":len(rows)-scored,"negative_reviews":negative,
            "nonnegative_reviews":scored-negative,"negative_rate":negative/scored if scored else None}


def region_groups(regions):
    for (path,dept),rows in sorted(regions.items()):
        meta = {**region_meta(path,dept),**review_counts(rows)}
        key = f"{meta['region_path']}|{dept}"
        yield group("region",key,rows,meta)


def negative_groups(regions):
    for (path, dept),rows in sorted(regions.items()):
        recent=[r for r in rows if r.language=="ko" and START<=r.day<=END]
        counts=sentiment_counts(recent)
        meta={**region_meta(path,dept),"analysis_population":"ko_original",**review_counts(recent),**counts,"start_date":START,"end_date":END}
        key=f"{meta['region_path']}|{dept}|{START}..{END}"
        negative=[r for r in recent if r.prob is not None and r.prob>=.5]
        yield group("negative",key,negative,meta,complete=not counts["unscored_reviews"])


def procedure_groups(regions, reviews, team):
    national={}
    for dept in sorted({r.dept for r in reviews.values()} | {ALL}):
        tagged=[r for r in reviews.values() if r.language=="ko" and (dept==ALL or r.dept==dept) and r.tags]
        nn=nonnegative(tagged)
        national[dept]=(len(nn), Counter(tag for r in nn for tag in r.tags),
                        sum(r.prob is None for r in tagged))
    for (path,dept),rows in sorted(regions.items()):
        tagged=[r for r in rows if r.language=="ko" and r.tags]
        positive=nonnegative(tagged)
        nat_den, nat_num, missing_national=national[dept]
        key=f"{' / '.join(path)}|{dept}"
        per_tag=[]
        for tag in team.PROCEDURES:
            relevant=[r for r in tagged if tag in r.tags]
            candidates=nonnegative(relevant)
            share=len(candidates)/len(positive) if positive else None
            nat_share=nat_num[tag]/nat_den if nat_den else None
            lq=share/nat_share if share is not None and nat_share else None
            per_tag.append((tag,relevant,candidates,share,nat_share,lq))
        ranked = sorted((x for x in per_tag if x[2] and x[-1] is not None),
                        key=lambda x:(-x[-1],-len(x[2]),x[0]))
        best = ranked[0][0] if ranked else ""
        detail=[]
        for tag,relevant,candidates,share,nat_share,lq in per_tag:
            detail.append({**region_meta(path,dept),"analysis_population":"ko_original","procedure":tag,**review_counts(relevant),
                **sentiment_counts(relevant),"tagged_nonnegative_region_reviews":len(positive),
                "tagged_unscored_region_reviews":sum(r.prob is None for r in tagged),
                "tagged_nonnegative_national_reviews":nat_den,"procedure_nonnegative_national_reviews":nat_num[tag],
                "tagged_unscored_national_reviews":missing_national,"local_share":share,"national_share":nat_share,
                "specialization":lq,"ranked_first":int(tag==best),"coverage_complete":int(not missing_national)})
        meta={**region_meta(path,dept),"analysis_population":"ko_original","procedure":best,"specialization":ranked[0][-1] if best else None,
              "tagged_nonnegative_region_reviews":len(positive),
              "tagged_unscored_region_reviews":sum(r.prob is None for r in tagged),
              "tagged_unscored_national_reviews":missing_national,
              "single_hospital":int(len({r.hospital for r in rows})==1)}
        candidates=ranked[0][2] if best else []
        meta.update(review_counts(candidates))
        yield detail,group("regional_procedure",key+"|"+(best or "근거없음"),candidates,meta,
                           positive_spans(candidates,best),complete=not missing_national)


def hospital_procedures(hosp_proc):
    by_tag=defaultdict(list)
    for (hospital,tag),rows in hosp_proc.items():
        if len(rows)>=5:
            counts=sentiment_counts(rows)
            lower=wilson(counts["nonnegative_reviews"],counts["scored_reviews"])
            by_tag[tag].append((hospital, rows, counts, lower))
    for tag,entries in sorted(by_tag.items()):
        unfixed=sum(bool(info["unscored_reviews"]) for _,_,info,_ in entries)
        entries.sort(key=lambda x:(-(x[3] if x[3] is not None else -1),-x[2]["scored_reviews"],x[0]))
        last=None
        rank=None
        for pos,(hospital,rows,counts,lower) in enumerate(entries,1):
            criterion=(lower,counts["scored_reviews"])
            if criterion!=last:
                rank=pos if lower is not None else None
                last=criterion
            r=rows[0]
            nn=nonnegative(rows)
            meta={"hospital_id":hospital,"hospital_name":r.name,"dept_scope":r.dept,"analysis_population":"ko_original","procedure":tag,
                  "region_path":" / ".join(region_paths(r.address)[-1]),**review_counts(rows),**counts,
                  "nonnegative_rate":len(nn)/counts["scored_reviews"] if counts["scored_reviews"] else None,
                  "wilson_lower_95":lower,"rank":rank,"ranking_complete":int(not unfixed)}
            yield group("hospital_procedure",hospital+"|"+tag,nn,meta,positive_spans(nn,tag),
                        complete=not counts["unscored_reviews"])


def event_groups(monthly):
    first,last=min(monthly),max(monthly)
    year,month=map(int,first.split("-"))
    periods=[]
    while (key:=f"{year:04d}-{month:02d}") <= last:
        periods.append((key,"month",monthly.get(key,[])))
        year+=month//12
        month=month%12+1
    periods.append((f"{START}..{END}","six_complete_months",
                    [r for m,rows in monthly.items() if START[:7]<=m<=END[:7] for r in rows]))
    for key,kind,rows in periods:
        event=[r for r in rows if r.event]
        counts=Counter(r.event for r in event)
        meta={"period":key,"period_kind":kind,"partial_month":int(kind=="month" and key==last),
              "all_dated_reviews":len(rows),"event_reviews":len(event),
              **{k:counts[k] for k in EVENTS},**review_counts(event)}
        spans={r.rid:r.event_spans for r in event}
        yield group("event",key,event,meta,spans)


def aggregate_row(record):
    return {k:v for k,v in record.items() if k not in ("review_ids","eligible_spans")}


# 그룹별 집계와 모델 입력 목록을 작성한다.
def build(args):
    if not (args.team_repo / "sentiment" / "procedures.py").exists():
        raise ValueError("Supply --team-repo with the project checkout containing sentiment/ and data/external/")
    team, geo = load_team(args.team_repo)
    translations={row["review_id"] for row in csv_rows(args.input_dir/"preprocessed_en_ko.csv")}
    scores=read_probabilities(args.team_repo,translations)
    reviews=review_data(team,args.combined,scores,translations,args.input_dir/"raw.csv")
    scored_count=sum(r.prob is not None for r in reviews.values())
    print("loaded",len(reviews),"scored",scored_count,flush=True)
    regions,hosp_proc,monthly,cross=index_reviews(reviews,geo)
    outputs = args.out / "manifests"
    aggs = args.out / "aggregates"
    def emit(family,data):
        rows=list(data)
        keys={r["key"] for r in rows}
        if len(keys)!=len(rows):
            raise ValueError(f"Duplicate group key: {family}")
        write_rows(outputs/(family+".jsonl"),rows)
        table(aggs,family,(aggregate_row(r) for r in rows))
        print(family,len(rows),Counter(r["status"] for r in rows),flush=True)

    emit("region",region_groups(regions))
    events=list(event_groups(monthly))
    assert sum(r["event_reviews"] for r in events if r["period_kind"]=="month")==2225
    emit("event",events)
    emit("negative",negative_groups(regions))
    proc_records=list(procedure_groups(regions,reviews,team))
    table(aggs,"specialization_by_procedure",(row for detail,_ in proc_records for row in detail))
    emit("regional_procedure",(record for _,record in proc_records))
    emit("hospital_procedure",hospital_procedures(hosp_proc))
    table(aggs,"region_boundary_crosswalk",({"region_path":" / ".join(path),"region_level":"시도" if len(path)==1 else path[-1][-1],
          "boundary_year":2018,"sido_code":sido,"sigungu_code":sgg,"review_count":n}
         for (path,sido,sgg),n in sorted(cross.items())))
    # This path was used only for the provisional merge that awaited translation
    # probabilities. Under the final population definition every scored input
    # is an original Korean review.
    (aggs/"missing_sentiment.csv").unlink(missing_ok=True)
    table(aggs,"analysis_populations",(
        {"family":family,"population":pop,"korean_reviews":138809,"translated_reviews":233 if pop=="combined" else 0}
        for family,pop in [("hospital","combined"),("region","combined"),("regional_procedure","ko_original"),
                           ("negative","ko_original"),("event","combined"),("hospital_procedure","ko_original")]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team-repo",type=Path,default=ROOT)
    parser.add_argument("--input-dir",type=Path,default=ROOT,help="Directory with the private source CSV files")
    parser.add_argument("--combined",type=Path,default=HERE/"combined_reviews.csv")
    parser.add_argument("--out",type=Path,default=HERE)
    build(parser.parse_args())
