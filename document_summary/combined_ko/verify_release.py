# 공개용 집계·요약·평가 결과를 원본 모집단과 대조해 검증한다.
"""Reconcile the combined Korean release with the source corpus and submitted sentiment scores.

Run with Python/duckdb and --team-repo pointing at the checkout with sentiment/out.
--stage inputs can run before model inference ends. The final release_checks.json
is written only after all six outputs and their complete evaluations pass.
If the dataframe and model packages live in separate environments, pass the
reviewed-summary Python executable as --candidate-python.
"""
import argparse
import hashlib
import json
import math
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from statistics import NormalDist, mean

from groups import ALL, END, EVENTS, HERE, START, csv_rows, load_team, region_paths, tag_text


NAMES = {"hospital": "hospital", "region": "region", "regional_procedure": "region_procedure",
         "negative": "region_negative", "event": "event", "hospital_procedure": "hospital_procedure"}
COUNTS = dict(hospital=4032, region=570, regional_procedure=570, negative=570, event=188, hospital_procedure=3273)
SAMPLE = dict(hospital=50, region=60, regional_procedure=30, negative=30, event=30, hospital_procedure=30)
MODELS = {"TextRank": "textrank_summary", "TextRank+MMR": "textrank_mmr_summary", "KoBART (수정)": "review_kobart_summary"}
METRICS = ("rouge1_f1", "rouge2_f1", "rougeL_f1", "rougeLsum_f1")
FLAGS = ("unsupported", "reversal", "omission", "repetition")
EVENT_REVIEWED = {
    "2023-11": ("43ba2eff8006a169a3f75e0d2860e5c39ac4612731538e55d2f5bc58a82dd8ef",
                "프로모션 빈도와 가격이 괜찮다는 방문자 평가를 보존했다."),
    "2024-02": ("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                "이벤트 언급 0건. 세 모델 요약과 근거 ID가 모두 비어 있다."),
    "2026-06": ("151fb5375817bde9d74fc31ad763cd2d1d52fc8f35297e332898beb7cf0e0308",
                "평소 비용 부담과 이벤트 때 재방문할 의향, 상하안검 행사, 부담스럽지 않은 가격이 각각 근거에 있다."),
    "2026-11": ("a69aaffa7e18622cb620e6d4311cac5ca1b51b6eda1887efc386fb239dbb4ab0",
                "문신 제거 비용, 행사 정보 안내, 혜택을 미리 확인하라는 원문 내용과 일치했다."),
    "2026-12": ("89b9c2d6c44cc0498f43f1d312c6498eb9d6d0284ec7968e5f84ced4ed8b2959",
                "부분월. 런칭 할인가와 첫 방문 가격 경험이 있다. 첫 문장에서 원문의 ‘상담’이 빠져 무엇을 직접 받았는지는 불분명하다."),
    "2026-06-01..2026-11-30": ("22614bb165e3a3a00e144faa52fc44e1a0e6aba56510cc3270f584821d0e4cf3",
                "첫 방문, 카톡 친구 추가 체험가, 혜택 확인이 원문에 있다. ‘12월 첫방문 이벤트’는 9월 26일 작성 리뷰에 나온 표현이다."),
}


def check(value, message):
    if not value:
        raise ValueError(message)


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ids_sha(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def ratio(a, b):
    return a / b if b else None


def close(actual, expected, where):
    if expected is None:
        check(actual in (None, ""), where)
    else:
        check(math.isclose(float(actual), expected, rel_tol=1e-11, abs_tol=1e-12), where)


def table(path, fields):
    result = {}
    for row in csv_rows(path):
        key = tuple(row[k] for k in fields)
        check(key not in result and None not in row, f"Duplicate key or malformed CSV in {path.name}: {key}")
        result[key] = row
    return result


def write_report(path, obj):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def coefficient(good, n):
    if not n:
        return None
    z = NormalDist().inv_cdf(.975)
    p = good / n
    return ((p + z*z/(2*n) - z * math.sqrt((p*(1-p) + z*z/(4*n))/n))
            / (1 + z*z/n))


class Population:
    def __init__(self, team_repo):
        import duckdb
        procedures, geo = load_team(team_repo)
        self.procedures = tuple(procedures.PROCEDURES)
        self.parquet = team_repo / "sentiment/out/koelectra_all.parquet"
        self.probabilities = {}
        for rid, probability in duckdb.read_parquet(str(self.parquet)).project("review_id, prob_neg").fetchall():
            check(rid not in self.probabilities and 0 <= probability <= 1, "Duplicate or invalid probability")
            self.probabilities[rid] = probability
        self.lang, self.event, self.hospital, self.day = {}, {}, {}, {}
        self.by_hospital, self.by_region, self.by_month = defaultdict(set), defaultdict(set), defaultdict(set)
        self.crosswalk = Counter()
        mapped_addresses = {}
        self.by_tag, self.hosp_tag, self.national = defaultdict(set), defaultdict(set), defaultdict(set)
        self.pos = set()
        self.original = set()
        self.recent = set()
        self.tagged = set()
        for r in csv_rows(HERE / "combined_reviews.csv"):
            rid, hid, dept = r["review_id"], r["hospital_id"], r["department"]
            check(rid not in self.lang and r["text_kind"] == "ko_text", "Invalid combined review")
            self.lang[rid], self.hospital[rid], self.day[rid] = r["source_language"], hid, r["review_date"]
            self.by_hospital[hid].add(rid)
            addr = r["address"]
            if addr not in mapped_addresses:
                province_code, district_code = geo.map_address(addr)
                mapped_addresses[addr] = (region_paths(addr), province_code or "", district_code or "")
            paths, province_code, district_code = mapped_addresses[addr]
            for path in paths:
                region = " / ".join(path)
                level = "시도" if len(path) == 1 else path[-1][-1]
                self.crosswalk[region, level, "2018", province_code, district_code] += 1
                for scope in (ALL, dept):
                    self.by_region[region, scope].add(rid)
            day = r["review_date"]
            if day not in ("", "NULL"):
                date.fromisoformat(day)
                self.by_month[day[:7]].add(rid)
            if r["event_mentioned"] == "TRUE":
                check(r["event_type"] in EVENTS and day not in ("", "NULL"), "Invalid event date or type")
                self.event[rid] = r["event_type"]
            if self.lang[rid] == "ko":
                self.original.add(rid)
                if START <= day <= END:
                    self.recent.add(rid)
                if self.probabilities[rid] < .5:
                    self.pos.add(rid)
                tags = tag_text(r["review_text"], procedures)
                if tags:
                    self.tagged.add(rid)
                    for scope in (ALL, dept):
                        self.national[scope].add(rid)
                    for tag in tags:
                        self.hosp_tag[hid, tag].add(rid)
                        self.by_tag[tag].add(rid)
        check(len(self.lang) == 139042 and len(self.original) == 138809, "Unexpected combined population")
        check(len(self.by_region) == 570 and len(self.event) == 2225, "Unexpected group population")


def months(first, last):
    y, m = map(int, first.split("-"))
    while (s := f"{y:04d}-{m:02d}") <= last:
        yield s
        y, m = y + m//12, m%12 + 1


# 원본 자료에서 순위를 재계산하는 데 필요한 집계와 대상을 구성한다.
def ranking_inputs(p):
    details = table(HERE / "aggregates/specialization_by_procedure.csv", ["region_path", "dept_scope", "procedure"])
    check(len(details) == len(p.procedures) * len(p.by_region), "Incomplete location quotient table")
    best = {}
    for (region, scope), ids in p.by_region.items():
        local = ids & p.pos & p.tagged
        country = p.national[scope] & p.pos
        ranking = []
        for tag in p.procedures:
            d = details[region, scope, tag]
            good = local & p.by_tag[tag]
            national = country & p.by_tag[tag]
            close(d["tagged_nonnegative_region_reviews"], len(local), region)
            close(d["tagged_nonnegative_national_reviews"], len(country), region)
            close(d["procedure_nonnegative_national_reviews"], len(national), region)
            close(d["review_count"], len(ids & p.by_tag[tag]), region)
            close(d["nonnegative_reviews"], len(good), region)
            ls, ns = ratio(len(good), len(local)), ratio(len(national), len(country))
            location = ls/ns if ls is not None and ns else None
            for col, val in (("local_share",ls), ("national_share",ns), ("specialization", location)):
                close(d[col], val, f"{region}/{scope}/{tag}/{col}")
            if location is not None and good:
                ranking.append((-location, -len(good), tag))
        winner = min(ranking)[2] if ranking else ""
        best[region, scope] = winner
        for tag in p.procedures:
            check(int(details[region, scope, tag]["ranked_first"]) == (tag == winner), "Incorrect procedure winner")
    ranks = {}
    for tag in p.procedures:
        ranked = sorted(((-coefficient(len(ids & p.pos), len(ids)), -len(ids)), hid)
                        for (hid, name), ids in p.hosp_tag.items() if name == tag and len(ids) >= 5)
        previous = None
        for i, (values, hid) in enumerate(ranked, 1):
            if values != previous:
                rank = i
            ranks[hid, tag] = (-values[0], rank)
            previous = values
    return best, ranks


def compare_population(m, p, best, ranks):
    family, key = m["family"], m["key"]
    where = f"{family}/{key}"
    if family == "event":
        period = m["period"]
        if m["period_kind"] == "month":
            all_ids = p.by_month.get(period, set())
            check(bool(m["partial_month"]) == (period == max(p.by_month)), f"Partial-month label {where}")
        else:
            check(period == f"{START}..{END}" and not m["partial_month"], where)
            all_ids = set().union(*(ids for month,ids in p.by_month.items() if START[:7] <= month <= END[:7]))
        ids = all_ids & p.event.keys()
        counts = Counter(p.event[i] for i in ids)
        check(all(m[t] == counts[t] for t in EVENTS) and len(all_ids) == m["all_dated_reviews"], where)
        check(len(ids) == m["event_reviews"] == m["review_count"], where)
    elif family == "hospital_procedure":
        hid, tag = m["hospital_id"], m["procedure"]
        universe = p.hosp_tag[hid, tag]
        ids = universe & p.pos
        check(len(universe) == m["scored_reviews"] == m["review_count"] and m["unscored_reviews"] == 0, where)
        close(m["nonnegative_rate"], ratio(len(ids), len(universe)), where)
        lower, rank = ranks[hid, tag]
        close(m["wilson_lower_95"], lower, where)
        check(m["rank"] == rank, where)
    else:
        k = m["region_path"], m["dept_scope"]
        universe = p.by_region[k]
        if family == "region":
            ids = universe
            check(len(ids) == m["review_count"], where)
        elif family == "negative":
            recent = universe & p.recent
            ids = recent - p.pos
            check(START == m["start_date"] and END == m["end_date"], where)
            check(len(recent) == m["scored_reviews"] == m["review_count"] and len(ids) == m["negative_reviews"], where)
            close(m["negative_rate"], ratio(len(ids),len(recent)), where)
        else:
            winner = best[k]
            check(winner == m["procedure"], where)
            ids = universe & p.pos & p.by_tag[winner]
    check(set(m["review_ids"]) == ids and len(ids) == len(m["review_ids"]) == m["input_review_count"], where)
    check(m["source_review_ids_sha256"] == ids_sha(ids), where)
    if family in ("negative","regional_procedure","hospital_procedure"):
        check(m["translated_reviews"] == 0 and m["coverage_complete"] == 1 and ids <= p.original, where)
    else:
        check(len(ids - p.original) == m["translated_reviews"], where)
    return ids


def hospital_sources(p):
    path = HERE / "results/summary_hospital.csv"
    rows = table(path, ["hospital_id"])
    keys = {hid for hid, ids in p.by_hospital.items() if len(ids) >= 2}
    check({hid for hid, in rows} == keys and len(keys) == COUNTS["hospital"], "Published hospital roster")
    for (hid,), r in rows.items():
        check(int(r["input_review_count"]) == len(p.by_hospital[hid]) and
              r["source_review_ids_sha256"] == ids_sha(p.by_hospital[hid]), hid)
    report = json.loads((HERE / "hospital_validation.json").read_text(encoding="utf8"))
    check(report["sha256"] == file_sha(path) and report["verified_extracted_sentences"] > 0, "Stale hospital verification")
    return rows, report


def summary_row(r, m, ids):
    context = m["family"] + "/" + m["key"]
    check(r["source_review_ids_sha256"] == m["source_review_ids_sha256"] and r["status"] == m["status"], context)
    status = r["summary_status"]
    check(status in ("ok", "generation_failure", "no_reviews", "no_eligible_evidence"), context)
    preds = [r[f] for f in MODELS.values()]
    if status == "ok":
        check(all(preds) and not r["generation_failure_reason"], context)
    elif status == "generation_failure":
        check(all(preds[:2]) and not preds[2] and bool(r["generation_failure_reason"]), context)
    else:
        check(not any(preds) and (status == "no_reviews") == (not ids), context)
    for text, col in zip(preds, ("textrank_evidence","textrank_mmr_evidence","kobart_evidence"), strict=True):
        evidence = json.loads(r[col])
        check(len(text.splitlines()) == len(evidence) and all(rid in ids and isinstance(j,int) and j >= 0
                                                              for rid,j in evidence), context)
    if m["family"] == "event":
        check(int(r["encoder_review_count"]) == len(ids), context)
        if ids:
            check(r["encoder_review_ids_sha256"] == ids_sha(ids), context)
            check(int(r["candidate_review_count"]) == len(ids), context)
    return status


def event_spotchecks():
    published = table(HERE/"results/summary_event.csv", ["key"])
    notes = []
    for key, (digest, note) in EVENT_REVIEWED.items():
        row = published[key,]
        check(hashlib.sha256(row["review_kobart_summary"].encode()).hexdigest() == digest,
              f"Event prediction changed after the qualitative check; re-read sources for {key}")
        notes.append({"period":key, "evidence":json.loads(row["kobart_evidence"]), "ai_source_review":note})
    return {"human_reviewed":False, "sample_kind":"희소·다빈도·0건·부분월·최근 6개월 목적 표본", "periods":notes}


def verify_candidates(families=None):
    from group_models import collect

    results = {}
    database = HERE / "checkpoints/group_sentences.sqlite"
    with sqlite3.connect(database.resolve().as_uri()+"?mode=ro", uri=True) as db:
        check(db.execute("SELECT sha FROM stamp").fetchone()[0] == file_sha(HERE/"combined_reviews.csv"),
              "The candidate index belongs to an older corpus")
        for family in (families if families is not None else [f for f in NAMES if f != "hospital"]):
            predictions = table(HERE/"results"/("summary_"+NAMES[family]+".csv"), ["key"])
            groups_checked = spans_checked = 0
            with (HERE/"manifests"/(family+".jsonl")).open(encoding="utf8") as stream:
                for line in stream:
                    m = json.loads(line)
                    r = predictions[m["key"],]
                    where = family+"/"+m["key"]
                    spans, eligible = collect(db,m)
                    pairs = {(s.rid,s.idx) for s in spans}
                    check(len(pairs) == len(spans) == int(r["encoder_candidate_sentences"])
                          == int(r["candidate_sentences"]) and int(r["eligible_source_sentences"]) == eligible, where)
                    ordered = "\n".join(json.dumps([s.rid,s.idx,s.text],ensure_ascii=False,separators=(",",":"))
                                        for s in spans)
                    expected = hashlib.sha256(ordered.encode()).hexdigest()
                    for k in ("candidate_source_sha256","textrank_input_sha256","textrank_mmr_input_sha256","kobart_input_sha256"):
                        check(r[k] == expected, f"Ordered source sentence hash {where}/{k}")
                    ids = {s.rid for s in spans}
                    check(len(ids) == int(r["encoder_review_count"]) == int(r["candidate_review_count"]) and
                          ids_sha(ids) == r["encoder_review_ids_sha256"], f"Encoder review ID population {where}")
                    for k in ("textrank_evidence","textrank_mmr_evidence","kobart_evidence"):
                        check(all(tuple(ref) in pairs for ref in json.loads(r[k])), f"Noncandidate evidence {where}")
                    spans_checked += len(spans)
                    groups_checked += 1
            results[family] = {"groups":groups_checked, "candidate_sentence_occurrences":spans_checked}
            print("Recreated candidate sentence hashes:",family,groups_checked,spans_checked,flush=True)
    return results


def procedure_spotchecks():
    cases = [
        ("4092|가슴","local:a449a2177d0f5598e1842613f909b62d6aed9ba0c9762038815ddcb511db935d:1",2,False,
         "부정적 결과에 대한 걱정만 말한 문장이다. 자연스러운 결과를 실제로 얻었다고 뒷받침하지 않는다."),
        ("4092|가슴","local:a8ced42aa912451c2863767b867a52fcaceb78ec3c386fa98afdf9e94df5f718:1",1,False,
         "원하는 모양과 받은 수술은 언급했으나 이 문장만으로는 시술 뒤 모양에 만족했는지 알 수 없다."),
        ("4092|가슴","local:7c85f9af192073f5d29b70b724a04e8ed55a38f0c6109be8c29a0af99c0afc06:1",0,True,
         "시술을 받은 후 원하는 볼륨감이 나왔다는 작성자 자신의 주관적 호평이다."),
        ("55828|눈","local:03d35f4d3714bdafeef1742556dc7d8a19afaf031fc4e2591310104062b91b8e:1",1,True,
         "원한 모양과 실제 나온 라인을 구분해 언급하고, 결과에 만족한다고 명시했다.")]
    grouped = table(HERE/"results/summary_hospital_procedure.csv", ["key"])
    notes = []
    keys = {k for k,*_ in cases}
    allowed = {}
    with (HERE/"manifests/hospital_procedure.jsonl").open(encoding="utf8") as src:
        for line in src:
            row = json.loads(line)
            if row["key"] in keys:
                allowed[row["key"]] = {rid:{" ".join(s.split()) for s in spans}
                                       for rid,spans in row["eligible_spans"].items()}
    with sqlite3.connect((HERE/"checkpoints/group_sentences.sqlite").resolve().as_uri()+"?mode=ro",uri=True) as db:
        for key,rid,index,describes_outcome,note in cases:
            hid, encoded = db.execute("SELECT hid, spans FROM sources WHERE rid=?", (rid,)).fetchone()
            check(hid == key.split("|")[0], "Procedure spot-check hospital changed")
            _,text,alias,_ = next(row for row in json.loads(encoded) if row[0] == index)
            is_candidate = bool({text,alias} & allowed[key].get(rid,set()))
            check(is_candidate == describes_outcome, f"Known procedure-outcome distinction changed: {key}/{rid}")
            used = [model for model,field in (("TextRank","textrank_evidence"),("TextRank+MMR","textrank_mmr_evidence"),
                                              ("KoBART (수정)","kobart_evidence"))
                    if [rid,index] in json.loads(grouped[key,][field])]
            check(describes_outcome or not used, f"A concern reappeared as an outcome: {key}/{rid}")
            notes.append({"key":key,"review_id":rid,"sentence_index":index,"source_sha256":hashlib.sha256(text.encode()).hexdigest(),
                          "eligible_after_review":is_candidate,
                          "present_in_current_model_evidence":used,"ai_source_review":note})
    return {"human_reviewed":False,"evidence_review":notes,
            "interpretation":"호평 근거에는 원한 시술 결과와 실제 경험을 구별한다. 비부정률에는 중립이 포함되며 객관적 시술 성과로 해석할 수 없다."}


def inputs(p, outputs):
    best, ranks = ranking_inputs(p)
    hospital, report = hospital_sources(p)
    analysis = table(HERE / "aggregates/analysis_populations.csv", ["family"])
    check(set(analysis) == {(f,) for f in NAMES}, "Incorrect population table")
    crosswalk = table(HERE / "aggregates/region_boundary_crosswalk.csv",
                      ["region_path", "region_level", "boundary_year", "sido_code", "sigungu_code"])
    check({k:int(r["review_count"]) for k,r in crosswalk.items()} == p.crosswalk,
          "Region boundary crosswalk differs from the team's 2018 geography")
    samples = {f:{r["key"]:r for r in csv_rows(HERE/"evaluation/samples"/(f+".csv"))} for f in NAMES}
    selected = {("hospital",key):(p.by_hospital[key],hospital[key,]) for key in samples["hospital"]}
    summary = {"hospital":report}
    for f, prefix in NAMES.items():
        a = analysis[f,]
        both = f in ("hospital","region","event")
        check(int(a["translated_reviews"]) == (233 if both else 0) and int(a["korean_reviews"]) == 138809, f)
        check(len(samples[f]) == SAMPLE[f], "Frozen sample roster " + f)
        if f == "hospital":
            continue
        aggregate = table(HERE/"aggregates"/(f+".csv"), ["key"])
        published = table(HERE/"results"/("summary_"+prefix+".csv"),["key"]) if outputs else {}
        statuses = Counter()
        seen = set()
        with (HERE/"manifests"/(f+".jsonl")).open(encoding="utf8") as s:
            for line in s:
                m = json.loads(line)
                k = m["key"]
                check(k not in seen and m["family"] == f, k)
                seen.add(k)
                ids = compare_population(m, p, best, ranks)
                agg = aggregate[k,]
                check(agg == {field: "" if val is None else str(val) for field,val in m.items()
                              if field not in ("eligible_spans", "review_ids")}, f"Aggregate export {f}/{k}")
                row = published.get((k,), {})
                if outputs:
                    check(all(row[field] == value for field,value in agg.items()), f"Summary metadata {f}/{k}")
                    statuses[summary_row(row,m,ids)] += 1
                if k in samples[f]:
                    selected[f,k] = ids, row
                    check(ids_sha(ids) == samples[f][k]["input_ids_sha256"], f"Changed sample {f}/{k}")
        check(len(seen) == len(aggregate) == COUNTS[f], f"Group count {f}")
        if outputs:
            check(len(published) == len(seen), f)
        if f == "event":
            check(seen == set(months(min(p.by_month),max(p.by_month))) | {f"{START}..{END}"}, "Calendar gaps")
        if f == "hospital_procedure":
            check(seen == {h+"|"+t for h,t in ranks}, "Missing ranked hospitals")
        summary[f] = {"groups":len(seen),"statuses":dict(statuses)}
        if f == "event":
            whole = aggregate[f"{START}..{END}",]
            month_rows = [r for r in aggregate.values() if r["period_kind"] == "month"]
            summary[f].update(first_month=min(seen), last_month=max(p.by_month), calendar_months=len(month_rows),
                              months_without_event_reviews=sum(int(r["event_reviews"]) == 0 for r in month_rows),
                              last_month_is_partial=True, event_reviews=len(p.event),
                              translated_event_reviews=len(p.event.keys()-p.original),
                              six_month_event_reviews=int(whole["event_reviews"]))
    return summary, selected


# 배포 검증에 사용할 평가 지표를 확인한다.
def metrics(selected):
    folder = HERE / "evaluation/results"
    refs = table(folder/"reference_summaries.csv", ["family","key"])
    cases = table(folder/"evaluation_by_group.csv", ["family","key","model"])
    overall = table(folder/"evaluation_overall.csv", ["model"])
    types = table(folder/"evaluation_by_type.csv", ["family","model"])
    check(refs.keys() == selected.keys(), "Reference coverage")
    check(len(cases) == len(refs)*len(MODELS) and len(overall) == len(MODELS) and len(types) == len(NAMES)*len(MODELS),
          "Model metrics roster")
    by_type = defaultdict(list)
    for (family, key), (ids,published) in selected.items():
        r = refs[family,key]
        check(ids_sha(ids) == r["input_ids_sha256"] and 0 < int(r["inspected_reviews"]) <= len(ids), f"Reference input {key}")
        for claim in json.loads(r["claims"]):
            evidence = claim.get("review_ids") or claim.get("evidence_review_ids")
            check(evidence and set(evidence) <= ids, f"Reference evidence {family}/{key}")
        for model,col in MODELS.items():
            c = cases[family,key,model]
            check(c["reference_summary"] == r["reference_summary"] and c["model_summary"] == published[col], key)
            check(c["input_ids_sha256"] == ids_sha(ids) and c["audit_status"] != "대기" and c["audit_note"], key)
            check(int(c["generation_empty"]) == (not bool(published[col].strip())), key)
            evidence = json.loads(c["evidence_review_ids"])
            check(evidence and set(evidence) <= ids and all(c[f] in ("0","1") for f in FLAGS), key)
            check(all(0 <= float(c[f]) <= 1 for f in METRICS), key)
            by_type[family,model].append(c)
    for (family,model), rr in by_type.items():
        row = types[family,model]
        check(int(row["audited"]) == int(row["groups"]) == len(rr) == SAMPLE[family], family)
        for k in METRICS: close(row[k], mean(float(r[k]) for r in rr), k)
        for k in FLAGS: close(row[k+"_groups"], sum(int(r[k]) for r in rr), k)
    for model in MODELS:
        row = overall[model,]
        rr = [types[f,model] for f in NAMES]
        check(int(row["sample_groups"]) == sum(SAMPLE.values()) and int(row["types"]) == len(rr), model)
        for k in METRICS: close(row[k], mean(float(r[k]) for r in rr), k)
        for k in FLAGS: close(row[k+"_macro_rate"], mean(int(r[k+"_groups"])/int(r["audited"]) for r in rr), k)
    return {"sample_groups":len(refs),"model_judgments":len(cases),"per_type_model_rows":len(types),
            "overall_model_rows":len(overall)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team-repo", type=Path)
    parser.add_argument("--candidate-python", type=Path)
    parser.add_argument("--stage", choices=("inputs","outputs","candidate-sources","release"), default="release")
    args = parser.parse_args()
    if args.stage == "candidate-sources":
        print(json.dumps(verify_candidates(),ensure_ascii=False), flush=True)
        return
    if not args.team_repo:
        parser.error("--team-repo is required when checking dashboard populations")
    p = Population(args.team_repo)
    summary, selected = inputs(p, outputs=args.stage != "inputs")
    result = {"stage":args.stage, "combined_reviews":len(p.lang), "original_korean":len(p.original),
              "translated":len(p.lang)-len(p.original),"event_total":len(p.event),
              "negative_threshold":.5, "negative_date_range":[START,END],
              "sentiment_file_sha256":file_sha(p.parquet), "results":summary}
    if args.stage == "release":
        result["evaluation"] = metrics(selected)
        result["event_spotchecks"] = event_spotchecks()
        result["procedure_spotchecks"] = procedure_spotchecks()
        if args.candidate_python:
            audited = subprocess.run([str(args.candidate_python), "-X", "utf8", "-Bu", str(Path(__file__).resolve()),
                                      "--stage", "candidate-sources"], capture_output=True, encoding="utf-8")
            if audited.returncode:
                raise RuntimeError(audited.stderr)
            result["common_candidates_recalculated"] = json.loads(audited.stdout.splitlines()[-1])
        else:
            result["common_candidates_recalculated"] = verify_candidates()
        evidence = json.loads((HERE/"results/group_summary_validation.json").read_text(encoding="utf8"))
        for f,v in evidence.items():
            check(v["rows"] == COUNTS[f] and v["verified_model_sentence_refs"], f"Sentence comparison {f}")
        check(set(evidence) == set(NAMES)-{"hospital"}, "Incomplete source sentence audit")
        result["output_sha256"] = {f:file_sha(HERE/"results"/("summary_"+name+".csv")) for f,name in NAMES.items()}
        result["scope"] = "모집단·공개 결과·평가표 전수 자동 대조, 이벤트 6기간 별도 AI 원문 표본 대조, 사람 미검수"
        write_report(HERE/"release_checks.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
