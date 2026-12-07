# 병원 리뷰에서 TextRank와 TextRank+MMR로 대표 문장을 추출한다.
"""Extract TextRank and TextRank + MMR summaries from preprocessed reviews."""

import csv
import hashlib
import json
import math
import unicodedata
from collections import Counter, defaultdict

import numpy as np
import regex

from generate import brief_praise

csv.field_size_limit(128 * 1024 * 1024)


# English text token rules from the existing English preprocessing pipeline.
LETTER = regex.compile(r"\p{L}")
NEGATIONS = {"no", "not", "nor", "never"}


def clean_tokens(doc):
    words = []
    for token in doc:
        lemma = token.lemma_.strip().lower() or token.lower_
        if lemma in ("n't", "n’t"):
            lemma = "not"
        if lemma in NEGATIONS or (not token.is_space and not token.is_punct and not token.is_stop and LETTER.search(lemma)):
            words.append(lemma)
    return " ".join(words)


def source_hash(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def byte_lines(handle):
    for raw_line in handle:
        yield raw_line.decode("utf-8")


# 병원별 리뷰의 파일 위치를 인덱싱해 필요한 원문을 찾아 읽는다.
def index_groups(path, lang):
    # The byte offsets also work for quoted CSV fields that span multiple lines.
    groups = defaultdict(list)
    with path.open("rb") as handle:
        header = handle.readline().decode("utf-8-sig")
        names = next(csv.reader([header], strict=True))
        reader = csv.reader(byte_lines(handle), strict=True)
        hid, rid = (names.index(c) for c in ("hospital_id", "review_id"))
        kind = names.index("text_kind") if lang == "ko" else None
        while True:
            offset = handle.tell()
            row = next(reader, None)
            if row is None:
                break
            if len(row) != len(names):
                raise ValueError(f"Unexpected input width near byte {offset}")
            if kind is None or row[kind] == "ko_text":
                groups[row[hid]].append((row[rid], offset))
    return names, {hid: sorted(items) for hid, items in groups.items() if len(items) >= 2}


def canonical(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def sentence_rows(row, lang, nlp, clean_tokens):
    if lang == "ko":
        sentences = json.loads(row["morphs_by_sentence"])
        tokens = json.loads(row["content_tokens_by_sentence"])
        if len(sentences) != len(tokens):
            raise ValueError(f"Mismatched sentence/token arrays for {row['review_id']}")
        yield from ((s["text"], words) for s, words in zip(sentences, tokens))
    else:
        for sent in nlp(row["text_model"]).sents:
            # Preserve the original span for extraction. Suppress privacy placeholders
            # only when computing similarity, as in the English preprocessing pipeline.
            words = clean_tokens(sent).split()
            yield sent.text, [w for w in words if w != "pii"]


def centrality(bags):
    """Weighted PageRank over non-diagonal cosine similarities, without a dense graph."""
    n = len(bags)
    term_index = {}
    rows, cols, weights = [], [], []
    for pos, words in enumerate(bags):
        counts = Counter(words)
        length = math.sqrt(sum(v * v for v in counts.values()))
        for token, count in counts.items():
            rows.append(pos)
            cols.append(term_index.setdefault(token, len(term_index)))
            weights.append(count / length)
    if not rows:
        return np.full(n, 1.0 / n)
    si = np.asarray(rows, dtype=np.intp)
    ti = np.asarray(cols, dtype=np.intp)
    values = np.asarray(weights)
    diagonal = np.bincount(si, weights=values * values, minlength=n)

    def multiply(vector):
        through_terms = np.bincount(ti, weights=values * vector[si])
        projected = np.bincount(si, weights=values * through_terms[ti], minlength=n)
        return np.maximum(projected - diagonal * vector, 0)

    degree = multiply(np.ones(n))
    connected = degree > 1e-12
    rank = np.full(n, 1.0 / n)
    for _ in range(200):
        contribution = np.divide(rank, degree, out=np.zeros(n), where=connected)
        updated = (1 - 0.85) / n + 0.85 * (multiply(contribution) + rank[~connected].sum() / n)
        if np.abs(updated - rank).sum() <= 1e-10:
            return updated
        rank = updated
    return rank


def read_bundle(hid, items, handle, names, lang, nlp, clean_tokens):
    candidates = []
    full_reviews = []
    metadata = {}
    for rid, offset in items:
        handle.seek(offset)
        row = dict(zip(names, next(csv.reader(byte_lines(handle), strict=True)), strict=True))
        if (row["hospital_id"], row["review_id"]) != (hid, rid):
            raise ValueError(f"Incorrect CSV offset at {hid}/{rid}")
        metadata = {k: row[k] for k in ("hospital_name", "department")}
        text = row["review_text" if lang == "ko" else "text_model"]
        full_reviews.append((rid, text.strip()))
        for sentence_no, (text, words) in enumerate(sentence_rows(row, lang, nlp, clean_tokens)):
            display = " ".join(text.split())
            if display and canonical(display):
                candidates.append((rid, sentence_no, display, words))
    if not candidates:
        raise ValueError(f"No text sentence available for hospital {hid}")
    return candidates, full_reviews, metadata


def select_textrank(hid, items, candidates, full_reviews, lang):
    scores = centrality([c[3] for c in candidates])
    keys = [canonical(c[2]) for c in candidates]
    one_sentence = brief_praise(full_reviews, lang)
    selected, used = [], set()
    for pos in sorted(range(len(candidates)), key=lambda i: (-round(float(scores[i]), 13), i)):
        if keys[pos] not in used:
            selected.append(pos)
            used.add(keys[pos])
        if len(selected) == (1 if one_sentence else 2):
            break
    selected.sort()
    return {
        "hospital_id": hid, "model": "TextRank", "input_review_count": len(items),
        "source_review_ids_sha256": source_hash(rid for rid, _ in items),
        "summary": "\n".join(candidates[i][2] for i in selected),
        "sentence_review_ids": [candidates[i][0] for i in selected],
        "sentence_indices": [candidates[i][1] for i in selected],
        "candidate_sentence_count": len(candidates),
    }


def feature_matrix(bags):
    vocab = {}
    counts = [Counter(words) for words in bags]
    for row in counts:
        for word in row:
            vocab.setdefault(word, len(vocab))
    matrix = np.zeros((len(bags), len(vocab)), dtype=np.float64)
    for i, row in enumerate(counts):
        for word, freq in row.items():
            matrix[i, vocab[word]] = freq
    return matrix

def normalized(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)

def pick(scores, keys, used=()):
    excluded = {keys[i] for i in used}
    return next((int(i) for i in np.argsort(-np.round(scores, 12), kind="stable") if keys[i] not in excluded), None)

# 문장 대표성과 이미 뽑은 문장과의 중복을 고려해 요약을 구성한다.
def summarize(candidates, generic, baseline):
    keys = [canonical(c[2]) for c in candidates]
    bags = [c[3] for c in candidates]
    matrix = feature_matrix(bags)
    positions = {(c[0],c[1]): i for i,c in enumerate(candidates)}
    tr = [positions[k] for k in zip(baseline["sentence_review_ids"], baseline["sentence_indices"], strict=True)]
    def pack(indices):
        return {"summary":"\n".join(candidates[i][2] for i in indices),
                "evidence":[[candidates[i][0],candidates[i][1]] for i in indices]}
    if pack(tr)["summary"] != baseline["summary"]:
        raise ValueError("Stale TextRank source sentences")
    limit = 1 if generic else 2
    if not tr or len(tr) > limit:
        raise ValueError("TextRank violates sentence limit")
    mmr = [tr[0]]  # Match the first displayed baseline sentence.
    if limit == 2 and len(candidates)>1:
        rel = centrality(bags)
        span = np.ptp(rel)
        rel = (rel - rel.min()) / span if span > 1e-12 else np.zeros_like(rel)
        unit = normalized(matrix)
        sim = np.clip(unit @ unit[mmr[0]], 0, 1)
        second = pick(0.7*rel - 0.3*sim, keys, mmr)
        if second is not None:
            mmr.append(second)
    return {"TextRank": pack(tr), "TextRank+MMR": pack(mmr)}
