# 한국어 KoBART와 영어 BART를 준비하고 리뷰 근거로 생성형 요약을 만든다.
"""Generate hospital review summaries using pinned review checkpoints."""

import hashlib
import json
import math
import os
import re
import shutil
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path


_KO_PHRASE = re.compile(
    r"(?:굿+|굳+|굿잡|굿이에요|굿입니다|최고(?:예요|에요|입니다|네요)?|"
    r"좋(?:아[요용욤여]|았어요|습니다|네요|음|다|고)|"
    r"친절(?:해[요용여]|했어요|합니다|하십니다|하세요|하셔요|하셨어요|하시고|하고|하네요|하심|함)?|"
    r"만족(?:해[요용]|했어요|합니다|스럽습니다|스러워요|이에요|이요|함)?|"
    r"감사(?:해[요용]|합니다)|추천(?:해요|합니다))"
)
_KO_MODIFIER = re.compile(r"(?:너무|정말|아주|매우|넘|완전|진짜|항상|모두|다들|엄청|최고로)")
_EN_PHRASE = re.compile(
    r"(?:(?:very |really |so |super |quite )*(?:good|great|nice|kind|friendly|"
    r"wonderful|excellent|amazing|awesome|perfect|helpful|satisfied|the best|"
    r"loved it|thank you|thanks|good job))[.! ]*"
)


def brief_praise(texts, language):
    """Require every complete review to be brief and exhaustively matched.

    Numbers, negations, treatments, results, deadlines, specific staff roles,
    logistics and incomplete medical statements are never discarded as praise.
    """
    seen = False
    for raw in texts:
        seen = True
        text = unicodedata.normalize("NFKC", raw).casefold().strip()
        if len(text) > 80 or re.search(r"[😡😢😭🤬👎😠😞😩😕😔😨]", text):
            return False
        if language == "ko":
            letters = "".join(c for c in text if c.isalnum())
            letters = re.sub(r"[ㅋㅎᄏᄒ]+$", "", letters)
            if not _KO_PHRASE.search(letters):
                return False
            rest = _KO_PHRASE.sub("", _KO_MODIFIER.sub("", letters))
            if rest:
                return False
        elif language == "en":
            words = " ".join(re.findall(r"[^\W_]+", text))
            if not words or _EN_PHRASE.fullmatch(words) is None:
                return False
        else:
            raise ValueError(f"Unsupported language {language}")
    return seen


# Shared inference


CACHE = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / ".cache"))) / "reviewed-summary"
PAYLOAD = 1022
DECODE_LIMIT = 80


def digest(values):
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def checkpoint_metadata(lang):
    repo, revision, _ = REVIEW_MODELS[lang]
    return {"id": repo, "revision": revision, "quantization": "int8",
            "weights_sha256": REVIEW_WEIGHTS[lang]}


# 저장된 모델 체크포인트가 대상 언어와 설정에 맞는지 확인한다.
def validate_checkpoint(directory, lang):
    metadata = json.loads((directory / "checkpoint.json").read_text(encoding="utf-8"))
    if metadata != checkpoint_metadata(lang) or not all(
        (directory / name).is_file() for name in ("config.json", "model.bin", "tokenizer.json")
    ):
        raise ValueError(f"Invalid cached checkpoint: {directory}")


class Generator:
    def __init__(self, language, threads, model_spec, recipe):
        import ctranslate2
        from tokenizers import Tokenizer
        self.language = language
        self.model, self.revision, folder = model_spec
        self.recipe = recipe
        directory = CACHE / folder
        validate_checkpoint(directory, language)
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.translator = ctranslate2.Translator(
            str(directory), device="cpu", compute_type="int8", inter_threads=1, intra_threads=threads
        )
        self.separator = self.encode("\n")
        self.empty_retries = set()
        if language == "ko":
            from kiwipiepy import Kiwi
            self.kiwi = Kiwi(num_workers=1)

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).tokens

    def units(self, texts):
        for text in texts:
            tokens = self.encode(text)
            if not tokens:
                raise ValueError("A nonempty review produced no encoder tokens")
            if len(tokens) <= PAYLOAD:
                yield tokens
                continue
            # A single review can exceed the context. Prefer complete sentences;
            # only a sentence exceeding the entire window is split into token windows.
            # Preserve the same encoder units as the original, pinned recipe.
            for sentence in re.split(r"(?<=[.!?。！？])(?:[\s\u200b]+|(?=[가-힣A-Z]))|\n+", text):
                tokens = self.encode(sentence)
                for i in range(0, len(tokens), PAYLOAD):
                    yield tokens[i:i + PAYLOAD]

    def pack(self, texts):
        chunks = []
        current = []
        for unit in self.units(texts):
            if current and len(current) + len(self.separator) + len(unit) > PAYLOAD:
                chunks.append(current)
                current = []
            if current:
                current.extend(self.separator)
            current.extend(unit)
        if current:
            chunks.append(current)
        if not chunks:
            raise ValueError("No encoder tokens")
        return chunks

    def translate(self, chunks):
        inputs = [["<s>", *chunk, "</s>"] for chunk in chunks]
        outputs = self.translator.translate_batch(
            inputs, beam_size=1, target_prefix=[["<s>"]] * len(inputs) if self.language == "en" else None,
            max_input_length=1024, max_decoding_length=DECODE_LIMIT, min_decoding_length=2,
            no_repeat_ngram_size=3, disable_unk=True, max_batch_size=1600, batch_type="tokens",
        )
        texts = []
        for source, output in zip(inputs, outputs, strict=True):
            ids = [self.tokenizer.token_to_id(token) for token in output.hypotheses[0]]
            text = self.tokenizer.decode(ids, skip_special_tokens=True).strip()
            if not text:
                # A terse input occasionally predicts only BOS/whitespace/EOS.
                # Re-run this very window with a beam and a minimum length.
                self.empty_retries.add(digest(source[1:-1]))
                specials = [t.content for t in self.tokenizer.get_added_tokens_decoder().values() if t.special]
                forbidden = [s for s in specials if s != "</s>"]
                if self.tokenizer.token_to_id("▁") is not None:
                    forbidden.append("▁")
                retry = self.translator.translate_batch(
                    [source], beam_size=3, min_decoding_length=8, max_decoding_length=DECODE_LIMIT,
                    no_repeat_ngram_size=3, disable_unk=True, suppress_sequences=[[s] for s in forbidden],
                )[0]
                ids = [self.tokenizer.token_to_id(token) for token in retry.hypotheses[0]]
                text = self.tokenizer.decode(ids, skip_special_tokens=True).strip()
                if not text:
                    raise ValueError("Empty output after constrained model retry")
            texts.append(text)
        return texts

    def format_output(self, generated, source_texts):
        # Newlines generated from the review separators can occur mid-clause.
        # Only change whitespace during display; never introduce source claims.
        text = " ".join(generated.split())
        limit = 1 if brief_praise(source_texts, self.language) else 2
        if self.language == "ko":
            sentences = [s.text for s in self.kiwi.split_into_sents(text)][:limit]
        else:
            sentences = english_sentences(text)[:limit]
        if not sentences:
            raise ValueError("No renderable model output")
        return "\n".join(sentences)

    def generate(self, batch):
        texts = [[text for _, text in rows] for _, rows in batch]
        chunk_lists = [self.pack(group) for group in texts]
        first_counts = [len(chunks) for chunks in chunk_lists]
        input_tokens = [sum(len(ch) for ch in chunks) for chunks in chunk_lists]
        call_counts = list(first_counts)
        encoded = [chunk for chunks in chunk_lists for chunk in chunks]
        decoded = iter(self.translate(encoded))
        grouped = [[next(decoded) for _ in chunks] for chunks in chunk_lists]
        for i, partials in enumerate(grouped):
            retry_count = sum(digest(c) in self.empty_retries for c in chunk_lists[i])
            while len(partials) > 1:
                next_chunks = self.pack(partials)
                if len(next_chunks) >= len(partials):
                    raise ValueError("Non-contracting hierarchical summarization")
                partials = self.translate(next_chunks)
                retry_count += sum(digest(c) in self.empty_retries for c in next_chunks)
                call_counts[i] += len(next_chunks)
            hid, rows = batch[i]
            yield {
                "hospital_id": hid, "summary": self.format_output(partials[0], texts[i]),
                "raw_decoded": partials[0],
                "input_review_count": len(rows), "covered_review_count": len(rows),
                "source_review_ids_sha256": digest([rid for rid, _ in rows]),
                "source_content_sha256": digest([json.dumps(r, ensure_ascii=False) for r in rows]),
                "input_chunk_count": first_counts[i], "model_call_count": call_counts[i],
                "empty_decode_retries": retry_count,
                "encoder_payload_tokens": input_tokens[i], "model": self.model,
                "model_revision": self.revision, "recipe": self.recipe, "precision": "int8",
            }


def english_sentences(text):
    # Protect internal periods without changing their characters. The small
    # English corpus includes e.g. D.Answer, Dr. Kim, decimals and web links.
    protected = set()
    patterns = (
        r"\b(?:Dr|Mr|Mrs|Ms|Prof|St|Sr|Jr|vs)\.(?=\s+\S)",
        r"\b[A-Z]\.(?=[A-Z])",
        r"(?<=\d)\.(?=\d)",
        r"\b(?:[A-Za-z]\.){2,}",
        r"(?i)(?:https?://|www\.)\S+|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|\b[\w.-]+\.(?:com|net|org|edu|kr|co\.uk)\b",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            span = match.group()
            if "://" in span or span.startswith("www."):
                span = span.rstrip(".,!?;:)'\"]")
            protected.update(match.start() + j for j, char in enumerate(span) if char == ".")
    sentences = []
    start = 0
    for match in re.finditer(r"""[.!?]+(?:['"’”»\)\]]+)?""", text):
        if match.start() in protected:
            continue
        end = match.end()
        piece = text[start:end].strip()
        if piece:
            sentences.append(piece)
        start = end
    if text[start:].strip():
        sentences.append(text[start:].strip())
    return sentences


REVIEW_MODELS = {
    "ko": ("dnrso/koBART_Sum_Review_finetuning", "9e4d718867a56d1b7fbe2d7d441a343b4e06ae72", "review-ko-int8"),
    "en": ("mabrouk/amazon-review-summarizer-bart", "3c299ad0ff9ed17aaff25666a469749f4fea9878", "review-en-int8"),
}
REVIEW_WEIGHTS = {
    "ko": "3579c839462f79f883bcc932ab8fc140fbaac45c19ae22b8fcd32b2756fa4841",
    "en": "87ba79fe0c5506fda83f041e8c456e7f62d858d962306139ab05e2e5dd19dc68",
}
REVIEW_RECIPE = "review-bart-int8-greedy80-1022-v1"

def prepare_review_models(lang):
    import ctranslate2
    from huggingface_hub import snapshot_download
    repo, revision, folder = REVIEW_MODELS[lang]
    target = CACHE / folder
    if (target / "checkpoint.json").is_file():
        validate_checkpoint(target, lang)
        return
    source = CACHE / f"review-{lang}-source"
    if not (source / "pytorch_model.bin").exists():
        snapshot_download(repo, revision=revision, local_dir=source, allow_patterns=[
            "config.json", "tokenizer*.json", "special_tokens_map.json", "merges.txt",
            "vocab.json", "pytorch_model.bin"])
    with (source / "pytorch_model.bin").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != REVIEW_WEIGHTS[lang]:
            raise ValueError(f"Incorrect weights: {source}")
    converter = ctranslate2.converters.TransformersConverter(str(source), low_cpu_mem_usage=True)
    stage = target.with_name(target.name + ".building")
    converter.convert(str(stage), quantization="int8", force=True)
    shutil.copy2(source / "tokenizer.json", stage / "tokenizer.json")
    (stage / "checkpoint.json").write_text(json.dumps(checkpoint_metadata(lang)), encoding="utf-8")
    validate_checkpoint(stage, lang)
    stage.rename(target)


FOCUS_SETTINGS = "aspect-beam4x4-minlen-v1"
ASPECTS = {
    "staff": (r"친절|불친절|응대|데스크|직원|간호사|말투|배려", r"staff|friendly|\bkind(?:ness|ly)?\b|welcome|polite|rude|reception|caring|nurse"),
    "explanation": (r"설명|상담|질문|진단|소통|충분히|과잉진료|꼼꼼", r"explain|consult|question|transparent|honest|recommend|comfort|english|language|thorough|diagnos"),
    "wait": (r"대기|기다리|기다렸|밀려|빠르|신속|지체", r"wait|took .*minutes?|fast|quick|prompt|delay"),
    "booking": (r"예약|당일\s*가능|접수|주말", r"book|appoint|schedule|same.day|walk.in|reschedul"),
    "cost": (r"가격|비용|진료비|약값|영수증|결제|비싸|저렴|할인|가성비", r"price|cost|receipt|charged|afford|expens|bill|upsell|additional services|pay"),
    "treatment": (r"수술|시술|레이저|제모|보톡스|필러|리프팅|절개|봉합|압출|토닝", r"treatment|procedure|laser|hair removal|surg|botox|tattoo|juvelook|booster|lift"),
    "outcome": (r"효과|결과|자연스럽|회복|호전|부작용|재발|악화|개선|붓기|붓|통증|아팠|아프", r"result|effect|improv|recur|flare|worse|recover|healing|pain|swell|glow|referred"),
    "facility": (r"시설|깔끔|청결|주차|쾌적|인테리어|화장실", r"facility|clean|modern|resort|parking|luxurious|spotless|atmosphere|relax|area"),
    "followup": (r"사후관리|후속|재방문|다시\s*방문|재수술|경과|케어|꾸준|년째", r"follow.up|return|coming (?:here|back)|been .*years|revisit|second time|continued|regular"),
}
ISSUE = (
    r"불친절|아쉬웠|아쉬워|아쉽|불만|실망|비싸|과잉|대기.*(?:길|오래)|오래.*기다|무성의|취소|권유|"
    r"재발|악화|부작용.{0,7}(?:생겼|겪)|불편(?:했|하였)|(?:효과|설명).{0,7}(?:없|부족)",
    r"\brude\b|recurr?ed|very (?:long|expensive)|concern|inconsisten|unexpected|overcharg|"
    r"refused|disappoint|painful|(?:did not|didn.t|refused to) (?:help|explain|give|receive)|\bhowever\b|tertiary",
)
REPLY = (
    r"안녕하세요.{0,35}(?:의원|병원|클리닉)(?:입니다|입니다만)|리뷰에\s*대한\s*답변",
    r"this is the clinic.s response|we would like to reiterate|hello, this is .{0,40}(?:clinic|branch)",
)
STOP_KO = set("있 없 되 하 것 같 수 저 이 그 너무 진짜 정말 좋 잘 말 사람 감사 방문 병원 받".split())
STOP_EN = set("i me my we us our you your they them the a an this that it here and in of to with so very really great good nice best had was were have be is are for from ".split())


@dataclass
class Focus:
    name: str
    source: list = field(default_factory=list)


# 선택한 리뷰 근거에 맞춰 생성형 요약을 구성한다.
class FocusDecoder(Generator):
    def __init__(self, language, threads, tokenizer):
        super().__init__(language, threads, REVIEW_MODELS[language], FOCUS_SETTINGS)
        index = ("ko", "en").index(language)
        self.markers = {name: re.compile(pair[index], re.I) for name, pair in ASPECTS.items()}
        self.issue = re.compile(ISSUE[index], re.I)
        self.reply = re.compile(REPLY[index], re.I)
        self.metric_tokens = tokenizer
        self.stop = STOP_KO if language == "ko" else set(tokenizer.tokenize(" ".join(sorted(STOP_EN))))

    def sentences(self, value):
        text = " ".join(value.split())
        if self.language == "ko":
            return [s.text for s in self.kiwi.split_into_sents(text)]
        return english_sentences(text)

    def words(self, text):
        if self.language == "ko":
            return {t.form.casefold() for t in self.kiwi.tokenize(text)
                    if t.tag.startswith(("N", "V", "SL", "SN")) and t.form not in self.stop}
        return set(self.metric_tokens.tokenize(text)) - self.stop

    def aspects(self, text):
        return {name for name, matcher in self.markers.items() if matcher.search(text)}

    def focuses(self, rows):
        buckets = defaultdict(list)
        passages = []
        skipped_replies = []
        seen = set()
        for rid, body in rows:
            if self.reply.search(body):
                skipped_replies.append(rid)
                continue
            for sentence in self.sentences(body):
                tokens = self.words(sentence)
                if not tokens or not any(c.isalpha() for c in sentence):
                    continue
                normalized = re.sub(r"[^\w]+", "", sentence.casefold())
                if normalized in seen:
                    continue
                seen.add(normalized)
                passage = (rid, sentence, tokens)
                passages.append(passage)
                for name in sorted(self.aspects(sentence)):
                    buckets[name].append(passage)
                if len(tokens) >= 2 and self.issue.search(sentence):
                    buckets["specific_issue"].append(passage)
        if not passages:
            raise ValueError("No interpretable source sentences")
        eligible = sorted(
            (k for k in buckets if k != "specific_issue"),
            key=lambda k: (-len({r for r, _, _ in buckets[k]}), -len(buckets[k]), list(ASPECTS).index(k)),
        )
        if "specific_issue" in buckets:
            eligible = eligible[:3] + ["specific_issue"]
        else:
            eligible = eligible[:4]
        focuses = [Focus(k, buckets[k]) for k in eligible]
        if len(focuses) < 2:
            focuses.extend(Focus(f"source_{index + 1}", [p]) for index, p in enumerate(passages[:4]))
        return focuses, skipped_replies

    def prompts(self, focuses):
        chunks, support = [], []
        for focus in focuses:
            entries, words, size, seen = [], [], 0, set()
            for rid, span, t in focus.source:
                tokens = self.encode(span)
                if len(tokens) > 330 or rid in seen:
                    continue
                if size + len(tokens) + len(self.separator) > 420 or len(entries) == 5:
                    break
                if words:
                    words += self.separator
                words += tokens
                size = len(words)
                seen.add(rid)
                entries.append((rid, span, t))
            if words:
                chunks.append(["<s>", *words, "</s>"])
                support.append((focus.name, entries))
        return chunks, support

    def alternatives(self, chunks, support, anchored=False):
        candidates = []
        for cutoff, indices in self._length_groups(chunks).items():
            prefix = None
            if self.language == "en":
                prefix = [["<s>", *chunks[i][1:4]] if anchored else ["<s>"] for i in indices]
            decoded = self.translator.translate_batch(
                [chunks[i] for i in indices], beam_size=4, num_hypotheses=4, return_scores=True,
                min_decoding_length=min(18, cutoff + 4) if anchored else cutoff, max_decoding_length=58,
                target_prefix=prefix,
                no_repeat_ngram_size=3, disable_unk=True, max_input_length=1024,
                max_batch_size=1000, batch_type="tokens",
            )
            for i, result in zip(indices, decoded, strict=True):
                name, sources = support[i]
                for hypothesis in result.hypotheses:
                    rendered = self.tokenizer.decode(
                        [self.tokenizer.token_to_id(t) for t in hypothesis], skip_special_tokens=True)
                    for sentence in self.sentences(rendered):
                        cand = self.candidate(name, sentence, sources)
                        if cand is not None:
                            candidates.append(cand)
        return candidates

    def _length_groups(self, chunks):
        groups = defaultdict(list)
        for i, chunk in enumerate(chunks):
            # Keep the minimum proportionate to the source window for short specific reviews.
            groups[min(12, max(4, (len(chunk) - 2) // 3))].append(i)
        return groups

    def candidate(self, focus, sentence, sources):
        words = self.words(sentence)
        if len(words) < 2 or brief_praise([sentence], self.language):
            return None
        if self.language == "en" and (re.search(r"\.\s*\.\s*\.$|…$|look(?:s|ed)? like .+\blol\b", sentence, re.I)
                                     or re.fullmatch(r"(?:highly |strongly |definitely )?recommend[.! ]*", sentence, re.I)):
            return None
        overlaps = [len(words & s[2]) / len(words) for s in sources]
        best = max(range(len(sources)), key=lambda i: overlaps[i])
        if overlaps[best] < 0.36:
            return None
        rid, span, source_terms = sources[best]
        precision = overlaps[best]
        # Leave labels tied to the evidence for later human/AI verification; this
        # lexical score only ranks candidates and has no claim of factual entailment.
        tags = self.aspects(sentence)
        supported = focus in tags if focus in self.markers else bool(self.issue.search(sentence))
        quality = 1.6 * precision + 0.35 * len(words & source_terms) / math.sqrt(len(words) * len(source_terms))
        quality += 0.22 * supported + 0.04 * min(len(words), 14)
        if sentence[-1:] not in ".?!。？！":
            quality -= 0.23
        if self.language == "en":
            if (re.search(r"\b(?:a|an|the|high|of|to|and|for|with|because)[\s.?!]*$", sentence, re.I)
                or (re.match(r"^(?:from|despite|because|although|when|after)\b", sentence, re.I)
                    and "," not in sentence)
                or re.match(r"^(?:highly|strongly) recommend\b", sentence, re.I)):
                return None
            if not re.search(r"\b(?:is|are|was|were|had|have|has|did|felt|made|took|went|came|said|got|can|helped|liked|works|explained|treated|waited|visited|loved|offered|received)\b", sentence, re.I):
                quality -= 0.18
        return (focus, sentence, words, tags, round(quality, 9), rid, span)

    def pick_pair(self, candidates):
        options = []
        for a in candidates:
            for b in candidates:
                if a[0] == b[0] or a[1].casefold().strip(".!? ") == b[1].casefold().strip(".!? "):
                    continue
                overlap = len(a[2] & b[2]) / min(len(a[2]), len(b[2]))
                new = len(b[2] - a[2])
                if overlap >= 0.63 or new < 2 or len(a[2] - b[2]) < 2:
                    continue
                if a[6] == b[6] and (not a[3] or not b[3] or a[3] == b[3]):
                    continue
                issue = (a[0] == "specific_issue") + (b[0] == "specific_issue")
                diversity = 0.48 if self.language == "en" else 0.20
                score = a[4] + b[4] - 0.40 * overlap + diversity * (a[5] != b[5]) + 0.18 * issue
                score += 0.22 * bool(a[3] - b[3] and b[3] - a[3])
                options.append((round(score, 9), a, b))
        if not options:
            return [] if not candidates else [max(candidates, key=lambda c: c[4])]
        _, a, b = max(options, key=lambda pair: pair[0])
        return [b, a] if a[0] == "specific_issue" else [a, b]

    def focused_summary(self, hid, rows):
        texts = [text for _, text in rows]
        if brief_praise(texts, self.language):
            record = next(self.generate([(hid, rows)]))
            return record["summary"], True, [], [], 0, 0
        focuses, removed = self.focuses(rows)
        chunks, support = self.prompts(focuses)
        candidates = self.alternatives(chunks, support)
        pair = self.pick_pair(candidates)
        if self.language == "en":
            # Single-span decoding can preserve detail where a combined window
            # produces only a short recommendation or a sentence fragment.
            extra = []
            seen = set()
            for focus in focuses:
                picked = 0
                for item in focus.source:
                    key = item[:2]
                    if key in seen:
                        continue
                    extra.append(Focus(f"{focus.name}_span_{picked}", [item]))
                    seen.add(key)
                    picked += 1
                    if picked == 3:
                        break
            more_chunks, more_support = self.prompts(extra)
            candidates.extend(self.alternatives(more_chunks, more_support, anchored=True))
            pair = self.pick_pair(candidates)
            chunks.extend(more_chunks)
        if len(pair) < 2:
            # Narrow to individual source spans to recover particularly terse generations.
            extra = [Focus(f"{k}_detail_{i}", [unit]) for k, units in support for i, unit in enumerate(units[:2])]
            more_chunks, more_support = self.prompts(extra)
            candidates.extend(self.alternatives(more_chunks, more_support))
            pair = self.pick_pair(candidates)
            chunks.extend(more_chunks)
        if not pair:
            raise ValueError(f"No grounded candidate for {self.language}/{hid}")
        evidence = [{"focus": x[0], "review_id": x[5], "source_sentence": x[6]} for x in pair]
        return "\n".join(x[1] for x in pair), False, evidence, removed, len(chunks), len(candidates)


class ShortEvidenceDecoder(FocusDecoder):
    """Recover empty outcomes by allowing a model sentence that closely matches a terse source."""

    def candidate(self, focus, sentence, sources):
        standard = super().candidate(focus, sentence, sources)
        if standard:
            return standard
        words = self.words(sentence)
        compact = "".join(c for c in sentence if c.isalnum())
        if len(compact) < 2:
            return None
        for rid, original, _ in sources:
            if compact == "".join(c for c in original if c.isalnum()):
                return (focus, sentence, words or {compact}, self.aspects(sentence), 1.5, rid, original)
        return None

    def focused_summary(self, hid, rows):
        focuses, seen, skipped = [], set(), []
        for rid, body in rows:
            if self.reply.search(body):
                skipped.append(rid)
                continue
            for text in self.sentences(body):
                key = re.sub(r"[\W_]+", "", text)
                if len(key) >= 2 and key not in seen:
                    seen.add(key)
                    focus = Focus(f"short_source_{len(focuses)+1}", [(rid, text, self.words(text))])
                    focuses.append(focus)
            if len(focuses) >= 16:
                break
        chunks, support = self.prompts(focuses[:16])
        candidates = self.alternatives(chunks, support)
        pair = self.pick_pair(candidates)
        if not pair:
            raise ValueError(f"No supported model sentence after short-input retry: ko/{hid}")
        evidence = [{"focus": x[0], "review_id": x[5], "source_sentence": x[6]} for x in pair]
        return "\n".join(x[1] for x in pair), False, evidence, skipped, len(chunks), len(candidates)
