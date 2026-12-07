# 공개 병원 목록과 리뷰를 수집하고 CSV로 저장한다.
"""Collect the displayed Reviewed plastic surgery and dermatology reviews into raw.csv."""

import argparse
import codecs
import csv
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser


ORIGIN = "https://reviewed.co.kr"
DEPARTMENTS = {
    '성형외과': ('plastic', f'{ORIGIN}/ko/search/result?treatment=1'),
    '피부과': ('dermatology', f'{ORIGIN}/ko/search/result?treatment=2'),
}
PROFILE = 'reviewed-cosmetic-original-v1'
KST = timezone(timedelta(hours=9))
NULL = "NULL"
RAW_LANGUAGES = frozenset(('ko', 'en', 'ja', 'zh', 'other', 'emoji', 'unknown'))
MAX_REVIEWS = 40
MIN_ACTION_INTERVAL = 3.0
FIELDS = (
    "review_id", "review_text", "review_ai_score", "review_date", "review_language",
    "hospital_id", "hospital_name", "department", "address",
    "event_mentioned", "event_type", "collected_at",
)
EVENT_TYPES = {'할인', '프로모션', '기타'}
EVENT_PATTERNS = (
    ('할인', r'할인|쿠폰|특가|페이백|\bdiscount\b|割引|折扣'),
    ('프로모션', r'프로모션|오픈\s*(?:행사|이벤트)|(?:리뷰|후기|영수증|개원|증정)\s*이벤트|'
                 r'첫\s*방문\s*이벤트|증정\s*행사|리뷰.{0,12}사은품|사은품.{0,12}리뷰|\bpromotion\b'),
    ('기타', r'이벤트|경품\s*행사|기념\s*행사|(?:리뉴얼|재개원)\s*(?:행사|기념)'),
)
HOSPITAL_LINKS = 'a:has(.search-hospital-text):visible'
ROW_SELECTOR = '.detail-reviews .detail-review-row:visible'
LIST_MORE = 'button.search-more:visible'
LOG = logging.getLogger("reviewed")


class CollectionError(Exception):
    """A visible state or stored file could not be verified."""


class AccessStop(CollectionError):
    """An access or server limit applies to the whole collection."""


def now():
    return datetime.now(KST).isoformat(timespec="seconds")


def normalized(value):
    return " ".join(unicodedata.normalize("NFC", value or "").split())


def count_from(text):
    match = re.search(r"\d[\d,]*", text or "")
    return int(match[0].replace(",", "")) if match else None


def review_date(display, machine):
    if machine and re.fullmatch(r"\d{4}-\d{2}-\d{2}", machine):
        try:
            return date.fromisoformat(machine).isoformat()
        except ValueError:
            pass
    exact = re.fullmatch(r"(\d{4})[.\-/년]\s*(\d{1,2})[.\-/월]\s*(\d{1,2})[.일]?", display or "")
    if exact:
        try:
            return date(*(int(x) for x in exact.groups())).isoformat()
        except ValueError:
            pass
    return display or NULL


def language(text):
    if not text:
        return "unknown"
    groups = Counter()
    for char in text:
        if not char.isalpha():
            continue
        name = unicodedata.name(char, "")
        if name.startswith("HANGUL"):
            groups["ko"] += 1
        elif name.startswith(("HIRAGANA", "KATAKANA")):
            groups["ja"] += 1
        elif name.startswith(("CJK UNIFIED", "CJK COMPATIBILITY")):
            groups["zh"] += 1
        elif name.startswith('LATIN'):
            groups['en' if char.isascii() else 'other'] += 1
        else:
            groups['other'] += 1
    if groups['ja']:
        groups['ja'] += groups.pop('zh', 0)
    return groups.most_common(1)[0][0] if groups.total() else 'unknown'


EMAIL_ADDRESS = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![A-Za-z0-9-])",
    re.ASCII | re.IGNORECASE,
)
IDENTIFIERS = re.compile(
    r"https?://\S+|\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b|(?<!\w)@[A-Za-z0-9_.-]+|"
    r"(?<!\d)\d{6}[-– ]?[1-8]\d{6}(?!\d)|"
    r"(?<!\d)(?:\+?82[ .-]?(?:\(0\))?[ .-]?(?:\(\d{1,2}\)|\d{1,2})|\(?0\d{1,2}\)?)[ .-]?\d{3,4}[ .-]?\d{4}(?!\d)|"
    r"(?:연락처|전화번호)\s*[:：=]\s*[+\d(][\d() .-]*\d|"
    r"(?:이름|성명|환자번호|차트번호|예약번호|연락처|전화번호|카카오톡\s*ID|계정|생년월일|집\s*주소)\s*[:：=]\s*[^,;\n]+|"
    r"[가-힣0-9]+(?:로|길)\s+\d+(?:[-–]\d+)?(?:\s+\d+호)?|"
    r"\d{1,4}동\s*\d{1,4}호|\d{1,3}\s*(?:세|살)(?=\s|[,.]|$)|"
    r"\d{2,4}\s*(?:년|[./-])\s*\d{1,2}\s*(?:월|[./-])\s*\d{1,2}\s*일?|"
    r"(?<![가-힣])(?P<before_title>[가-힣]{2,4})\s*(?=의사|교수(?:님)?|원장(?:님)?|선생님|간호사(?:님)?|씨\b|님께)|"
    r"\b(?:Dr\.?|Mr\.?|Ms\.?|Mrs\.?)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?",
    re.IGNORECASE,
)

GENERIC_BEFORE_TITLE = re.compile(
    r"(?:처방|복용|복통|진료|수술|상담|검사|담당|재방문|의사|간호사|원장|교수|치료)(?:은|는|이|가|을|를|도|만|한)?"
)


def redact(text):
    # Medical vocabulary belongs to the review, including in sentences with identifiers.
    def replacement(match):
        if match.group('before_title') and GENERIC_BEFORE_TITLE.fullmatch(match['before_title']):
            return match[0]
        return '[개인정보]'

    text = text.replace('\ufeff', '')
    if '@' in text:
        text = EMAIL_ADDRESS.sub('[개인정보]', text)
    return IDENTIFIERS.sub(replacement, text).strip()


def event_fields(text):
    for kind, pattern in EVENT_PATTERNS:
        if re.search(pattern, text, re.I):
            return 'TRUE', kind
    return 'FALSE', NULL


def make_row(hospital, card, occurrences, *, raw=False):
    body = card.get('body') or ''
    if not raw:
        body = body.strip()
    score = (card.get('score') or '').strip()
    score = score if re.fullmatch(r'(?:[0-4](?:\.\d+)?|5(?:\.0+)?)', score) else NULL
    displayed = (card.get('date') or '').strip()
    written = review_date(displayed, card.get('machine'))
    if not body.strip() and score == NULL and written == NULL:
        raise CollectionError('리뷰 카드에서 본문·날짜·점수를 확인할 수 없음')
    review_id = card.get('id') or ''
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,120}', review_id):
        attrs = [hospital['id'], written, body if raw else normalized(body), card.get('source') or '']
        key = hashlib.sha256(json.dumps(attrs, ensure_ascii=False).encode('utf-8')).hexdigest()
        occurrences[key] += 1
        review_id = f'local:{key}:{occurrences[key]}'
    saved_body = body if raw else redact(body)
    mentioned, kind = (NULL, NULL) if raw else event_fields(saved_body)
    return dict(zip(FIELDS, (
        review_id, saved_body or NULL, score, written, NULL if raw else language(body), hospital['id'],
        hospital['name'], hospital['department'], hospital.get('address') or NULL,
        mentioned, kind, now(),
    ), strict=True))


def inspect_csv(path, department=None, *, raw=False, hospital_departments=None):
    report = {'path': str(path), 'exists': path.is_file(), 'bytes': 0, 'columns': 0,
              'rows': 0, 'hospital_count': 0, 'duplicate_ids': 0, 'over_40': {},
              'other_department_rows': 0, 'invalid_event_rows': 0, 'department_rows': {},
              'invalid_language_rows': 0, 'language_rows': {},
              'utf8_sig': False, 'problems': []}
    ids, counts = {}, Counter()
    if not report['exists']:
        return report, ids, counts
    allowed = (department,) if isinstance(department, str) else DEPARTMENTS if department is None else department
    with path.open('rb') as data:
        report['bytes'] = path.stat().st_size
        report['utf8_sig'] = data.read(3) == codecs.BOM_UTF8
        if report['bytes']:
            data.seek(-1, os.SEEK_END)
        ends_with_newline = data.read(1) == b'\n'
    if not report['utf8_sig'] or not ends_with_newline:
        report['problems'].append('UTF-8 BOM 또는 마지막 행의 줄바꿈 오류')
    department_rows = Counter()
    language_rows = Counter()
    try:
        with path.open('r', encoding='utf-8-sig', newline='') as source:
            reader = csv.reader(source, strict=True)
            header = next(reader, [])
            report['columns'] = len(header)
            if tuple(header) != FIELDS:
                report['problems'].append('헤더 또는 열 순서 오류')
            for row in reader:
                report['rows'] += 1
                if len(row) != len(FIELDS) or not all(row) or row == list(FIELDS):
                    report['problems'].append(f'행 형식 오류 {reader.line_num}')
                    continue
                rid, hospital_id = row[0], row[5]
                if rid == NULL or hospital_id == NULL:
                    report['problems'].append(f'필수 ID 결측 {reader.line_num}')
                report['duplicate_ids'] += rid in ids
                ids[rid] = hospital_id
                counts[hospital_id] += 1
                dept, mentioned, event_type = row[7], row[9], row[10]
                department_rows[dept] += 1
                language_rows[row[4]] += 1
                report['other_department_rows'] += dept not in allowed or (
                    hospital_departments is not None and hospital_departments.get(hospital_id) != dept
                )
                if raw:
                    report['invalid_language_rows'] += row[4] != NULL and row[4] not in RAW_LANGUAGES
                    report['invalid_event_rows'] += (mentioned, event_type) != (NULL, NULL)
                else:
                    report['invalid_event_rows'] += not (
                        (mentioned == 'FALSE' and event_type == NULL)
                        or (mentioned == 'TRUE' and event_type in EVENT_TYPES)
                    )
    except (UnicodeError, csv.Error) as exc:
        report['problems'].append(f'CSV 읽기 오류 ({type(exc).__name__})')
    report['hospital_count'] = len(counts)
    report['department_rows'] = dict(department_rows)
    report['language_rows'] = dict(language_rows)
    report['over_40'] = {hid: n for hid, n in counts.items() if n > MAX_REVIEWS}
    if any(report[k] for k in ('over_40', 'duplicate_ids', 'other_department_rows')):
        report['problems'].append('병원당 상한, 리뷰 ID 중복 또는 대상 진료과 검증 실패')
    if report['invalid_event_rows']:
        report['problems'].append('이벤트 컬럼 값 오류')
    if report['invalid_language_rows']:
        report['problems'].append('리뷰 언어 코드 오류')
    return report, ids, counts


def retry_file_operation(operation, description):
    for attempt in range(10):
        try:
            return operation()
        except PermissionError as exc:
            if attempt == 9:
                raise CollectionError(f'{description} 권한 오류: {exc}') from exc
            time.sleep(0.05 * (attempt + 1))


class CsvStore:
    def __init__(self, path, department=None, *, raw=False):
        self.path = path
        self.department = department
        self.raw = raw
        report, self.ids, self.counts = inspect_csv(path, department, raw=raw)
        self.language_counts = report['language_rows']
        if report['problems']:
            raise CollectionError(str(report['problems']))
        self.file = None

    def open_new(self):
        return self.path.open('x', newline='', encoding='utf-8-sig')

    def add(self, row):
        rid, hospital_id = row['review_id'], row['hospital_id']
        if rid in self.ids:
            if self.ids[rid] != hospital_id:
                raise CollectionError('서로 다른 병원에서 동일한 공개 리뷰 ID 발견')
            return
        if self.counts[hospital_id] >= MAX_REVIEWS:
            return
        if self.file is None:
            new = not self.path.exists()
            self.file = retry_file_operation(
                self.open_new if new else lambda: self.path.open('a', newline='', encoding='utf-8'),
                'CSV 열기',
            )
            self.writer = csv.DictWriter(self.file, fieldnames=FIELDS)
            if new:
                self.writer.writeheader()
        first = not self.ids
        self.writer.writerow(row)
        # close() can persist this buffered row even when this flush fails.
        # Remember it before flushing so a retry in the same run cannot append it twice.
        self.ids[rid] = hospital_id
        self.counts[hospital_id] += 1
        retry_file_operation(self.file.flush, 'CSV 행 플러시')
        if first:
            self.sync()
            report, _, _ = inspect_csv(self.path, self.department, raw=self.raw)
            if report['problems'] or report['rows'] != 1 or report['bytes'] <= 0:
                raise CollectionError('최초 저장 행 다시 읽기 검증 실패')
            LOG.info('최초 저장 검증%s bytes=%d columns=%d rows=1', '' if self.raw else f' {self.path}',
                     report['bytes'], report['columns'])

    def sync(self):
        if self.file is not None:
            retry_file_operation(self.file.flush, 'CSV 병원 종료 플러시')
            retry_file_operation(lambda: os.fsync(self.file.fileno()), 'CSV fsync')

    def close(self):
        if self.file is not None:
            try:
                self.sync()
            finally:
                try:
                    self.file.close()
                finally:
                    self.file = None


@contextmanager
def single_run(root):
    name = hashlib.sha256(str(root.resolve()).casefold().encode()).hexdigest()[:24]
    lock_path = Path(tempfile.gettempdir()) / f'reviewed-surgery-{name}.lock'
    with lock_path.open('a+b') as handle:
        handle.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise CollectionError('같은 작업공간에서 수집기가 이미 실행 중 또는 잠금 실패') from exc
        yield


# 완료한 작업과 탐색 위치를 기록해 중단된 수집을 이어갈 수 있게 한다.
class Checkpoint:
    def __init__(self, path):
        self.path = path
        self.state = {'status': 'pending', 'reported_total': None, 'listing_complete': False,
                      'hospitals': {}, 'results': {}, 'sample_ids': [], 'sample_done': False,
                      'last_completed_hospital': None, 'current_hospital': None, 'reason': None}
        if path.exists():
            self.state.update(json.loads(path.read_text(encoding='utf-8')))

    def save(self, **updated):
        self.state.update(updated, updated_at=now())
        pending = self.path.with_suffix('.json.tmp')
        with pending.open('w', encoding='utf-8', newline='\n') as file:
            json.dump(self.state, file, ensure_ascii=False, indent=2)
            file.write('\n')
            file.flush()
            os.fsync(file.fileno())
        # Windows readers can briefly deny replacing an open destination.
        retry_file_operation(lambda: pending.replace(self.path), '체크포인트 교체')


NEW_LIST_CARDS = r"""(links, afterUrl) => {
    const offset = afterUrl ? links.findIndex(link => link.href === afterUrl) + 1 : 0;
    if (afterUrl && !offset) return [];
    return links.slice(offset).filter(link => link.getClientRects().length
        && getComputedStyle(link).visibility !== 'hidden');
}"""

LIST_CARDS = r"""(links, afterUrl) => (""" + NEW_LIST_CARDS + r""")(links, afterUrl).map(link => {
    const info = link.querySelector('.search-hospital-text');
    const meta = info?.querySelector('p');
    const divider = meta?.querySelector('.search-hospital-divider');
    const after = [];
    for (let node = divider?.nextSibling; node; node = node.nextSibling) {
        after.push(node.nodeType === Node.TEXT_NODE ? node.nodeValue : node.innerText || '');
    }
    return {url: link.href, name: info?.querySelector('h2')?.innerText.trim(),
            department: after.join(' ').trim()};
})"""

DETAIL_METADATA = r"""() => {
    const meta = document.querySelector('.detail-name-meta');
    const divider = meta?.querySelector('.detail-divider');
    return {name: document.querySelector('.detail-name h1')?.innerText.trim(),
        department: divider?.nextElementSibling?.innerText.trim(),
        address: document.querySelector('.detail-address > span')?.innerText.trim(),
        count: document.querySelector('.detail-reviews h2')?.innerText.trim(),
        heroCount: meta?.innerText.match(/리뷰\s*[\d,]+/)?.[0]};
}"""

REVIEW_CARDS = r"""(rows, range) => rows.slice(range[0], range[1]).map(row => {
    const body = row.querySelector('.detail-review-copy');
    const time = row.querySelector('time');
    const channel = row.querySelector('.detail-review-meta > span:first-child [aria-label]');
    const rating = row.querySelector('.detail-review-rating strong');
    return {body: body?.innerText, date: time?.innerText.trim(),
        machine: time?.getAttribute('datetime'), source: channel?.getAttribute('aria-label'),
        score: rating?.innerText.trim(), id: row.getAttribute('data-review-id')
            || row.id.match(/^review[-_:](\w[\w-]*)$/)?.[1]};
})"""


class Browser:
    def __init__(self, page, interval, department, start_url, *, raw=False):
        self.page = page
        self.interval = interval
        self.department = department
        self.start_url = start_url
        self.raw = raw
        self.last_action = float('-inf')
        self.stop = None
        self.robots = None
        page.on('response', self.check_response)

    def check_response(self, response):
        if urlsplit(response.url).netloc != 'reviewed.co.kr':
            return
        # Use the server's status/Retry-After only. No response payload or endpoint discovery.
        retry = response.headers.get('retry-after')
        if response.status in (403, 429) or retry:
            self.stop = f'리뷰드 HTTP {response.status}' + (f', Retry-After {retry}' if retry else '')

    def check_access(self):
        if self.stop:
            raise AccessStop(self.stop)
        block = self.page.get_by_text(re.compile(
            r'^(?:접근이 제한되었습니다|보안 확인이 필요합니다|Verify you are human|Just a moment\.\.\.)$', re.I))
        challenge = self.page.locator('iframe[title*="captcha" i]:visible, iframe[title*="challenge" i]:visible')
        if challenge.count() or block.first.is_visible():
            raise AccessStop('접근 제한 또는 CAPTCHA 확인')

    def pace(self):
        self.check_access()
        time.sleep(max(0, self.last_action + self.interval - time.monotonic()))
        self.check_access()
        self.last_action = time.monotonic()

    def open(self, url):
        domain = urlsplit(url).netloc
        if domain == 'reviewed.co.kr' and self.robots and not self.robots.can_fetch('*', url):
            raise AccessStop('robots.txt에서 화면 접근을 허용하지 않음')
        self.pace()
        response = self.page.goto(url, wait_until='domcontentloaded', timeout=25000)
        self.check_access()
        if response is None or not response.ok:
            status = response.status if response else '응답 없음'
            raise CollectionError(f'공개 페이지 로드 실패 {status}')
        return response

    def click(self, control):
        self.pace()
        control.click(timeout=12000)
        self.check_access()

    def preflight(self):
        self.open(f'{ORIGIN}/robots.txt')
        rules = self.page.locator('body').inner_text(timeout=3000)
        if not re.search(r'^\s*User-agent\s*:', rules, re.M | re.I):
            raise AccessStop('robots.txt 공개 규칙을 확인할 수 없음')
        self.robots = RobotFileParser()
        self.robots.parse(rules.splitlines())
        for url in (self.start_url, f'{ORIGIN}/ko/hospital/', f'{ORIGIN}/ko/review-detail/'):
            if not self.robots.can_fetch('*', url):
                raise AccessStop('robots.txt에서 대상 공개 화면을 허용하지 않음')
        delay = self.robots.crawl_delay('*') or 0
        rate = self.robots.request_rate('*')
        self.interval = max(self.interval, delay, rate.seconds / rate.requests if rate else 0)
        LOG.info('robots.txt 검사 통과, 브라우저 작업 간격 %.2f초', self.interval)

    def list_page(self):
        self.open(self.start_url)
        total = self.search_total()
        filter_label = self.page.get_by_text(self.department, exact=True)
        if not filter_label.first.is_visible() and not self.page.locator(HOSPITAL_LINKS).count():
            raise CollectionError(f'{self.department} 검색 결과 필터 표시 확인 실패')
        if self.page.url != self.start_url:
            raise CollectionError(f'지정한 {self.department} 전국 검색 URL이 변경됨')
        return total

    def search_total(self):
        total = self.page.get_by_text(re.compile(r'^\s*\d[\d,]*개의 검색 결과\s*$')).first
        total.wait_for(state='visible', timeout=12000)
        return count_from(total.inner_text())

    def visible_hospitals(self, after_url=None):
        hospitals = {}
        for card in self.page.locator('a:has(.search-hospital-text)').evaluate_all(LIST_CARDS, after_url):
            if not self.raw and card['department'] != self.department:
                raise CollectionError(f'목록 카드의 정확한 {self.department} 표시를 확인할 수 없음')
            match = re.fullmatch(r'https://reviewed\.co\.kr/ko/hospital/(\d+)/?', card['url'])
            if not match or not card['name']:
                raise CollectionError('공개 카드의 병원 ID 또는 병원명 확인 실패')
            hospitals[match[1]] = {'id': match[1], 'name': card['name'], 'url': card['url']}
            if self.raw:
                hospitals[match[1]]['listed_department'] = card['department']
        return hospitals

    def listing(self, checkpoint):
        target = self.list_page()
        earlier = checkpoint.state['hospitals'] if checkpoint.state['reported_total'] == target else {}
        confirmed = earlier.copy()
        checkpoint.save(reported_total=target, hospitals=confirmed, listing_complete=False)
        cards = self.expand_listing(checkpoint, target, confirmed)
        checkpoint.save(hospitals=cards, listing_complete=True)
        LOG.info('병원 목록 끝 확인 %d곳', len(cards))
        return cards

    def next_hospital_cards(self, more, tail):
        self.click(more)
        self.page.wait_for_function(
            "(afterUrl) => (" + NEW_LIST_CARDS
            + ")(Array.from(document.querySelectorAll('a:has(.search-hospital-text)')), afterUrl).length > 0",
            arg=tail, timeout=18000,
        ).dispose()
        return self.visible_hospitals(after_url=tail)

    def expand_listing(self, checkpoint, target, confirmed, region=None):
        more = self.page.locator(LIST_MORE)
        cards = self.visible_hospitals()
        if not cards:
            raise CollectionError('내역을 시작할 공개 병원 카드가 표시되지 않음')
        confirmed.update(cards)
        scope = f' [{region}]' if region else ''
        LOG.info('목록 시작%s %d/%d곳', scope, len(cards), target)
        try:
            while more.is_visible():
                before = len(cards)
                tail = cards[next(reversed(cards))]['url']
                try:
                    added = self.next_hospital_cards(more, tail)
                except self.timeout_error:
                    self.check_access()
                    raise CollectionError(f'병원 더보기 후 다음 카드가 표시되지 않음 ({before}/{target}곳)') from None
                cards.update(added)
                confirmed.update(added)
                if len(cards) <= before:
                    raise CollectionError('병원 더보기 이후 고유 병원 수 증가 확인 실패')
                if len(cards) // 25 > before // 25:
                    checkpoint.save(hospitals=confirmed)
                if len(cards) // 100 > before // 100:
                    LOG.info('목록 진행%s %d/%d곳', scope, len(cards), target)
        finally:
            checkpoint.save(hospitals=confirmed)
        if len(cards) != target:
            raise CollectionError(f'병원 더보기 종료{scope} 후 화면의 전체 {target}곳과 고유 목록 {len(cards)}곳 불일치')
        return cards

    def region_dialog(self):
        self.click(self.page.get_by_role('button', name='지역', exact=True))
        modal = self.page.locator('[class*="RegionSelectionModal-"][class*="__dialog"]:visible')
        modal.wait_for(state='visible', timeout=12000)
        return modal

    def regional_listing(self, checkpoint):
        target = self.list_page()
        modal = self.region_dialog()
        groups = [label for label in modal.locator('button:visible').all_inner_texts()
                  if label not in ('', '초기화', '완료')]
        if not groups or len(groups) != len(set(groups)):
            raise CollectionError('공개 지역 필터의 전체 지역을 확인할 수 없음')
        state = checkpoint.state
        progress = state.get('region_listings', {})
        confirmed = state['hospitals'].copy()
        checkpoint.save(reported_total=target, listing_mode='regional', listing_complete=False,
                        region_groups=groups, region_listings=progress, hospitals=confirmed)
        for region in groups:
            if region in progress:
                continue
            self.list_page()
            modal = self.region_dialog()
            self.click(modal.get_by_role('button', name=region, exact=True))
            checkbox = modal.get_by_role('checkbox', name=f'{region} 전체', exact=True)
            self.click(checkbox)
            if not checkbox.is_checked():
                raise CollectionError(f'지역 전체 옵션을 선택할 수 없음 [{region}]')
            self.click(modal.get_by_role('button', name='완료', exact=True))
            self.page.wait_for_url(lambda url: url != self.start_url, timeout=12000)
            self.page.get_by_role('button', name=f'{region} 전체', exact=True).wait_for(
                state='visible', timeout=12000)
            self.page.locator(HOSPITAL_LINKS).first.wait_for(state='visible', timeout=25000)
            count = self.search_total()
            checkpoint.save(listing_region=region)
            region_cards = self.expand_listing(checkpoint, count, confirmed, region)
            progress[region] = {'count': count, 'hospital_ids': list(region_cards)}
            checkpoint.save(region_listings=progress, listing_region=None, hospitals=confirmed)
            LOG.info('지역 목록 완료 [%s] %d곳, 전국 확인 누계 %d/%d곳', region, count, len(confirmed), target)
        regional_ids = {hid for region in groups for hid in progress[region]['hospital_ids']}
        listed_total = sum(progress[region]['count'] for region in groups)
        cards = {hid: hospital for hid, hospital in confirmed.items() if hid in regional_ids}
        if len(cards) != target or len(regional_ids) != target or listed_total != target:
            raise CollectionError(f'전국 표시 {target}곳, 지역 합계 {listed_total}곳, '
                                  f'지역 고유 병원 {len(regional_ids)}곳, 확인한 병원 {len(cards)}곳 불일치')
        checkpoint.save(hospitals=cards, listing_complete=True, listing_region=None)
        LOG.info('병원 목록 끝 확인 %d곳 (공개 지역 %d개, 지역 검색 고유 %d곳)', len(cards), len(groups), len(regional_ids))
        return cards

    def collect_hospital(self, hospital, store, limit):
        self.open(hospital['url'])
        self.page.locator('.detail-name h1:visible').wait_for(timeout=10000)
        info = self.page.evaluate(DETAIL_METADATA)
        if not info['name'] or normalized(info['name']) != normalized(hospital['name']):
            raise CollectionError('상세 화면의 병원명이 목록과 다름')
        if info['department'] != self.department and (info['department'] or (self.raw and limit < MAX_REVIEWS)):
            raise CollectionError(f'상세 화면 진료과가 정확히 {self.department}로 표시되지 않음')
        hospital = hospital | {'name': info['name'], 'address': info['address'],
                               'total': count_from(info['count'] or info['heroCount']),
                               'department': self.department}
        rows = self.page.locator(ROW_SELECTOR)
        total = hospital['total']
        if not rows.count() and total != 0:
            rows.first.wait_for(state='visible', timeout=12000)
        scanned = self.save_rows(rows, 0, limit, hospital, store, Counter())
        if scanned >= limit or store.counts[hospital['id']] >= limit:
            return
        link = self.page.locator('.detail-reviews a.detail-more:visible')
        if link.is_visible():
            self.click(link)
            self.page.wait_for_url(re.compile(r'/ko/review-detail/\d+(?:[/?#]|$)'), timeout=12000)
            rows.first.wait_for(state='visible', timeout=12000)
            # The expanded page starts its list at the first review again.
            scanned = 0
        elif total is not None and scanned < min(total, limit):
            raise CollectionError('표시된 리뷰 수보다 적으며 더보기 링크가 없음')
        else:
            return
        more = self.page.locator('.detail-reviews button.detail-more:visible')
        occurrences = Counter()
        while True:
            scanned = self.save_rows(rows, scanned, limit, hospital, store, occurrences)
            if scanned >= limit or store.counts[hospital['id']] >= limit:
                return
            if not more.is_visible():
                if total is not None and scanned < min(total, limit):
                    raise CollectionError('더보기 종료 후 표시된 리뷰 수와 불일치')
                return
            self.click(more)
            rows.nth(scanned).wait_for(state='visible', timeout=12000)

    def save_rows(self, rows, start, limit, hospital, store, occurrences):
        self.check_access()
        cards = rows.evaluate_all(REVIEW_CARDS, [start, limit])
        pending = {}
        for card in cards:
            if store.counts[hospital['id']] + len(pending) >= limit:
                break
            record = make_row(hospital, card, occurrences, raw=self.raw)
            if record["review_id"] not in store.ids:
                pending.setdefault(record["review_id"], record)
            elif store.ids[record["review_id"]] != hospital["id"]:
                raise CollectionError("서로 다른 병원에서 동일한 공개 리뷰 ID 발견")
        for record in pending.values():
            store.add(record)
        return start + len(cards)


def run_hospital(browser, hospital, store, checkpoint, limit):
    hid = hospital['id']
    checkpoint.save(current_hospital=hid)
    done = False
    reason = None
    try:
        if store.counts[hid] < limit:
            browser.collect_hospital(hospital, store, limit)
        done = True
    except (AccessStop, KeyboardInterrupt):
        reason = browser.stop or '접근 제한 또는 중단'
        raise
    except CollectionError as exc:
        reason = str(exc)
    except browser.timeout_error:
        browser.check_access()
        reason = '공개 화면 또는 더보기 로딩 시간 초과'
    except browser.playwright_error:
        browser.check_access()
        reason = '브라우저 페이지 이동 또는 DOM 오류'
        if browser.page.is_closed():
            raise CollectionError(reason)
    finally:
        store.close()
        results = checkpoint.state['results']
        status = 'complete' if done and limit == MAX_REVIEWS else 'sample' if done else 'incomplete'
        results[hid] = {'name': hospital['name'], 'status': status, 'rows': store.counts[hid], 'reason': reason}
        checkpoint.save(current_hospital=None if done else hid,
                        last_completed_hospital=hid if status == 'complete' else checkpoint.state['last_completed_hospital'])
        name = '' if store.raw else f" {hospital['name']}"
        LOG.info('병원 %s%s %s 저장=%d 누적=%d%s', hid, name, status, store.counts[hid],
                 len(store.ids), f' 사유={reason}' if reason else '')
    return done


class CosmeticStore(CsvStore):
    def __init__(self, output):
        super().__init__(output, DEPARTMENTS, raw=True)
        self.identify_language = None

    def add(self, row):
        if self.identify_language is not None:
            row['review_language'] = self.identify_language(row['review_text'])
        super().add(row)

    def open_new(self):
        descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0), 0o600)
        if os.name != 'nt':
            return os.fdopen(descriptor, 'w', newline='', encoding='utf-8-sig')
        os.close(descriptor)
        try:
            account = subprocess.check_output(['whoami.exe', '/user', '/fo', 'csv', '/nh'])
            match = re.search(rb'\bS-1-(?:\d+-)+\d+\b', account)
            if not match:
                raise CollectionError('CSV 접근을 허용할 Windows 계정 SID를 확인할 수 없음')
            sid = match[0].decode('ascii')
            subprocess.run(
                ['icacls.exe', str(self.path), '/inheritance:r', '/grant:r', f'*{sid}:(F)'],
                check=True, capture_output=True,
            )
            return self.path.open('w', newline='', encoding='utf-8-sig')
        except (OSError, subprocess.CalledProcessError, CollectionError) as exc:
            self.path.unlink(missing_ok=True)
            raise CollectionError('원본 CSV에 현재 계정 전용 접근 권한을 설정할 수 없음') from exc


def make_language_detector():
    import regex
    from lingua import Language, LanguageDetectorBuilder

    pictograph = regex.compile(
        r'[#*0-9]\ufe0f?\u20e3|\p{Regional_Indicator}|\p{Emoji_Presentation}|\p{Extended_Pictographic}'
    )
    letters = regex.compile(r'\p{L}')
    letters_or_numbers = regex.compile(r'[\p{L}\p{N}]')
    hangul = regex.compile(r'\p{Script=Hangul}')
    links = re.compile(r'https?://\S+|www\.\S+', re.I)
    short_english = re.compile(
        r'[\W_]*(?:(?:very\s+)?(?:good|great|nice|friendly|kind|helpful|bad|poor)|'
        r'amazing|awesome|outstanding|horrible|terrible|awful|thanks|thank\s+you|'
        r'good\s+job|the\s+best|not\s+bad|loved\s+it)[\W_]*', re.I,
    )
    detector = LanguageDetectorBuilder.from_all_languages().with_minimum_relative_distance(0.08).build()
    recognized = {Language.KOREAN: 'ko', Language.ENGLISH: 'en', Language.JAPANESE: 'ja',
                  Language.CHINESE: 'zh'}

    def identify(text):
        if not text.strip() or text.strip() == NULL:
            return 'unknown'
        text = unicodedata.normalize('NFKC', text)
        text, emoji_count = pictograph.subn(' ', text)
        if emoji_count and not letters_or_numbers.search(text):
            return 'emoji'
        text = EMAIL_ADDRESS.sub(' ', links.sub(' ', text))
        script_letters = letters.findall(text)
        if not script_letters:
            return 'unknown'
        if sum(bool(hangul.fullmatch(char)) for char in script_letters) * 2 >= len(script_letters):
            return 'ko'
        if short_english.fullmatch(text):
            return 'en'
        language = detector.detect_language_of(text)
        return recognized.get(language, 'other') if language is not None else 'unknown'

    return identify


def fill_languages(output):
    report, _, _ = inspect_csv(output, DEPARTMENTS, raw=True)
    if not report['rows'] or report['problems']:
        raise CollectionError('언어를 채우기 전 원본 CSV 검증 실패')
    if NULL not in report['language_rows']:
        return report['language_rows']
    original = output.stat()
    identify = make_language_detector()
    lang_index = FIELDS.index('review_language')
    text_index = FIELDS.index('review_text')
    staged = output.with_name(f'.{output.name}.{uuid.uuid4().hex}.tmp')
    labels = Counter()
    try:
        with output.open(encoding='utf-8-sig', newline='') as source, CosmeticStore(staged).open_new() as target:
            reader = csv.reader(source, strict=True)
            writer = csv.writer(target)
            writer.writerow(next(reader))
            for row in reader:
                if row[lang_index] == NULL:
                    row[lang_index] = identify(row[text_index])
                labels[row[lang_index]] += 1
                writer.writerow(row)
            target.flush()
            os.fsync(target.fileno())
        checked = Counter()
        with output.open(encoding='utf-8-sig', newline='') as source, staged.open(
            encoding='utf-8-sig', newline=''
        ) as edited:
            old, new = csv.reader(source, strict=True), csv.reader(edited, strict=True)
            if tuple(next(old)) != FIELDS or tuple(next(new)) != FIELDS:
                raise CollectionError('언어 컬럼 저장 후 헤더 검증 실패')
            for before, after in zip(old, new, strict=True):
                if before[:lang_index] != after[:lang_index] or before[lang_index + 1:] != after[lang_index + 1:]:
                    raise CollectionError('언어 컬럼 외 필드가 변경됨')
                checked[after[lang_index]] += 1
        if labels != checked or sum(checked.values()) != report['rows'] or checked.keys() - RAW_LANGUAGES:
            raise CollectionError('언어 컬럼의 저장 및 집계 검증 실패')
        current = output.stat()
        if (current.st_size, current.st_mtime_ns) != (original.st_size, original.st_mtime_ns):
            raise CollectionError('언어 분류 도중 원본 CSV가 변경됨')
        LOG.info('언어 분류 임시본 검증 %s', json.dumps(checked, ensure_ascii=False))
        retry_file_operation(lambda: staged.replace(output), '언어 컬럼이 채워진 CSV 교체')
        return dict(checked)
    finally:
        staged.unlink(missing_ok=True)


def select_department(browser, department):
    browser.department = department
    browser.start_url = DEPARTMENTS[department][1]


def load_state(output):
    directory = output.with_suffix('.collection')
    if output.name == 'raw.csv' and output.is_file() and not directory.exists():
        legacy_directory = output.with_name('raw_cosmetic.collection')
        if (legacy_directory / 'run.json').is_file():
            directory = legacy_directory
    job = Checkpoint(directory / 'run.json')
    checkpoints = {
        department: Checkpoint(directory / f'{stem}.json')
        for department, (stem, _) in DEPARTMENTS.items()
    }
    return job, checkpoints


def list_departments(browser, checkpoints):
    for department, checkpoint in checkpoints.items():
        if checkpoint.state['listing_complete']:
            continue
        select_department(browser, department)
        if checkpoint.state.get('listing_mode') == 'regional':
            browser.regional_listing(checkpoint)
            continue
        try:
            browser.listing(checkpoint)
        except CollectionError:
            LOG.info('%s 전국 목록 재확인, 공개 지역 필터 사용', department)
            browser.regional_listing(checkpoint)


def check_public_lists(browser):
    for department in DEPARTMENTS:
        select_department(browser, department)
        count = browser.list_page()
        cards = browser.visible_hospitals()
        if len(cards) < count:
            more = browser.page.locator(LIST_MORE)
            if not cards or not more.is_visible():
                raise CollectionError(f'{department} 목록의 첫 카드 또는 더보기 확인 실패')
            first_count = len(cards)
            cards.update(browser.next_hospital_cards(more, cards[next(reversed(cards))]['url']))
            if len(cards) <= first_count or len(cards) > count:
                raise CollectionError(f'{department} 더보기 이후 공개 카드 수 확인 실패')
            LOG.info('공개 검색 확인 %s 전체 %d곳, 더보기 %d→%d곳', department, count, first_count, len(cards))
        else:
            LOG.info('공개 검색 확인 %s 전체 %d곳, 최초 표시 %d곳', department, count, len(cards))


def discover_sample_candidates(browser, job, checkpoints):
    assignments = job.state.get('assignments', {}).copy()
    for department, checkpoint in checkpoints.items():
        if checkpoint.state['sample_done'] or checkpoint.state['listing_complete']:
            continue
        select_department(browser, department)
        total = browser.list_page()
        cards = browser.visible_hospitals()
        checkpoint.save(reported_total=total, hospitals=checkpoint.state['hospitals'] | cards)
        for hid, hospital in cards.items():
            if hospital['listed_department'] == department:
                assignments.setdefault(hid, department)
    job.save(assignments=assignments)
    return assignments


def classify_hospitals(browser, job, checkpoints):
    candidates = {}
    for department, checkpoint in checkpoints.items():
        for hid, hospital in checkpoint.state['hospitals'].items():
            candidates.setdefault(hid, {})[department] = hospital
    assignments, ambiguous = {}, {}
    for hid, entries in candidates.items():
        if len(entries) == 1:
            department, hospital = next(iter(entries.items()))
            if department == hospital['listed_department']:
                assignments[hid] = department
                continue
        hospital = next(iter(entries.values()))
        try:
            browser.open(hospital['url'])
            browser.page.locator('.detail-name h1:visible').wait_for(timeout=10000)
            department = browser.page.evaluate(DETAIL_METADATA)['department']
        except (CollectionError, browser.timeout_error, browser.playwright_error):
            browser.check_access()
            ambiguous[hid] = '상세 화면에서 진료과 확인 실패'
            continue
        if department in entries:
            assignments[hid] = department
        else:
            ambiguous[hid] = '검색 결과와 상세 화면에서 대상 진료과를 확정할 수 없음'
    job.save(assignments=assignments, ambiguous=ambiguous)
    LOG.info('전국 고유 대상 %d곳, 진료과 확정 %d곳, 진료과 점검 %d곳',
             len(candidates), len(assignments), len(ambiguous))
    return assignments


def collect_samples(browser, checkpoints, store, assignments, *, require_complete=True):
    for department, checkpoint in checkpoints.items():
        state = checkpoint.state
        if state['sample_done']:
            continue
        select_department(browser, department)
        verified = state['sample_ids'].copy()
        for hid, hospital in state['hospitals'].items():
            if len(verified) == 2:
                break
            if assignments.get(hid) != department or hid in verified:
                continue
            previous = state['results'].get(hid, {})
            if previous.get('status') == 'sample' and not previous['rows']:
                continue
            if run_hospital(browser, hospital, store, checkpoint, 5) and 1 <= store.counts[hid] <= 5:
                verified.append(hid)
                checkpoint.save(sample_ids=verified)
        report, _, counts = inspect_csv(store.path, DEPARTMENTS, raw=True, hospital_departments=assignments)
        if report['problems'] or any(not 1 <= counts[hid] <= 5 for hid in verified):
            raise CollectionError(f'{department} 병원 2곳 표본 검증 실패')
        if len(verified) != 2:
            if require_complete:
                raise CollectionError(f'{department} 병원 2곳 표본 검증 실패')
            continue
        checkpoint.save(sample_done=True)
        LOG.info('%s 표본 검증 통과 %s', department, {hid: counts[hid] for hid in verified})


def collect_assigned(browser, checkpoints, store, assignments):
    for attempt in range(2):
        for department, checkpoint in checkpoints.items():
            select_department(browser, department)
            state = checkpoint.state
            pending = [
                hospital for hid, hospital in state['hospitals'].items()
                if assignments.get(hid) == department and state['results'].get(hid, {}).get('status') != 'complete'
            ]
            if attempt and pending:
                LOG.info('%s 미완료 병원 %d곳 재시도', department, len(pending))
            for hospital in pending:
                run_hospital(browser, hospital, store, checkpoint, MAX_REVIEWS)


# 저장된 리뷰와 체크포인트를 대조해 수집 상태를 집계한다.
def audit(output, job, checkpoints):
    assignments = job.state.get('assignments', {})
    report, _, counts = inspect_csv(output, DEPARTMENTS, raw=True, hospital_departments=assignments)
    report.update(status=job.state['status'], reason=job.state['reason'],
                  ambiguous=job.state.get('ambiguous', {}), departments={})
    for department, checkpoint in checkpoints.items():
        state = checkpoint.state
        assigned = {hid for hid in state['hospitals'] if assignments.get(hid) == department}
        completed = {hid for hid in assigned if state['results'].get(hid, {}).get('status') == 'complete'}
        pending = assigned - completed
        if any(state['results'][hid]['rows'] != counts[hid] for hid in completed):
            report['problems'].append(f'{department} 병원별 CSV와 체크포인트 건수 불일치')
        report['departments'][department] = {
            'displayed': state['reported_total'], 'discovered': len(state['hospitals']),
            'listing_complete': state['listing_complete'], 'assigned': len(assigned), 'completed': len(completed),
            'with_reviews': sum(counts[hid] > 0 for hid in assigned),
            'no_reviews': sum(counts[hid] == 0 for hid in completed),
            'rows': sum(counts[hid] for hid in assigned), 'pending': len(pending),
            'failures': {
                hid: result['reason'] for hid in pending
                if (result := state['results'].get(hid)) and result['reason']
            },
        }
    report['unique_discovered'] = len(set().union(*(cp.state['hospitals'] for cp in checkpoints.values())))
    return report


def complete(report):
    return (
        report['rows'] > 0 and not report['problems'] and not report['ambiguous']
        and all(
            data['listing_complete'] and data['displayed'] == data['discovered'] and data['pending'] == 0
            for data in report['departments'].values()
        )
        and sum(data['assigned'] for data in report['departments'].values()) == report['unique_discovered']
    )


def run(args, output, job, checkpoints):
    from playwright.sync_api import Error, TimeoutError, sync_playwright

    store = None
    try:
        if not args.preflight_only:
            # A process can exit after creating the restricted file but before its first write.
            has_recorded_rows = any(
                result['rows'] for checkpoint in checkpoints.values() for result in checkpoint.state['results'].values()
            )
            if output.is_file() and output.stat().st_size == 0 and not has_recorded_rows:
                output.unlink()
            store = CosmeticStore(output)
            if store.language_counts.keys() - {NULL}:
                store.identify_language = make_language_detector()
            job.save(profile=PROFILE, status='running', reason=None)
            for checkpoint in checkpoints.values():
                if any(store.counts[hid] < result['rows'] for hid, result in checkpoint.state['results'].items()):
                    raise CollectionError('체크포인트에 기록된 저장 건수보다 현재 CSV 행이 적음')
        with sync_playwright() as playwright:
            with playwright.chromium.launch(channel=args.channel, headless=True) as engine:
                page = engine.new_page(locale='ko-KR', viewport={'width': 1280, 'height': 900})
                department = next(iter(DEPARTMENTS))
                browser = Browser(page, args.interval, department, DEPARTMENTS[department][1], raw=True)
                browser.timeout_error = TimeoutError
                browser.playwright_error = Error
                browser.preflight()
                if args.preflight_only:
                    check_public_lists(browser)
                    return 0
                if not all(checkpoint.state['sample_done'] for checkpoint in checkpoints.values()):
                    assignments = discover_sample_candidates(browser, job, checkpoints)
                    collect_samples(browser, checkpoints, store, assignments, require_complete=False)
                    if args.sample_only and all(checkpoint.state['sample_done'] for checkpoint in checkpoints.values()):
                        job.save(status='sample_complete')
                        return 0
                list_departments(browser, checkpoints)
                assignments = classify_hospitals(browser, job, checkpoints)
                if store.ids and inspect_csv(output, DEPARTMENTS, raw=True, hospital_departments=assignments)[0]['problems']:
                    raise CollectionError('기존 CSV와 이번에 확인한 대상 병원 배정이 다름')
                collect_samples(browser, checkpoints, store, assignments)
                if args.sample_only:
                    job.save(status='sample_complete')
                    return 0
                collect_assigned(browser, checkpoints, store, assignments)
                if not complete(audit(output, job, checkpoints)):
                    raise CollectionError('전국 목록, 미완료 병원, 진료과 또는 CSV 최종 검증 미통과')
                job.save(status='complete')
                return 0
    except (CollectionError, AccessStop, Error, OSError, KeyboardInterrupt) as exc:
        if isinstance(exc, CollectionError):
            reason = str(exc)
        elif isinstance(exc, KeyboardInterrupt):
            reason = '사용자 또는 실행 환경에서 중단'
        else:
            reason = f'수집 실행 오류 ({type(exc).__name__})'
        if not args.preflight_only:
            job.save(status='incomplete', reason=reason)
        LOG.error('%s', reason)
        return 1
    finally:
        if store is not None:
            store.close()


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='backslashreplace')
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preflight-only', action='store_true', help='공개 robots.txt 및 두 검색 목록의 첫 더보기 확인')
    mode.add_argument('--sample-only', action='store_true', help='진료과별 2곳의 표본을 같은 CSV에 저장하고 검증')
    mode.add_argument('--verify', action='store_true', help='CSV와 체크포인트를 다시 읽어 전국 완료 여부 검증')
    mode.add_argument('--fill-language', action='store_true', help='저장된 리뷰의 언어를 로컬에서 판별해 CSV에 기록')
    parser.add_argument('--channel', default='msedge', help='설치된 Chromium 브라우저 채널')
    parser.add_argument('--interval', type=float, default=MIN_ACTION_INTERVAL, help=f'페이지 이동·더보기 클릭 사이 간격(기본값·하한 {MIN_ACTION_INTERVAL:g}초)')
    parser.add_argument(
        '--local-use-confirmed', action='store_true',
        help='개인정보가 포함될 수 있는 공개 원문 일괄 수집과 로컬 저장의 이용 범위를 확인한 경우에만 지정',
    )
    args = parser.parse_args()
    if not MIN_ACTION_INTERVAL <= args.interval < float('inf'):
        parser.error(f'--interval은 {MIN_ACTION_INTERVAL:g}초 이상 유한한 값이어야 합니다')
    if not (args.preflight_only or args.verify or args.fill_language or args.local_use_confirmed):
        parser.error('원문 일괄 수집 및 로컬 저장의 이용 범위를 확인한 경우에만 --local-use-confirmed를 지정하세요')
    logging.Formatter.converter = staticmethod(lambda _: datetime.now(KST).timetuple())
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', stream=sys.stdout)
    output = Path(__file__).resolve().with_name('raw.csv')
    try:
        if args.fill_language:
            with single_run(output):
                print(json.dumps(fill_languages(output), ensure_ascii=False))
                return 0
        job, checkpoints = load_state(output)
        if args.verify:
            report = audit(output, job, checkpoints)
            print(json.dumps(report, ensure_ascii=False))
            return 0 if complete(report) and report['status'] == 'complete' else 1
        with single_run(output):
            if args.preflight_only:
                return run(args, output, job, checkpoints)
            job, checkpoints = load_state(output)
            if output.is_symlink() or (output.exists() and job.state.get('profile') != PROFILE):
                raise CollectionError('이 수집기의 체크포인트와 연결되지 않은 CSV가 이미 있음')
            job.path.parent.mkdir(exist_ok=True)
            handler = logging.FileHandler(job.path.parent / 'collection.log', encoding='utf-8')
            handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
            LOG.addHandler(handler)
            try:
                if job.state['status'] == 'complete':
                    result = 0 if complete(audit(output, job, checkpoints)) else 1
                else:
                    result = run(args, output, job, checkpoints)
                print(json.dumps(audit(output, job, checkpoints), ensure_ascii=False))
                return result
            finally:
                LOG.removeHandler(handler)
                handler.close()
    except (CollectionError, OSError, ImportError, ValueError) as exc:
        LOG.error('%s', exc)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
