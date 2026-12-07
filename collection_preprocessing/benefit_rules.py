# 리뷰에서 실제로 받은 이벤트 혜택을 유형별로 판별한다.
"""Rules shared by Korean review preprocessing and benefit-specific sentence selection."""
import re


# A price, a coupon and a bonus can all describe the same transaction.
BENEFIT_NAMES = ("가격할인·특가", "할인쿠폰", "포인트·적립금", "캐시백·페이백",
                 "사은품·경품", "무료시술·관리", "1+1·추가회차")
BENEFIT_FLAGS = ("benefit_discount", "benefit_coupon", "benefit_points", "benefit_cashback",
                 "benefit_gift", "benefit_free_service", "benefit_bonus")

_PRICE = (r"할인|할인가|할일(?=\s*받)|특가|세일\s*가(?:격)?|반값|반\s*가격|절반\s*가격|"
          r"(?:체험|첫\s*방문|회원)\s*가|(?:행사|이벤[트투]?|프로모션)\s*가(?:격|로|에|를)")
_EVENT = r"이벤[트투]?|프로모션|행사|해피\s*아워|첫\s*방문|다회권|패키지|회원권"
_CHEAP = r"저렴|싸게|착한\s*(?:금액|가격)|좋은\s*(?:금액|가격)|합리적인?\s*(?:금액|가격)|비용.{0,4}절약"
_USED = (r"받(?:았|아[서보]|고\s*(?:왔|갑|가요)|는\s*중)|맞(?:았|고\s*(?:왔|갑))|"
         r"(?:시술|구매|결제|이용|진행|적용|사용|관리|등록|계산|수납|치료|예약금\s*결제)"
         r"\s*(?:을\s*|를\s*)?(?:했|했고|하였|완료|하고\s*(?:왔|갑|가요)|받았|해봤|했습)|"
         r"했(?:어요|습니다|는데|네요)|하고\s*(?:왔|갑니)|끊었|끊고\s*왔|구입했|해주(?:셔|셨)|해줬")
_GOT = (r"받(?:았|아서|은|았던|고\s*(?:왔|갑|있|결제|저렴|시술|좋|했))|"
        r"챙겨\s*(?:주셔|주셨|줬|받)|주(?:셔서|셨어|셨습|셨네|셨고)|줬(?:어요|습니다)|"
        r"제공\s*받|선물\s*받|득템했|당첨(?:됐|되어\s*받|돼서\s*받)")
_POINTS = r"적립금|추가\s*적립|적립|포인트|마일리지"
_GIFT = r"사은품|기념품|경품|기프티콘|상품권|기념\s*선물|증정품|선물로"
_ITEM = r"마스크\s*팩|재생\s*크림|수분\s*크림|화장품|샴푸|우산|에코백|커피\s*(?:쿠폰|교환권)|마사지기|텀블러"
_SERVICE = (r"시술|치료|케어|관리|제모|레이저|보톡스|토닝|진정\s*팩|피부\s*(?:진단|측정)|"
            r"필링|압출|마사지|주사|리터치|팩\s*관리|필러|비립종|쥐젖|사마귀|아쿠아필|재수술|LDM")
# For free treatment, require treatment or receipt evidence close to the offer.
# A generic "했어요" can refer to an inquiry, application or reservation.
_SERVICE_USED = (
    r"받(?:았|아서|아\s*봤|고\s*(?:왔|갑|가요))|맞(?:았|고\s*(?:왔|갑|가요))|"
    r"(?:시술|치료|관리|제모|레이저|필링|마사지|팩|주사|보톡스|토닝)\s*(?:을|를|도|까지)?\s*"
    r"(?:했|하였|하고\s*(?:왔|갑|가요)|받았|해\s*(?:봤|주셨|주셔|줬))|"
    r"(?:해|챙겨|제공해)\s*(?:줬|주셨|주셔서|주시고|줌)"
)
_COMPLIMENTARY = r"무료로|공짜로|무상으로|서비스로|덤으로"
_FREE = r"무료(?:로)?|공짜(?:로)?|무상(?:으로)?|서비스로|덤으로"
_DIRECT_SERVICE_ACTION = r"\s*(?:을|를|도|까지|은|는)?\s*(?:했|하였|해\s*(?:봤|주셨|주셔서|줬)|받았|맞았)"
_PROVIDED = r"(?:제거해|빼|놔|놓아|넣어|해|제공해|쏴)\s*(?:주셨|주셔|주시고|줬)|받았|맞았"
_BONUS = r"(?<![\d+])\d{1,2}\s*[+＋]\s*\d{1,2}(?![\d+])|원\s*플러스\s*원|원쁠원"
_CASH = r"캐[시쉬]\s*백|페이\s*백|현금\s*(?:리워드|환급)|결제\s*금액.{0,8}돌려"
_COUPON = r"(?:할인\s*)?쿠폰|바우처"
_SENTENCE = re.compile(r"(?:[^.!?。！？\r\n]|\.(?=\d))+")
_BENEFIT_CUE = re.compile(fr"{_PRICE}|{_EVENT}|{_COUPON}|{_POINTS}|{_CASH}|{_GIFT}|{_ITEM}|"
                          fr"{_BONUS}|무료|서비스|공짜|무상|추가|증정|덤으로|한\s*번\s*더|깎아|깎였")
# Match acceptance in the same local context as the benefit. In particular, a
# later, unrelated treatment must not turn a refused offer into a redemption.
_NONUSE = re.compile(
    r"안\s*(?:받|되|돼|해\s*주|된|됐|썼|했)|못\s*(?:받|쓰|썼|했|사용|써)|"
    r"(?:되지|받지|받진|주지|해\s*주지|적용되지|쓰지|쓰진|적립되지|사용하지|이용하지)\s*(?:는\s*)?(?:않|못)|"
    r"(?:받을|쓸|사용할|적용할|이용할|적립할)\s*수\s*(?:가\s*|도\s*)?없|"
    r"(?:(?:적용|지급|적립|사용|이용)\s*불가|미\s*(?:적용|지급|사용|적립)|거절|거부)|"
    r"(?:받으려|쓰려|받으러|적용받으려)(?:고|는|던)|(?:받은|적용된|사용한)\s*(?:게|건|것이|것은)\s*아니|"
    r"(?:받|사|쓰|적립하|사용하|결제하)면\s*.{0,8}(?:준|줘|드|할인|적립)|"
    r"(?:받|맞|사|쓰|되|하)(?:고\s*싶|려고\s*(?:했|하)|실\s*수|시면|신다면|신분|세요)|"
    r"(?:제공|할인|적립|지급|증정|받|준|한|드린)다(?:고|길래|는데|네요)|"
    r"(?:할인|쿠폰|혜택|서비스|선물|이벤트)(?:이|가|은|는|도)?\s*(?:없|끝났|아니)|"
    r"(?:줄|준|된|해준|드린|주신|해주신)다고|받을\s*(?:예정|계획|거예|거에|수\s*있(?:대|다고|다니|으니))|"
    r"(?:다음에|다음번에|나중에).{0,15}(?:받|써|쓰|이용하)(?:으러|으려|을까|을게|을\s*(?:예정|계획|거)|"
    r"고\s*싶|아\s*보려|어\s*보려|려\s*고|볼\s*(?:예정|계획|거|게|까))|"
    r"(?:주차|발렛|주차장)\s*(?:무료|할인)|(?:민생|상생|소비|재난)\s*(?:회복)?\s*쿠폰"
)
_THIRD_PARTY = re.compile(r"(?:친구|지인|언니|동생)(?:가|이|는)\s*.{0,22}?(?:받았다고|받았다길|맞았다고|했다길|받았대)")
_REPORTED = re.compile(r"^(?:던데|다(?:고|길래)|으면|을\s*텐데|을\s*때|는지|나요|냐고|는다고|을까요|을지)")
_GIFT_EXCLUSION = re.compile(r"(?:생일|생신|효도|결혼|졸업|추석|크리스마스|새해|연말)\s*선물|"
                             r"(?:나|저|엄마|어머니|아빠|부모님|자신|남편|친구)(?:에게|한테|께)\s*(?:주는\s*)?선물")
_CASH_EXCLUSION = re.compile(r"부가세|부가가치세|세금|실손|보험금|택스\s*리펀|예약금\s*환불|결제\s*취소")
_SEGMENT_BREAK = re.compile(r"[,;]|(?:지만|는데도|반면|대신|반대로|다만)|(?<=[았었였됐했썼])고\s+")
# Keep the denial in its clause while separating a later receipt of another
# benefit, even when a review has no space after the connecting ending.
_DENIAL_JOIN = re.compile(
    r"(못\s*(?:받았|썼|했|사용했)|안\s*(?:된|됐|받았|썼)|없었|(?:불가|거절|거부)(?:했|됐))"
    r"(?:고|는데|대서)"
)
_INQUIRY = re.compile(
    r"(?:안내|설명|상담|문의|권유|제안|추천|예약|구경|방문)\s*(?:을|를)?\s*(?:받았|했|하였)|"
    r"(?:안내|설명|상담|문의|권유|예약|신청|확인)\s*(?:을|를)?\s*만\s*"
    r"(?:받|했|하였|하고|해\s*봤|드렸|드려)|"
    r"(?:물어|여쭤|알아)\s*(?:만\s*(?:봤|보고)|보기만)|"
    r"(?:가능한\s*지|가능\s*여부|되는\s*지|혜택\s*여부|할인\s*여부)\s*(?:를|만)?\s*(?:문의|확인|물어|여쭤)|"
    r"(?:주신|준|된|받는)다고\s*(?:안내|설명|했)|"
    r"(?:정상가|정가)(?:로|를|에)\s*(?:결제|냈|지불|구매)"
)
_FREE_EXCLUSION = re.compile(
    r"무료\s*(?:상담|안내|예약|문의|방문|통역|주차|발렛)|"
    r"(?:유료|정가|정상가)\s*(?:로|에)|"
    r"(?:쿠폰|바우처|이용권|체험권)\s*(?:을|를|이|가|도|은|는)?\s*(?:받았|받고|받아|받음|제공|수령)|"
    r"(?:문의|질문)\s*(?:을|를)?\s*(?:드리|드렸|드려|하고|했|하였|해|만)|"
    r"(?:물어|여쭤)\s*(?:본|봤|보았|보고|만)"
)

def _near(left, right, distance):
    return fr"(?:{left}).{{0,{distance}}}?(?:{right})"

def _match_rules(*patterns):
    return re.compile("|".join(f"(?:{pattern})" for pattern in patterns), re.I)

_BENEFIT_RULES = (
    _match_rules(_near(_PRICE, _USED, 32),
                 _near(r"할인", r"받(?:음|고|아)|적용\s*(?:됐|됨)|해\s*(?:줌|주셨|주셔)", 6),
                 _near(_near(_EVENT, _CHEAP, 25), _USED, 28),
                 _near(_USED, _near(_EVENT, _CHEAP, 20), 14),
                 _near(r"가격|비용|금액|[0-9만천]\s*원", r"깎아\s*(?:주셨|주셔|줬)", 12),
                 _near(r"정가보다|정상가보다", _near(_CHEAP, _USED, 30), 7)),
    _match_rules(_near(_COUPON, r"(?:을|를)?\s*(?:썼|써서|쓰고|사용했|사용해서|적용했|사용하였|먹여|적용받|적용해|결제했)", 9),
                 _near(_COUPON, _near(r"할인|저렴|싸게", _USED, 16), 12),
                 _near(r"쿠폰으로|쿠폰\s*써서", _USED, 22)),
    _match_rules(_near(_POINTS, r"쌓였|쌓여|쌓아서|쌓아둔|적립(?:됐|되었|해주|받)|받았|받아|"
                              r"써서|썼|쓰고|사용했|차감했|결제했|결제하고|결제해|생겼|들어왔", 18),
                 _near(r"적립금|마일리지|포인트", r"(?:넣어|적립해|지급해|챙겨)\s*(?:주셨|주셔|줬)", 8),
                 _near(r"쌓아둔|모아둔|적립된", _near(_POINTS, r"결제|사용|썼|차감", 12), 3)),
    _match_rules(_near(_CASH, r"받았|받아|돌려받|들어왔|적용됐|입금됐|해주셨|주셨어", 18),
                 r"결제\s*금액.{0,12}돌려\s*받(?:았|아|음)"),
    _match_rules(_near(_GIFT, _GOT, 22), _near(_ITEM, r"(?:를|을|도|까지)?\s*(?:선물로|사은품으로|증정으로|서비스로).{0,10}"+_GOT, 5),
                 _near(_ITEM, r"(?:도|을|를|까지)?\s*(?:무료로\s*(?:받았|주셨|주셔)|챙겨\s*(?:주셨|주셔|주시고|줬))", 2),
                 _near(r"(?:사은품|선물|경품)(?:으로|로)", _near(_ITEM, _GOT, 12), 6),
                 _near(_near(_EVENT, _ITEM, 25), _GOT, 14)),
    _match_rules(fr"(?:{_FREE})\s*(?:{_SERVICE}){_DIRECT_SERVICE_ACTION}",
                 fr"(?:{_SERVICE})\s*(?:을|를|도|까지|은|는)?\s*(?:{_FREE}){_DIRECT_SERVICE_ACTION}",
                 _near(_FREE, _near(_SERVICE, _SERVICE_USED, 14), 12),
                 _near(_COMPLIMENTARY, _near(_SERVICE, _PROVIDED, 10), 9),
                 _near(_SERVICE, _near(_COMPLIMENTARY, _PROVIDED, 10), 5),
                 _near(_SERVICE, r"(?:를|을|도|까지)?\s*(?:무료로|공짜로|무상으로|서비스로|무료\s*서비스).{0,14}(?:"+_SERVICE_USED+"|해줌|받고)", 4),
                 _near(_near(_SERVICE, r"서비스", 3), _GOT, 14)),
    _match_rules(_near(_BONUS, _USED, 44), _near(_USED, "(?:"+_BONUS+r")\s*(?:적용|행사로|덕분)", 12),
                 _near(r"(?:추가\s*\d+\s*회|\d+\s*회\s*(?:더|추가)|한\s*(?:회|부위|번)\s*더)\s*(?:무료|서비스|공짜|덤)", _GOT, 15),
                 _near(r"\d+\s*회\s*서비스", _GOT, 12),
                 _near(r"서비스로|덤으로", r".{0,8}(?:한|1)\s*(?:회|번|부위).{0,8}(?:"+_GOT+")", 4)),
)


def _candidate_matches(pattern, clause):
    # A rejected candidate can span a later, explicit receipt of the same benefit.
    # Resume after the candidate's start so that later evidence is still checked.
    start = 0
    while match := pattern.search(clause, start):
        yield match
        start = match.start() + 1


# 문장 안의 혜택 표현과 실제 수령 맥락을 확인해 해당 유형을 고른다.
def rule_benefits(text):
    if not _BENEFIT_CUE.search(text):
        return set()
    found = set()
    for sentence in _SENTENCE.finditer(text):
        clauses = _SEGMENT_BREAK.split(_DENIAL_JOIN.sub(r"\1;", sentence.group()))
        for clause in clauses:
            for label, pattern in zip(BENEFIT_NAMES, _BENEFIT_RULES, strict=True):
                if label in found:
                    continue
                for match in _candidate_matches(pattern, clause):
                    local = clause[max(0, match.start()-10):match.end()+8]
                    evidence = match.group()
                    if (_NONUSE.search(local) or _INQUIRY.search(evidence)
                            or _REPORTED.match(clause[match.end():]) or _THIRD_PARTY.search(clause)):
                        continue
                    if label == "사은품·경품" and _GIFT_EXCLUSION.search(local):
                        continue
                    if label == "캐시백·페이백" and _CASH_EXCLUSION.search(clause):
                        continue
                    if label == "무료시술·관리" and _FREE_EXCLUSION.search(evidence):
                        continue
                    if label == "할인쿠폰" and re.search(r"음료|커피|주차|민생|소비쿠폰", local):
                        continue
                    if label == "포인트·적립금" and re.search(r"감동\s*포인트|포인트\s*(?:시술|주사|레이저|부위)|포인트(?:를|도)?\s*(?:잘|딱|정확|짚|잡)", local):
                        continue
                    found.add(label)
                    break
    return found
