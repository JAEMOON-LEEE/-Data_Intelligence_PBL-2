# 리뷰 본문과 토큰에 남아 있는 이름을 감성 분석 입력에서 가린다.
"""리뷰 본문 속 사람 이름(의료진·직원) 가리기."""
import re

SURNAMES = "김이박최정강조윤장임한오서신권황안송류유전홍고문양손배백허남심노하곽성차주우구민진지엄채원천방공현함변염여추도소석선설마길연위표명기반왕금옥육인맹제모탁국어은편용예봉경사부엽"
TITLES = "대표원장|부원장|원장|상담실장|실장|선생|간호사|조무사|코디|상담사|팀장|매니저|과장|주임|이사|관리사|쌤|님"
NOT_NAME_END = set("는고의에도로서면요게과와니데만가을를랑께며네")
STOP = set("""전문의 원장님 여기는 주시는 여의사 여원장 부원장 선생님 주시고 진료실 하시고 하지만 여선생 여전히 하시는 오는데
오늘도 조무사 편하고 마취과 이유는 하는데 편인데 설명과 이번에 예약손 오히려 오늘은 주셨고 유명한 정도로 주치의 부서장 부분은
이렇게 이곳은 원무과 부분을 하셔서 서울로 길지만 최고의 편했고 원장쌤 하니까 예쁘신 우연히 주셨던 이후에 안하고 하다가 이번엔
여기서 인포에 전에도 진심인 문제는 경과도 경력의 하네요 소아과 심지어 예전에 전에는 전문가 주셔서 사무장 진료와 장난아 주사도
이쁘신 이쁘고 차분한 전부터 소문난 편해요 설명도 부분도 이제는 하면서 노련한 정확한 여성의 소개로 조아요 안경쓴 주사실 남자손
정직한 마세요 실장님 팀장님 과장님 간호사 상담사 관리사 매니저 코디님 대표님 원장들 의사쌤 여자분 남자분 친절한 친절해 여기선
""".split())
PAT = re.compile(rf"(?<![가-힣])([{SURNAMES}][가-힣]{{2}})(\s?)(?=(?:{TITLES}))")


def _is_name(w: str) -> bool:
    if w in STOP or w[-1] in NOT_NAME_END:
        return False
    if w[1:] in ("원장", "실장", "선생", "팀장", "과장", "주임", "이사", "코디"):
        return False
    return True


def mask_text(text: str):
    names = []

    def rep(m):
        w = m.group(1)
        if not _is_name(w):
            return m.group(0)
        names.append(w)
        return "[이름]" + m.group(2)

    return PAT.sub(rep, text), names


# 본문에서 찾은 이름이 토큰열에도 남아 있으면 마스킹한다.
def mask_tokens(tokens, names):
    if not names:
        return list(tokens)
    bad = set()
    for n in names:
        bad |= {n, n[1:], n[:2]}
    return [t for t in tokens if t not in bad]


if __name__ == "__main__":
    for s in ["김용우 원장님 진짜 진실하시고 김도희 실장님도 친절", "여기는 원장님이 친절", "박원장님 최고", "주시는 선생님들",
              "이승훈원장님께 수술", "의사 선생님이 꼼꼼", "노은진 선생님 감사합니다", "김도희님 덕분에"]:
        print(mask_text(s))
