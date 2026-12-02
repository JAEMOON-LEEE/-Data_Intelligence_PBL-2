"""성형외과 리뷰 → 시술 태깅 + 지역별 시술 특화도 계산."""
import re

import numpy as np
import pandas as pd

# 시술 분류별 키워드. 본문에 이 단어가 있으면 해당 시술로 태깅한다.
PROCEDURE_KEYWORDS = {
    "눈": ["쌍꺼풀", "쌍수", "눈매교정", "눈성형", "눈수술", "눈재수술",
          "앞트임", "뒤트임", "밑트임", "듀얼트임", "매몰", "절개",
          "상안검", "하안검", "눈밑지방", "눈밑지", "안검하수"],
    "코": ["코수술", "코성형", "코재수술", "콧대", "코끝", "콧볼",
          "매부리", "복코", "비중격", "휜코"],
    "필러/보톡스": ["필러", "보톡스", "톡신", "스킨보톡스", "턱보톡스", "사각턱보톡스", "코필러",
                "쥬베룩", "리쥬란", "스컬트라", "물광주사"],
    "리프팅": ["리프팅", "울쎄라", "써마지", "슈링크", "인모드", "올리지오",
            "실리프팅", "안면거상", "거상", "민트실"],
    "윤곽": ["안면윤곽", "윤곽수술", "윤곽", "사각턱", "광대", "턱끝",
           "양악", "돌출입", "이중턱"],
    "지방": ["지방흡입", "지흡", "지방이식", "지방분해", "람스",
           "복부흡입", "허벅지흡입", "팔뚝흡입"],
    "가슴": ["가슴성형", "가슴수술", "가슴확대", "가슴축소", "가슴재수술",
           "보형물", "모티바", "멘토", "유방"],
    "피부/레이저": ["레이저", "토닝", "피코", "여드름", "흉터", "모공",
                "제모", "기미", "잡티", "프락셀", "스킨부스터"],
}
# '눈', '코'는 한 글자라 그대로 찾으면 '눈치', '코로나'까지 걸린다 → 뒤에 수술·성형 등이 붙는 경우만 정규식으로 잡는다.
PROCEDURE_PATTERNS = {
    "눈": re.compile(r"(?<![가-힣])눈\s?(수술|성형|재수술|했|하고|하러|라인|매|밑)"),
    "코": re.compile(r"(?<![가-힣])코\s?(수술|성형|재수술|했|하고|하러|라인|끝)"),
}
PROCEDURES = list(PROCEDURE_KEYWORDS)
PROCEDURE_COLOR = {"눈": "#257de0", "코": "#f47230", "필러/보톡스": "#00b894", "리프팅": "#f2a600",
                   "윤곽": "#ee7fac", "지방": "#008a17", "가슴": "#6a4ce2", "피부/레이저": "#ec4647"}

# 긴 키워드부터 찾는다 ('코필러'를 '필러'·'코'보다 먼저 처리).
_KW = sorted(((k, p) for p, ks in PROCEDURE_KEYWORDS.items() for k in ks), key=lambda x: -len(x[0]))
# '보형물'은 코·가슴 양쪽에 쓰여 따로 처리한다.
_BREAST_OTHER = [k for k in PROCEDURE_KEYWORDS["가슴"] if k != "보형물"]


# 리뷰 본문 → 언급된 시술 분류 목록.
def tag_procedures(text: str) -> list:
    if not text:
        return []
    found = set()
    rest = text
    implant_only = "보형물" in text and not any(k in text for k in _BREAST_OTHER)
    for kw, proc in _KW:
        if kw in rest:
            found.add(proc)
            # 찾은 키워드는 지워서 더 짧은 키워드에 다시 걸리지 않게 한다.
            rest = rest.replace(kw, " " * len(kw))
    for proc, pat in PROCEDURE_PATTERNS.items():
        if pat.search(rest):
            found.add(proc)
    # 가슴 관련 단어 없이 '보형물'만 있고 코 수술이 언급됐으면 코 보형물로 본다.
    if implant_only and "코" in found:
        found.discard("가슴")
    return [p for p in PROCEDURES if p in found]


# 지역별 시술 특화도 = (지역 내 그 시술 언급 비중) ÷ (전국 그 시술 언급 비중). 1보다 크면 그 지역에서 상대적으로 많이 언급.
def specialization(long: pd.DataFrame, tagged: pd.DataFrame, keys: list) -> pd.DataFrame:
    g = long.groupby(keys + ["procedure"], observed=True).agg(
        n=("review_id", "size"), n_hospitals=("hospital_id", "nunique"),
        neg_rate=("pred_neg", "mean"), sent_score=("sent_score", "mean")).reset_index()
    n_reg = tagged.groupby(keys, observed=True).review_id.size().rename("n_tagged").reset_index()
    g = g.merge(n_reg, on=keys)
    nat = (long.groupby("procedure").review_id.size() / len(tagged)).rename("share_nat")
    g["share"] = g.n / g.n_tagged
    g["share_nat"] = g.procedure.map(nat)
    g["spec"] = g.share / g.share_nat
    return g


# 지역마다 특화도가 가장 높은 시술 1개.
def top_procedure(spec_df: pd.DataFrame, keys: list, procedures=None) -> pd.DataFrame:
    d = spec_df if procedures is None else spec_df[spec_df.procedure.isin(procedures)]
    return d.loc[d.groupby(keys, observed=True).spec.idxmax()].reset_index(drop=True)


# 태깅 규칙 점검용 예시 (python procedures.py 로 실행).
if __name__ == "__main__":
    tests = {
        "쌍수랑 코 했는데 만족해요": ["눈", "코"],
        "코필러 맞았어요": ["필러/보톡스"],
        "사각턱보톡스 효과 좋네요": ["필러/보톡스"],
        "눈치 안 보고 코디도 예쁘게, 코로나 때 방문": [],
        "최고 하고 싶은 말은 친절하다는 것": [],
        "코 보형물 제거했어요 코수술 재수술": ["코"],
        "가슴확대 보형물 모티바로 했어요": ["가슴"],
        "눈 밑 지방재배치랑 울쎄라 받았어요": ["눈", "리프팅"],
        "친절하고 좋아요": [],
    }
    for t, want in tests.items():
        got = tag_procedures(t)
        print("OK " if got == want else "NG ", t, "->", got, "" if got == want else f"(기대 {want})")
