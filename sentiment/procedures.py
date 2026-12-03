"""성형외과 리뷰 → 시술 태깅 + 지역별 시술 특화도 계산."""
import re

import numpy as np
import pandas as pd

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
PROCEDURE_PATTERNS = {
    "눈": re.compile(r"(?<![가-힣])눈\s?(수술|성형|재수술|했|하고|하러|라인|매|밑)"),
    "코": re.compile(r"(?<![가-힣])코\s?(수술|성형|재수술|했|하고|하러|라인|끝)"),
}
PROCEDURES = list(PROCEDURE_KEYWORDS)
PROCEDURE_COLOR = {"눈": "#257de0", "코": "#f47230", "필러/보톡스": "#00b894", "리프팅": "#f2a600",
                   "윤곽": "#ee7fac", "지방": "#008a17", "가슴": "#6a4ce2", "피부/레이저": "#ec4647"}

_KW = sorted(((k, p) for p, ks in PROCEDURE_KEYWORDS.items() for k in ks), key=lambda x: -len(x[0]))
_BREAST_OTHER = [k for k in PROCEDURE_KEYWORDS["가슴"] if k != "보형물"]


def tag_procedures(text: str) -> list:
    if not text:
        return []
    found = set()
    rest = text
    implant_only = "보형물" in text and not any(k in text for k in _BREAST_OTHER)
    for kw, proc in _KW:
        if kw in rest:
            found.add(proc)
            rest = rest.replace(kw, " " * len(kw))
    for proc, pat in PROCEDURE_PATTERNS.items():
        if pat.search(rest):
            found.add(proc)
    if implant_only and "코" in found:
        found.discard("가슴")
    return [p for p in PROCEDURES if p in found]


def specialization(long: pd.DataFrame, tagged: pd.DataFrame, keys: list) -> pd.DataFrame:
    """지역별 시술 특화도. 긍정 리뷰(pred_neg == 0)만으로 계산한다.

    spec = (지역 긍정 시술 리뷰 중 그 시술 언급 비중) ÷ (전국 긍정 시술 리뷰 중 그 시술 언급 비중)
    → '많이 언급되면서 만족한 후기가 몰린 시술'. 부정률(neg_rate)·리뷰 수(n)는 전체 리뷰 기준으로 따로 둔다.
    spec_all 은 예전 방식(전체 리뷰 기준 빈도 특화도)으로, 비교용으로 남긴다.
    """
    g = long.groupby(keys + ["procedure"], observed=True).agg(
        n=("review_id", "size"), n_hospitals=("hospital_id", "nunique"),
        neg_rate=("pred_neg", "mean"), sent_score=("sent_score", "mean")).reset_index()
    lp, tp = long[long.pred_neg == 0], tagged[tagged.pred_neg == 0]
    n_pos = lp.groupby(keys + ["procedure"], observed=True).review_id.size().rename("n_pos").reset_index()
    n_reg = tagged.groupby(keys, observed=True).review_id.size().rename("n_tagged_all").reset_index()
    n_reg_pos = tp.groupby(keys, observed=True).review_id.size().rename("n_tagged").reset_index()
    g = g.merge(n_pos, on=keys + ["procedure"], how="left").merge(n_reg, on=keys).merge(n_reg_pos, on=keys, how="left")
    g[["n_pos", "n_tagged"]] = g[["n_pos", "n_tagged"]].fillna(0).astype(int)
    nat = lp.groupby("procedure").review_id.size() / len(tp)
    nat_all = long.groupby("procedure").review_id.size() / len(tagged)
    g["share"] = (g.n_pos / g.n_tagged.where(g.n_tagged > 0)).fillna(0)
    g["share_nat"] = g.procedure.map(nat)
    g["spec"] = g.share / g.share_nat
    g["spec_all"] = (g.n / g.n_tagged_all) / g.procedure.map(nat_all)
    return g


def top_procedure(spec_df: pd.DataFrame, keys: list, procedures=None) -> pd.DataFrame:
    d = spec_df if procedures is None else spec_df[spec_df.procedure.isin(procedures)]
    return d.loc[d.groupby(keys, observed=True).spec.idxmax()].reset_index(drop=True)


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
