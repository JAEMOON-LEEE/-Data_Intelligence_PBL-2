"""주소 → 시도/시군구 코드 매핑 (통계청 2018 행정구역 경계 GeoJSON 기준).

2018년 이후 바뀐 행정구역을 2018 경계 코드로 되돌려 맞춘다.
- 강원특별자치도(2023)·전북특별자치도(2024) → 강원도·전라북도
- 전남광주통합특별시(데이터상 표기) → 자치구(동/서/남/북/광산구)는 광주광역시, 나머지는 전라남도
- 인천 서해구·검단구·영종구·제물포구(2026 개편) → 2018 서구·중구·동구 (제물포구는 근사)
- 대구광역시 군위군(2023 편입) → 2018 경계의 경상북도 군위군
- 일반구가 있는 시(수원시 영통구 등) → '수원시영통구', 일반구가 없으면 시 단위
"""
import json
from pathlib import Path

EXT = Path(__file__).resolve().parent.parent / "data" / "external"
GJ_SGG = EXT / "skorea-municipalities-2018-geo.json"
GJ_SIDO = EXT / "skorea-provinces-2018-geo.json"

SIDO_ALIAS = {
    "서울특별시": "11", "서울": "11", "부산광역시": "21", "부산": "21", "대구광역시": "22", "대구": "22",
    "인천광역시": "23", "인천": "23", "광주광역시": "24", "광주": "24", "대전광역시": "25", "대전": "25",
    "울산광역시": "26", "울산": "26", "세종특별자치시": "29", "세종": "29", "경기도": "31", "경기": "31",
    "강원도": "32", "강원특별자치도": "32", "강원": "32", "충청북도": "33", "충북": "33",
    "충청남도": "34", "충남": "34", "전라북도": "35", "전북특별자치도": "35", "전북": "35",
    "전라남도": "36", "전남": "36", "경상북도": "37", "경북": "37", "경상남도": "38", "경남": "38",
    "제주특별자치도": "39", "제주도": "39", "제주": "39",
}
GWANGJU_GU = {"동구", "서구", "남구", "북구", "광산구"}
# 인천 신설 자치구(2026) → 2018 경계: 서해구·검단구←서구, 영종구←중구, 제물포구←동구(+중구 내륙 일부; 근사)
INCHEON_2026 = {"서해구": "서구", "검단구": "서구", "영종구": "중구", "제물포구": "동구"}


def load_tables():
    sgg = json.loads(GJ_SGG.read_text(encoding="utf-8"))
    sido = json.loads(GJ_SIDO.read_text(encoding="utf-8"))
    by_name = {(f["properties"]["code"][:2], f["properties"]["name"]): f["properties"]["code"] for f in sgg["features"]}
    sido_name = {f["properties"]["code"]: f["properties"]["name"] for f in sido["features"]}
    sgg_name = {f["properties"]["code"]: f["properties"]["name"] for f in sgg["features"]}
    return by_name, sido_name, sgg_name


BY_NAME, SIDO_NAME, SGG_NAME = load_tables()


def map_address(addr: str):
    """주소 문자열 → (sido_code, sgg_code). 실패 시 None."""
    p = addr.split()
    if len(p) < 2:
        return None, None
    sido, a, b = p[0], p[1], (p[2] if len(p) > 2 else "")
    if sido == "전남광주통합특별시":
        code = "24" if a in GWANGJU_GU else "36"
    else:
        code = SIDO_ALIAS.get(sido)
    if code is None:
        return None, None
    if code == "29":
        return "29", "29010"
    if code == "22" and a == "군위군":
        return "37", BY_NAME.get(("37", "군위군"))
    if code == "23":  # 인천 2026 행정체제 개편 → 2018 경계로 환원
        a = INCHEON_2026.get(a, a)
        if a == "미추홀구" and ("23", "미추홀구") not in BY_NAME:
            a = "남구"
    if a.endswith("시") and b.endswith("구") and (code, a + b) in BY_NAME:
        return code, BY_NAME[(code, a + b)]
    if (code, a) in BY_NAME:
        return code, BY_NAME[(code, a)]
    # 2018 이후 일반구가 생긴 시(예: 화성시 ○○구) → 2018 경계엔 시 단위만 있을 수 있음
    return code, None
