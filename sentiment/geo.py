"""주소 → 시도/시군구 코드 매핑 (통계청 2018 행정구역 경계 GeoJSON 기준)."""
import json
from pathlib import Path

EXT = Path(__file__).resolve().parent.parent / "data" / "external"
GJ_SGG = EXT / "skorea-municipalities-2018-geo.json"
GJ_SIDO = EXT / "skorea-provinces-2018-geo.json"

# 주소의 시도 표기(정식 명칭·줄임말·개편 후 명칭) → 2018 경계 파일의 시도 코드.
SIDO_ALIAS = {
    "서울특별시": "11", "서울": "11", "부산광역시": "21", "부산": "21", "대구광역시": "22", "대구": "22",
    "인천광역시": "23", "인천": "23", "광주광역시": "24", "광주": "24", "대전광역시": "25", "대전": "25",
    "울산광역시": "26", "울산": "26", "세종특별자치시": "29", "세종": "29", "경기도": "31", "경기": "31",
    "강원도": "32", "강원특별자치도": "32", "강원": "32", "충청북도": "33", "충북": "33",
    "충청남도": "34", "충남": "34", "전라북도": "35", "전북특별자치도": "35", "전북": "35",
    "전라남도": "36", "전남": "36", "경상북도": "37", "경북": "37", "경상남도": "38", "경남": "38",
    "제주특별자치도": "39", "제주도": "39", "제주": "39",
}
# 행정구역 개편으로 2018 경계에 없는 이름을 옛 구역에 대응시킨다.
GWANGJU_GU = {"동구", "서구", "남구", "북구", "광산구"}
INCHEON_2026 = {"서해구": "서구", "검단구": "서구", "영종구": "중구", "제물포구": "동구"}


# 경계 파일에서 (시도 코드, 시군구 이름) → 시군구 코드 표를 만든다.
def load_tables():
    sgg = json.loads(GJ_SGG.read_text(encoding="utf-8"))
    sido = json.loads(GJ_SIDO.read_text(encoding="utf-8"))
    by_name = {(f["properties"]["code"][:2], f["properties"]["name"]): f["properties"]["code"] for f in sgg["features"]}
    sido_name = {f["properties"]["code"]: f["properties"]["name"] for f in sido["features"]}
    sgg_name = {f["properties"]["code"]: f["properties"]["name"] for f in sgg["features"]}
    return by_name, sido_name, sgg_name


BY_NAME, SIDO_NAME, SGG_NAME = load_tables()


# 주소 문자열 → (시도 코드, 시군구 코드). 못 찾으면 None.
def map_address(addr: str):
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
    # 세종시는 시군구가 하나뿐이다.
    if code == "29":
        return "29", "29010"
    # 군위군은 2023년 대구로 편입됐지만 2018 경계에서는 경북 소속이다.
    if code == "22" and a == "군위군":
        return "37", BY_NAME.get(("37", "군위군"))
    if code == "23":
        a = INCHEON_2026.get(a, a)
        if a == "미추홀구" and ("23", "미추홀구") not in BY_NAME:
            a = "남구"
    # '수원시 영통구'처럼 시 아래 구가 있으면 붙여서 찾는다.
    if a.endswith("시") and b.endswith("구") and (code, a + b) in BY_NAME:
        return code, BY_NAME[(code, a + b)]
    if (code, a) in BY_NAME:
        return code, BY_NAME[(code, a)]
    return code, None
