# DATAWAVE

## 온라인 리뷰 기반 성형외과·피부과 의료서비스 경험 분석

리뷰드에 공개된 전국 성형외과·피부과 리뷰를 바탕으로 지역과 진료과에 따라 환자 경험이 어떻게 다른지 분석하는 프로젝트입니다. 성형외과 리뷰는 시술별로도 살펴봅니다.

감성 분석으로 긍정·중립·부정 리뷰의 분포를 비교하고, 문서 요약으로 환자 응대, 대기시간, 진료 설명, 비용 안내 등 반복해서 언급되는 경험을 정리합니다. 지역별 차이는 지도에서, 리뷰 건수와 이벤트 언급률의 변화는 리뷰 작성일 기준 시계열로 살펴봅니다. 분석 결과를 바탕으로 지역·진료과별 의료서비스 개선 우선순위를 제안하는 것이 목표입니다.

## 리뷰 수집과 전처리

### 실행 환경

Python 3.13과 Microsoft Edge 또는 Google Chrome이 필요합니다. 아래 명령은 저장소 루트에서 시작합니다. 패키지와 모델 버전은 전처리 재현 검증에 사용한 환경을 기준으로 기재했습니다.

```sh
python -m pip install -r requirements.txt
cd collection_preprocessing
```

### 리뷰 수집

리뷰드 공개 화면에서 전국 성형외과·피부과 병원 목록을 탐색하고 병원당 최대 40건을 `raw.csv`에 저장합니다. 페이지 이동과 ‘더보기’ 클릭 사이의 기본 간격은 3초입니다. `--interval`은 3초 이상으로 지정할 수 있으며, `robots.txt`가 더 긴 간격을 지정하면 그 값을 적용합니다. 수집 데이터를 개인 PC에 보관하는 조건과 이용 범위를 확인한 뒤 실행합니다. 기본 브라우저는 Edge이며, Chrome을 사용하려면 `--channel chrome`을 추가합니다.

```sh
python collection.py --local-use-confirmed
```

중단 후에는 같은 폴더에서 동일한 명령을 실행하면 체크포인트를 읽어 수집을 이어갑니다. 수집한 CSV와 체크포인트는 `python collection.py --verify`로 확인할 수 있습니다. 새로 수집한 리뷰의 구성과 건수는 사이트 상태와 수집 시점에 따라 달라질 수 있습니다.

### 한국어·영어·이모지 전처리

수집한 `raw.csv`를 `collection_preprocessing/`에 둔 뒤 아래 명령을 실행합니다. 기존 `raw.csv`가 있으면 전처리부터 바로 실행할 수 있습니다.

```sh
python preprocess_ko.py
python preprocess_en.py
python preprocess_emoji.py
```
`preprocess_schema.json`은 원본 리뷰와 한국어 전처리본의 열 구조를 정의합니다. 한국어·영어 전처리에서는 탐지된 개인 식별정보를 가립니다. 검증에 사용한 원본 143,845건에서 한국어 139,258건, 영어 233건, 이모지 전용 581건을 재현했습니다.

한국어 전처리 한 번으로 기본 열 15개에 혜택 표시 열 7개와 `event_benefit_totals`를 더한 **23열**을 생성합니다. 리뷰에서 받은 것으로 확인되는 혜택은 `event_mentioned=TRUE`로 표시합니다. 문의·안내·예약에 그쳤거나 받지 못한 혜택은 제외하고, 같은 리뷰에서 받은 것으로 확인되는 다른 혜택은 표시합니다. 한 리뷰에 여러 혜택이 있으면 `event_type`에 `|`로 구분해 기록하고, 유형별 열은 각각 `1`로 표시합니다. 혜택 유형별 전체 합계 JSON은 첫 데이터 행에만 저장합니다. 과거 검토 결과는 [혜택 보정 파일](collection_preprocessing/event_benefit_reviewed.json)에 정제 본문의 SHA-256과 유형별 판정으로 보관합니다.

기존 CSV와 비교할 때는 `python preprocess_ko.py --output preprocessed_ko_check.csv --log preprocess_ko_check.jsonl`처럼 별도 경로를 지정합니다. 기본 전처리는 같은 경로에 이미 있는 CSV의 내용이 다르면 오류를 반환하고 기존 파일을 보존합니다.

## 문서 요약

번역 리뷰를 반영한 한국어 통합 요약 6종의 최종 모델은 **TextRank+MMR**입니다. 대시보드 4개 탭에서는 각 결과 CSV의 `textrank_mmr_summary`를 사용합니다. 탭별 연결 파일과 성능 비교는 [한국어 통합 요약 안내](document_summary/combined_ko/README.md)에 정리되어 있습니다.

## 감성 분석과 대시보드

감성 분석 코드는 `sentiment/`, 대시보드는 `dashboard/app.py`에 있습니다. KNU 감성사전(규칙 기반), TF-IDF + 로지스틱 회귀, KoELECTRA·KoBERT 미세조정을 같은 test셋에서 비교합니다. 실행 순서와 결과는 `sentiment/README.md`와 `sentiment/sentiment_comparison.ipynb`에 정리되어 있습니다.

대시보드는 `data/processed/`에 저장된 지역·병원·진료과 단위 집계 파일을 읽습니다. 리뷰 원문, 전처리 CSV와 실행 로그는 로컬에서 관리합니다.

```sh
python -m pip install -r sentiment/requirements.txt
streamlit run dashboard/app.py
```
