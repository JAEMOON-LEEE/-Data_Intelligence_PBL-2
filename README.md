# DATAWAVE

## 온라인 리뷰 기반 성형외과·피부과 의료서비스 경험 분석

리뷰드에 공개된 전국 성형외과·피부과 리뷰를 바탕으로 지역과 진료과에 따라 환자 경험이 어떻게 다른지 분석하는 프로젝트입니다. 성형외과 리뷰는 시술별로도 살펴봅니다.

감성 분석으로 긍정·중립·부정 리뷰의 분포를 비교하고, 문서 요약으로 환자 응대, 대기시간, 진료 설명, 비용 안내 등 반복해서 언급되는 경험을 정리합니다. 지역별 차이는 지도에서, 리뷰 건수와 이벤트 언급률의 변화는 리뷰 작성일 기준 시계열로 살펴봅니다. 분석 결과를 바탕으로 지역·진료과별 의료서비스 개선 우선순위를 제안하는 것이 목표입니다.

## 리뷰 수집과 전처리

### 실행 환경

Python 3.13과 Microsoft Edge 또는 Google Chrome이 필요합니다. 아래 명령은 저장소 루트에서 시작합니다. 패키지와 모델 버전은 전처리 재현 검증에 사용한 환경을 기준으로 기재했습니다.

```sh
python -m pip install playwright==1.65.2 kiwipiepy==0.25.1 kiwipiepy_model==0.25.0 numpy==2.5.5 regex==2026.11.30 lingua-language-detector==2.2.0 spacy==3.8.18
python -m spacy download en_core_web_sm-3.8.0 --direct
cd collection_preprocessing
```

### 리뷰 수집

리뷰드 공개 화면에서 전국 성형외과·피부과 병원 목록을 탐색하고 병원당 최대 40건을 `raw.csv`에 저장합니다. 페이지 이동과 추가 로딩 사이 기본 간격은 1.08초입니다. 수집 데이터를 개인 PC에 보관하는 조건과 이용 범위를 확인한 뒤 실행합니다. 기본 브라우저는 Edge이며, Chrome을 사용하려면 `--channel chrome`을 추가합니다.

```sh
python collection.py --local-use-confirmed
```

중단 후에는 같은 폴더에서 동일한 명령을 실행하면 체크포인트를 읽어 수집을 이어갑니다. 수집한 CSV와 체크포인트는 `python collection.py --verify`로 확인할 수 있습니다. 새로 수집한 리뷰의 구성과 건수는 사이트 상태와 수집 시점에 따라 달라질 수 있습니다.

### 한국어·영어·이모지 전처리

수집한 `raw.csv`를 `collection_preprocessing/`에 둔 뒤 아래 명령을 실행합니다. 기존 `raw.csv`가 있으면 전처리부터 바로 실행할 수 있습니다.

```sh
python preprocess_ko.py
python preprocess_en.py
python preprocessed_emoji.py
```

| 구분 | 처리 내용 | 결과 CSV | 실행 로그 |
| --- | --- | --- | --- |
| 한국어 | 한국어 본문과 `ㅋㅋ`, `ㅠㅠ` 같은 한글 반응을 선별하고, 본문에 Kiwi 문장 분리와 형태소 분석을 적용합니다. | `preprocessed_ko.csv` | `preprocess_ko_log.jsonl` |
| 영어 | 영어 리뷰를 선별하고, 중복 제거와 spaCy 표제어 변환을 적용합니다. | `preprocessed_en.csv` | `preprocess_en_log.jsonl` |
| 이모지 | 본문에서 이모지 전용 리뷰를 직접 판별합니다. | `preprocessed_emoji.csv` | `preprocess_emoji_log.jsonl` |

`preprocess_schema.json`은 원본 리뷰와 한국어 전처리본의 열 구조를 정의합니다. 한국어·영어 전처리에서는 탐지된 개인 식별정보를 가립니다. 검증에 사용한 원본 143,845건에서 한국어 139,258건, 영어 233건, 이모지 전용 581건을 재현했습니다.

## 감성 분석과 대시보드

감성 분석 코드는 `sentiment/`, 대시보드는 `dashboard/app.py`에 있습니다. KNU 감성사전(규칙 기반), TF-IDF + 로지스틱 회귀, KoELECTRA·KoBERT 미세조정을 같은 test셋에서 비교합니다. 실행 순서와 결과는 `sentiment/README.md`와 `sentiment/sentiment_comparison.ipynb`에 정리되어 있습니다.

대시보드는 `data/processed/`에 저장된 지역·병원·진료과 단위 집계 파일을 읽습니다. 리뷰 원문, 전처리 CSV와 실행 로그는 로컬에서 관리합니다.

```sh
python -m pip install -r sentiment/requirements.txt
streamlit run dashboard/app.py
```
