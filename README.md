# DATAWAVE

## 온라인 병원 리뷰 기반 지역·진료과별 의료서비스 비교 분석

리뷰드에 공개된 전국 외과·내과·이비인후과·정형외과·치과 병원 리뷰를 바탕으로, 환자들이 남긴 의료서비스 경험을 지역과 진료과별로 비교하는 프로젝트입니다.

감성 분석으로 긍정·중립·부정 리뷰의 분포를 비교하고, 문서 요약으로 환자 응대, 대기시간, 진료 설명, 비용 안내 등 반복적으로 언급되는 경험을 정리합니다. 분석 결과를 지도와 시계열 그래프로 시각화해 지역과 진료과별 의료서비스 개선 우선순위를 제안하는 것이 목표입니다.

## 리뷰 수집과 한국어 전처리

Python 3.13과 Microsoft Edge 또는 Google Chrome을 설치한 뒤 저장소를 내려받습니다. 아래 명령은 `README.md`가 있는 저장소 루트에서 시작합니다.

```sh
python -m pip install -r requirements.txt
cd collection_preprocessing
```

수집한 데이터를 개인 PC에 보관하는 조건과 이용 범위를 확인한 뒤 실행합니다. 기본 브라우저는 Edge입니다. Chrome을 사용하려면 수집 명령에 `--channel chrome`을 추가합니다.

```sh
python collection.py --local-use-confirmed
python preprocess_ko.py
```

수집 결과는 `raw.csv`에 저장됩니다. 전처리는 이 파일을 읽어 `preprocessed_ko.csv`와 실행 기록인 `preprocess_log.jsonl`을 생성합니다. 새로 수집한 리뷰는 사이트 상태에 따라 달라질 수 있습니다.

`preprocess_schema.json`은 입출력 CSV의 열 구조를 정의합니다. `개인정보_잔존후보_점검.csv`는 헤더만 포함한 템플릿입니다. 기본 실행에는 스크립트의 자동 가림이 적용되며, 검토한 가림 범위를 CSV에 추가하면 전처리에서 함께 적용됩니다.

## 감성 분석과 대시보드

감성 분석 코드는 `sentiment/`, 대시보드는 `dashboard/app.py`에 있습니다. KNU 감성사전(규칙 기반), TF-IDF + 로지스틱 회귀, KoELECTRA·KoBERT 미세조정을 같은 test셋에서 비교합니다. 실행 순서와 결과는 `sentiment/README.md`와 `sentiment/sentiment_comparison.ipynb`에 정리되어 있습니다.

리뷰 원문이 들어 있는 파일(`raw.csv`, `preprocessed_ko.csv`, 토큰·예측 결과)과 학습된 모델은 저장소에 올리지 않습니다. 저장소에는 대시보드에 필요한 지역·병원·진료과 단위 집계 결과만 포함되어 있습니다.

```sh
python -m pip install -r sentiment/requirements.txt
streamlit run dashboard/app.py
```
