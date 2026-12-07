# DATAWAVE

## 온라인 리뷰 기반 성형외과·피부과 의료서비스 경험 분석

리뷰드에 공개된 전국 성형외과·피부과 리뷰로 지역과 진료과별 환자 경험을 비교합니다. 긍정·부정 감성 판정과 문서요약으로 환자 응대, 대기시간, 진료 설명, 비용 안내에 대한 경험을 살펴봅니다. 대시보드에서는 진료과별 시술 특화, 지역 부정률, 작성월 기준 부정률과 받은 혜택 건수를 확인할 수 있습니다.

## 설치

Windows PowerShell의 **저장소 루트**에서 Python 3.13 가상환경 하나를 사용합니다. 수집·전처리, 감성분석, 문서요약, 대시보드 의존성은 루트의 [requirements.txt](requirements.txt)에 모았습니다.

```powershell
py -3.13 -m venv .venv
$python = "./.venv/Scripts/python.exe"
& $python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

위 명령은 Windows CPU 환경을 준비합니다. 이후 PowerShell 명령도 저장소 루트에서 실행합니다. 노트북은 `.venv`를 커널로 선택합니다. CUDA 학습과 제출 당시 환경에 대한 설명은 [감성분석 안내](sentiment/README.md)를 참고하세요.

## 대시보드 열기

저장소에 포함된 `data/processed/`의 집계와 `document_summary/combined_ko/results/`의 요약을 사용합니다.

```powershell
& $python -m streamlit run dashboard/app.py
```

Windows에서는 설치를 마친 뒤 `run_dashboard.bat`로도 실행할 수 있습니다. 네 탭은 **부위별 병원**, **지역 특화**, **지역 부정률**, **추이·이벤트**입니다. 병원·지역·시술·불만·혜택 카드의 요약은 TextRank+MMR 결과를 사용합니다.

## 리뷰 수집과 전처리

수집에는 Microsoft Edge 또는 Google Chrome이 필요합니다. 전국 성형외과·피부과의 공개 목록을 탐색해 병원당 최대 40건을 `collection_preprocessing/raw.csv`에 저장합니다. 페이지 이동과 ‘더보기’ 클릭 사이의 기본·최소 간격은 3초이고, `robots.txt`가 더 긴 간격을 지정하면 그 값을 적용합니다. 수집과 로컬 저장의 이용 범위를 확인한 뒤 `--local-use-confirmed`를 지정합니다. Chrome을 쓸 경우 `--channel chrome`을 추가합니다.

```powershell
& $python collection_preprocessing/collection.py --preflight-only
& $python collection_preprocessing/collection.py --local-use-confirmed
& $python collection_preprocessing/collection.py --verify
```

수집 중단 후 동일한 위치에서 다시 실행하면 체크포인트를 읽어 이어받습니다. 수집 결과는 사이트 상태와 시점에 따라 달라질 수 있습니다.

```powershell
& $python collection_preprocessing/preprocess_ko.py
& $python collection_preprocessing/preprocess_en.py
& $python collection_preprocessing/preprocess_emoji.py
```

세 스크립트는 기본으로 `collection_preprocessing/raw.csv`를 읽어 같은 폴더에 `preprocessed_ko.csv`, `preprocessed_en.csv`, `preprocessed_emoji.csv`와 각각의 `preprocess_*_log.jsonl`을 저장합니다. 별도 원본은 `--input`으로 지정합니다. 검증에 사용한 원본 143,845건에서는 한국어 139,258건(본문 138,809건, 한글 반응 449건), 영어 233건, 이모지 전용 581건을 얻었습니다.

[전처리 스키마](collection_preprocessing/preprocess_schema.json)는 CSV 열 구조를 정의합니다. 한국어·영어 전처리에서는 탐지된 개인 식별정보를 가립니다. 한국어 전처리본은 기본 15열, 혜택 표시 7열, `event_benefit_totals`로 구성된 **23열**입니다. 실제로 받은 것으로 분류한 혜택을 `event_mentioned=TRUE`와 유형별 플래그로 표시합니다. 복수 유형은 `event_type`에 `|`로 구분하고, 유형별 합계 JSON은 첫 데이터 행에 저장합니다. [혜택 보정 파일](collection_preprocessing/event_benefit_reviewed.json)에는 정제 본문의 SHA-256과 판정이 들어 있습니다.

검증용 결과는 `--output preprocessed_ko_check.csv --log preprocess_ko_check.jsonl`처럼 별도 경로로 저장할 수 있습니다. 대상 경로의 기존 CSV와 새 결과가 다르면 스크립트는 기존 파일을 보존하고 오류를 반환합니다.

## 분석 재현

- **감성분석**은 KNU 사전, TF-IDF+로지스틱 회귀, KoBERT·KoELECTRA를 비교하고 최종 KoELECTRA를 적용했습니다. 학습 라벨의 중간 점수 구간은 제외하고, 최종 모델은 긍정·부정을 구분합니다. 영어 원문 비교와 번역 리뷰 통합 방법은 [감성분석 README](sentiment/README.md)에 있습니다.
- **병원별 문서요약**은 언어별 TextRank·TextRank+MMR과 리뷰 미세조정 KoBART·BART를 비교했습니다. 공개된 평가를 다시 계산하는 명령은 [문서요약 README](document_summary/README.md)에 있습니다.
- **한국어 통합 문서요약**은 번역문을 포함해 병원·지역·시술·지역 불만·이벤트 요약을 만들었습니다. 대시보드 최종 모델은 **TextRank+MMR**입니다. [통합 요약 README](document_summary/combined_ko/README.md)에서 공개 평가 재계산과 과거 입력을 사용한 전체 재생성 조건을 확인할 수 있습니다.

원본과 전처리 CSV, 번역 입력, 검토 라벨, 실행 로그는 팀 로컬에서 관리합니다. 공개 대시보드 실행과 요약 성능표 재계산에는 저장소에 포함된 집계·요약·참조 파일을 사용합니다.
