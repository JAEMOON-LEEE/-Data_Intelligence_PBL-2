# DATAWAVE

## 온라인 리뷰 기반 성형외과·피부과 의료서비스 경험 분석

리뷰드에 공개된 전국 성형외과·피부과 리뷰로 지역과 진료과별 환자 경험을 비교합니다. 긍정·부정 감성 판정과 문서요약으로 환자 응대, 대기시간, 진료 설명, 비용 안내에 대한 경험을 살펴봅니다. 대시보드에서는 진료과별 시술 특화, 지역 부정률, 작성월 기준 부정률과 받은 혜택 건수를 확인할 수 있습니다.

## 1. 데이터 수집

<a id="설치"></a>

저장소 루트에서 아래 명령을 실행합니다. 수집에는 Edge 또는 Chrome이 필요합니다.

```powershell
py -3.13 -m venv .venv
$python = "./.venv/Scripts/python.exe"
& $python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
& $python collection_preprocessing/collection.py --preflight-only
& $python collection_preprocessing/collection.py --local-use-confirmed
& $python collection_preprocessing/collection.py --verify
```

공개 리뷰를 `collection_preprocessing/raw.csv`에 저장합니다. 수집 및 로컬 저장 범위를 확인한 뒤 `--local-use-confirmed`를 사용합니다.

## 2. 전처리

```powershell
& $python collection_preprocessing/preprocess_ko.py
& $python collection_preprocessing/preprocess_en.py
& $python collection_preprocessing/preprocess_emoji.py
```

한국어·영어·이모지 전용 리뷰를 각각 CSV로 저장합니다. 한국어와 영어 리뷰에서 탐지된 개인정보를 마스킹합니다.

## 3. 문서요약

```powershell
& $python document_summary/summary.py prepare both
& $python document_summary/summary.py summarize ko --input collection_preprocessing/preprocessed_ko.csv --output run_outputs/summary_ko.csv
& $python document_summary/summary.py summarize en --input collection_preprocessing/preprocessed_en.csv --output run_outputs/summary_en.csv
& $python document_summary/combined_ko/score_combined.py --verify-published
```

앞의 세 명령으로 병원별 요약을 생성합니다. 마지막 명령은 공개된 통합 요약 평가를 검증합니다. 통합 요약 전체를 다시 만들 때는 팀의 고정 입력과 [통합 요약 재현 절차](document_summary/combined_ko/README.md)가 필요합니다.

## 4. 감성분석

```powershell
Copy-Item collection_preprocessing/raw.csv .
Copy-Item collection_preprocessing/preprocessed_ko.csv .
if (Test-Path preprocessed_en_ko.csv) {
    & $python collection_preprocessing/merge_translated_en.py
}
& $python sentiment/01_mask_tokens.py
& $python sentiment/02_make_split.py
& $python sentiment/04_score_and_aggregate.py --model koelectra
```

KoELECTRA로 긍정·부정을 판정하고 대시보드 집계를 생성합니다. 평가 라벨과 학습된 모델 준비는 [감성분석 재현 절차](sentiment/README.md#팀-입력으로-감성분석-재실행)를 따릅니다.

## 5. 대시보드

```powershell
& $python -m streamlit run dashboard/app.py
```

저장소의 공개 집계와 TextRank+MMR 요약을 사용해 병원·지역·시술별 리뷰 분석과 추이·이벤트를 보여줍니다.
