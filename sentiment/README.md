# 감성 분석 · 시각화/대시보드 파트 (PBL 모듈 #2)

병원 리뷰(raw 978,961건, 한국어 전처리본 926,638건)로 **감성 모델 비교 → 최종 모델 선정 → 전체 리뷰 감성 점수 → 시간·지역·진료과 집계 → Streamlit 대시보드**까지 수행한다.

도메인 대응: 음식점(매장) → **병원**, 지자체 → **시군구**, 브랜드 → **진료과**

## 폴더 구조

```
PBL#2/
├─ raw.csv, preprocessed_ko.csv          # 팀 공용 입력 (전처리 담당 산출물)
├─ data/
│  ├─ external/                          # KNU 감성사전, 행정구역 GeoJSON (출처: data/metadata_external.csv)
│  ├─ processed/                         # 대시보드 입력 (07 스크립트 산출물)
│  ├─ labeling/                          # 수작업 라벨 검수용 300건
│  └─ metadata_external.csv
├─ sentiment/                            # ← 이 파트 코드
│  ├─ 01_inspect_and_parquet.py          # 전처리본 청크 점검 + review_id·tokens parquet
│  ├─ 02_compare_models.py               # 약한 라벨·중복 제거·분할 + 자체 사전 / TF-IDF+LR / BiLSTM
│  ├─ 03_add_nb.py                       # TF-IDF+나이브베이즈 (교재 8장)
│  ├─ 04_knu_lexicon.py                  # KNU 한국어 감성사전 (규칙·사전 기반)
│  ├─ 05_koelectra.py                    # KoELECTRA-base 파인튜닝 (GPU)
│  ├─ 06_lr_final_and_errors.py          # LR 최종 모델 저장, 오류·편향 분석, 수작업 라벨 샘플
│  ├─ 07_score_and_aggregate.py          # 전체 리뷰 점수 + 대시보드 집계 + 경량 GeoJSON
│  ├─ geo.py / features.py               # 주소→시군구 매핑 / 공통 n-gram 함수
│  ├─ requirements.txt
│  └─ out/                               # 결과표(results.md/json), 오류 분석, 모델 파일
└─ dashboard/app.py                      # Streamlit 대시보드
```

## 실행 순서 (PBL#2 폴더 기준)

```powershell
pip install -r sentiment/requirements.txt          # GPU torch 설치법은 파일 안 주석 참고
cd sentiment
python 01_inspect_and_parquet.py                   # ~2분
python 02_compare_models.py                        # ~30분 (BiLSTM CPU 학습 포함)
python 03_add_nb.py
python 04_knu_lexicon.py
python 05_koelectra.py                             # RTX 3060 6GB 기준 ~45분
python 06_lr_final_and_errors.py
python 07_score_and_aggregate.py --model koelectra # GPU 없으면 --model lr
cd ..
streamlit run dashboard/app.py
```

모든 난수는 `seed=42`, 분할은 `sentiment/out/split_ids.parquet`에 고정 저장되어 모든 모델이 같은 train/valid/test를 쓴다.

## 평가 설계

| 항목 | 내용 |
|---|---|
| 라벨 | `review_ai_score` ≤ 3.10 → 부정, ≥ 4.50 → 긍정 (사이 30,132건 제외). **별점이 아닌 AI 점수 기반 약한 라벨**임을 한계로 명시 |
| 중복 제거 | 토큰열이 같은 리뷰는 1건만 유지(880,837 → 485,052), 같은 토큰열에 라벨이 다른 6건 제거 |
| 분할 | 라벨 비율 유지 80/10/10 (train 388,041 / valid 48,505 / test 48,506), 부정 4.7% |
| 지표 | Macro-F1, 부정 Recall (+ 부정 Precision/F1, PR-AUC). 불균형 데이터라 정확도는 보조 |
| 임계값 | 0.5 고정 결과와, valid셋에서 Macro-F1 최대 임계값 결과를 함께 보고 (test는 임계값 선택에 쓰지 않음) |
| 수작업 검수 | `data/labeling/manual_label_sample.csv` 300건(약라벨 부정·긍정 각 150, 섞음)을 팀원이 `human_label`(1=부정, 0=긍정) 기입 → 약라벨·모델과 일치율 보고 예정 |

결과표: `sentiment/out/results.md` · 오류/편향 분석: `sentiment/out/error_analysis.json`

## 비교 모델

| 구분 | 모델 | 근거 |
|---|---|---|
| 규칙·사전 | KNU 한국어 감성사전 + 부정어 반전 | 문제지 지정(한국어 규칙 기반 비교 대상) |
| 규칙·사전 | 자체 병원 도메인 사전 | 도메인 특화 사전과 비교용 |
| 머신러닝 | TF-IDF(1~2gram) + 로지스틱 회귀 / 나이브베이즈 | 교재 8장 |
| 딥러닝 | BiLSTM (PyTorch) | 교재 10장 |
| 사전학습 LM | KoELECTRA-base-v3 파인튜닝 | 문제지 지정(KoBERT/KoELECTRA 계열) |

## 요약(팀원 파트) 연동 방법

대시보드는 아래 파일이 있으면 요약문을 표시하고, 없으면 키워드 기반 요약 문장을 대신 보여준다.
- `data/processed/summaries_hospital.csv` — 컬럼 `hospital_id, summary` (병원 탭 '병원 상세')
- `data/processed/summaries_region.csv` — 컬럼 `sgg_code, summary` (지역 탭 'Key Summary', 시군구 코드는 `agg_region_total.parquet` 참고)

## 결과 요약 (test 48,506건, valid셋에서 고른 임계값 기준)

| 모델 | Macro-F1 | 부정 Recall | 부정 Precision |
|---|---|---|---|
| **KoELECTRA-base 파인튜닝 (최종 선정)** | **0.985** | **0.969** | 0.973 |
| TF-IDF+LR | 0.962 | 0.945 | 0.910 |
| BiLSTM | 0.953 | 0.912 | 0.910 |
| TF-IDF+NB | 0.939 | 0.881 | 0.886 |
| 자체 도메인 사전 | 0.808 | 0.615 | 0.654 |
| KNU 감성사전 | 0.752 | 0.520 | 0.534 |

- 임계값 0.5 고정 시 KoELECTRA는 Macro-F1 0.982, 부정 Recall 0.985.
- KoELECTRA는 마스킹된 raw 문장을, 나머지는 표제어 토큰을 입력으로 쓴다. 평가는 같은 test셋이다. GPU 시간 때문에 학습에는 부정 전부와 긍정 12만 건만 썼다.
- 오분류 예시 상당수가 약한 라벨 오류다. 예: "유독 불친절하셨습니다"인데 긍정 라벨(AI 점수 ≥ 4.5). 자세한 내용은 `out/error_analysis_koelectra.json` 참고.
- 대시보드의 전체 리뷰 점수(926,638건)는 KoELECTRA로 매겼고, 부정 비율은 3.6%다.

## 데이터 한계 (보고서에 기재)

- 병원당 리뷰가 **최대 40건(최근순)**으로 수집되어, 과거 시점일수록 표본이 적고 리뷰가 많은 병원일수록 최근에 몰린다 → 시계열은 추세 해석에 주의, 2021년 이전은 대시보드에서 제외.
- 전처리본 `review_text`에는 raw에서 `[개인정보]/[건강정보]`로 마스킹된 내용이 풀려 있는 행이 66,560건 있다 → 이 파트의 모델 입력·대시보드에는 **raw(마스킹본) 텍스트와 토큰만** 사용했고 원문은 대시보드에 노출하지 않는다.
- 감성 라벨이 AI 점수에서 왔으므로 모델 성능은 "AI 점수기를 얼마나 잘 따라 하는가"에 가깝다 → 수작업 검수셋으로 보완.
- 행정구역: 2018 경계 파일을 써서 이후 개편 지역은 근사 매핑(geo.py 주석 참고).
