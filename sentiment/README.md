# 감성 분석 · 시각화/대시보드 파트 (PBL 모듈 #2)

리뷰드 성형외과·피부과 리뷰에서 이름 마스킹, 약한 학습 라벨·분할, 감성 모델 비교, 전체 판정과 대시보드 집계를 수행합니다. 최종 KoELECTRA는 **긍정·부정 이진 판정**을 사용합니다. 영어 원문에 대한 VADER·Twitter-RoBERTa 비교는 `en_sentiment_eval.ipynb`에 있습니다.

## 설치와 공개 대시보드

Python 3.13 가상환경과 [루트 requirements.txt](../requirements.txt)를 사용합니다. [루트 README의 설치 절차](../README.md#설치)를 마친 뒤 저장소 루트에서 실행합니다.

```powershell
$python = "./.venv/Scripts/python.exe"
& $python -m streamlit run dashboard/app.py
```

대시보드는 공개된 `data/processed/`의 집계와 `document_summary/combined_ko/results/`의 TextRank+MMR 요약을 읽습니다. 추이·이벤트 탭은 작성월별 부정률, 받은 혜택 7종의 건수, 혜택별 리뷰 요약을 보여 줍니다. 시술 특화도는 성형외과와 피부과를 나누어 계산합니다. 병원 순위는 해당 시술 리뷰가 10건 이상인 병원을 대상으로, 긍정률의 95% 윌슨 신뢰구간 하한으로 계산합니다. [탭별 결과와 요약 연결](../document_summary/combined_ko/README.md)

## 팀 입력으로 감성분석 재실행

| 위치 | 준비할 파일 |
|---|---|
| 저장소 루트 | `raw.csv`, `preprocessed_ko.csv` |
| 저장소 루트의 영어 번역 단계 | `preprocessed_en_ko.csv` (영어 정제 리뷰와 한국어 `text_ko` 번역문). 병합한 팀 입력 `preprocessed_ko_translated.csv`가 있으면 바로 사용 가능 |
| `data/labeling/` | `human_labels.csv`, `disagree_labels.csv` (정답 평가·동점 판정) |
| `sentiment/out/koelectra/` | 재사용할 감성 확률이 없는 새 리뷰를 판정할 때 학습된 모델과 토크나이저 |

수집·전처리 스크립트의 기본 출력은 `collection_preprocessing/`에 있습니다. 감성분석을 재실행할 때는 위 표의 위치에 팀 입력을 준비합니다. 새로 수집한 데이터는 고정 분할과 공개된 평가지표의 모집단과 달라질 수 있습니다.

```powershell
$python = "./.venv/Scripts/python.exe"
# 루트에 raw.csv와 preprocessed_en_ko.csv가 있을 때 번역본을 한국어 분석 형식으로 변환
& $python collection_preprocessing/merge_translated_en.py
& $python sentiment/01_mask_tokens.py
& $python sentiment/02_make_split.py
```

번역 병합 스크립트는 제공된 번역문을 정규화·마스킹하고 Kiwi 형태소 열을 붙입니다. 기존 연구에서는 영어 번역 233건에 한국어 본문 138,809건을 합쳐 KoELECTRA로 판정했습니다. 번역 입력에는 이전 이벤트 분류가 들어 있으므로, 대시보드에서 실제로 받은 혜택 7종의 집계에는 한국어 원문 리뷰를 사용합니다.

노트북 작업 디렉터리는 `sentiment/`, 커널은 루트의 `.venv`입니다.

1. `sentiment_comparison.ipynb` 앞부분에서 KNU와 TF-IDF+LR을 실행합니다.
2. `sentiment_koelectra.ipynb`와 `sentiment_kobert.ipynb`로 사전학습 모델을 비교합니다. 제출 실험은 Colab GPU를 사용했습니다. Colab에는 `out/split_ids.parquet`, `out/text_masked.parquet`가 필요하며, 다운로드한 모델 ZIP은 `sentiment/out/koelectra/` 등에 풉니다.
3. 팀 라벨 파일을 준비한 뒤 비교 노트북의 평가·선정 부분을 실행합니다. `03_make_label_sample.py`는 평가 표본을 새로 추출할 때 사용합니다. 기존 평가를 재현할 때는 제출에 사용한 분할과 표본을 사용합니다.
4. 저장소 루트에서 `& $python sentiment/04_score_and_aggregate.py`를 실행해 전체 감성 점수와 대시보드 집계를 생성합니다. 제출 결과에는 재사용할 감성 확률 `sentiment/out/koelectra_all.parquet`가 포함돼 있습니다.

파인튜닝은 GPU 환경을 전제로 합니다. 로컬 CUDA로 학습하는 경우에는 GPU와 드라이버에 맞는 PyTorch 빌드를 같은 가상환경에 설치하고 `torch.cuda.is_available()`을 확인합니다.

`05_summaries.py`는 이전 탭별 요약 실험입니다. 당시 `data/processed/review_sentiment.parquet`, 마스킹 본문과 전처리본을 입력으로 사용하며 기본 KoBART 모델은 `& $python document_summary/summary.py prepare ko`로 준비합니다. 현재 통합 요약의 재현 경로는 [통합 요약 README](../document_summary/combined_ko/README.md)에 있습니다.

## 평가 설계 (데이터를 보기 전에 정함)

| 항목 | 내용 |
|---|---|
| 학습 라벨 | 리뷰드 사이트 AI 점수 `< 4.0` 부정, `≥ 4.5` 긍정, 사이 제외. **사용자 별점이 아닌 AI 점수 기반 약한 라벨** |
| 기준 근거 | 점수대별 표본: 3.5~4.0점도 뚜렷한 부정, 4.0~4.5점은 정보성·중립, 4.3~4.5점은 리뷰 0건 |
| 중복 제거 | 토큰열이 같은 리뷰는 1건만 (학습·평가용). 분석·집계에는 전체 리뷰 사용 |
| 분할 | 80/10/10 층화 (train 92,445 / valid 11,557 / test 11,559), 부정 7.3% |
| 최종 정답 | **사람 라벨 395건** (test에서 AI 부정 200 + 긍정 200 층별 추출, 판단 불가 5건 제외). 층별 가중치로 실제 부정 비율에 맞게 보정 |
| 보조 채점 | AI 라벨 test 11,559건 (순위 안정성), 중복 포함 test 17,215건 (실제 리뷰 흐름) |
| 판정 기준 | 부정 확률 **0.5 이상이면 부정**, 모든 모델 고정 (교재 8장) |
| 주 지표 | **부정 F1** — 교재 8장 정밀도·재현율·F1 공식에서 관심 클래스를 부정으로. 정확도는 함께 보고, Macro-F1은 보조 |
| 선정 규칙 | 사람 라벨 부정 F1 1위. 1위와의 차이 95% 부트스트랩 구간이 0을 포함하는 모델은 동점 → 동점 중 더 단순한 모델 (KNU < LR < 큰 모델). 이어서 LR·큰 모델 대표의 판정이 갈린 test 리뷰 전부를 추가 라벨링(`data/labeling/disagree_labels.csv`)해 McNemar p<0.05면 더 많이 맞힌 모델로 (6-3). AI 라벨은 학습·검증(큰 모델 대표 선정)에만 사용 |
| 불균형 | 층화 분할 + 클래스 가중치 (LR `class_weight="balanced"`, 큰 모델 가중 손실). 오버샘플링은 성형외과 부정 재현율이 피부과보다 0.1 이상 낮을 때만 추가 실험 |
| 편향 | 진료과·권역(6개)·리뷰 길이별 **부정 재현율** + 95% 윌슨 구간 |

## 단계별 건수 (보고서 '제거 기준과 전후 건수')

| 단계 | 건수 |
|---|---|
| raw | 143,845 (성형외과 30,034 / 피부과 113,811) |
| 이름 마스킹 | 리뷰 3,524건에서 이름 4,118개 가림 |
| 전처리본 | 139,258 |
| 중간 점수 구간(4.0 이상, 4.5 미만) 제외 | −2,524 |
| 토큰 없는 리뷰 제외 (이모지만 등) | −450 |
| 라벨 충돌 토큰열 제외 ('최악' 한 단어) | 1종 |
| 토큰열 중복 제거 후 | 115,561 (부정 8,484) |

## 사람 라벨 (AI 활용 기록 대상)

- 1~50번: 팀원(이재문)과 Claude가 각자 라벨링 → 49/50 일치, 카파 0.96 (미리 정한 기준 0.8 통과)
- 51~400번: Claude(Opus 5.5)가 기준표로 라벨링, 팀원이 52건 검수 (판단 불가·AI 점수 불일치·섞인 리뷰·무작위 30). 충돌 시 팀원 라벨이 최종
- 라벨링 입력은 이름을 가린 본문만, AI 점수는 숨김. 모델명·날짜·기준표·검수 건수·일치도를 **AI 활용 기록표**에 기재

## 산출물

| 파일 | 내용 |
|---|---|
| `out/split_log.json`, `out/mask_log.json` | 단계별 건수 |
| `out/knu_error_buckets_valid.csv` | KNU 오류 3갈래 (사전 단어 0개 · 부정어 오처리 · 도메인 단어 부족) |
| `out/final_comparison_human.csv` / `_test.csv` / `_test_copies.csv` | 최종 비교 (사람 라벨 / AI 라벨 / 중복 포함) |
| `out/final_comparison.png` | 부정 F1 막대 (사람 라벨 95% 구간 포함) |
| `out/bias_by_department.csv` / `_region.csv` / `_length.csv` | 편향 점검 |
| `out/final_model.json` | 선정 규칙 적용 결과 (04 스크립트가 읽음) |
| `out/lr_model.joblib` | LR 모델 (LR 점수, 키워드 추출에 사용) |

## 모델 선정 규칙 변경 기록

- 처음 규칙: 사람 라벨 부정 F1 1위, 1·2위 차이의 95% 신뢰구간이 0을 포함하면 AI 라벨 test 순위로 결정.
- 12/2 변경 (KoELECTRA 결과를 본 뒤): AI 라벨 순위는 사이트 AI 점수를 얼마나 따라 하는지를 재는 것이라 최종 선택 기준으로 부적절하다고 판단해, 동점이면 더 단순한 모델(KNU < LR < 큰 모델)을 고르도록 바꿈. 결과를 본 뒤 바꾼 것이므로 보고서에 명시.
- 추가 확인 (라벨링 전에 규칙을 정함): LR과 KoELECTRA의 판정이 갈린 test 리뷰 201건을 추가 라벨링(팀원 125건, Claude 76건; 팀원 대비 일치율 82%, 긍정·부정만 98%, κ 0.96)하고 McNemar 검정 p < 0.05면 더 많이 맞힌 모델을 최종 모델로 함.
- 결과: LR 62 / KoELECTRA 115 (판단 가능 177건), p = 8.3e-05 → 최종 모델 KoELECTRA. 팀원 라벨만으로는 43 / 63, p = 0.064.

