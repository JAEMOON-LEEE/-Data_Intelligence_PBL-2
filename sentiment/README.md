# 감성 분석 · 시각화/대시보드 파트 (PBL 모듈 #2)

리뷰드 **성형외과·피부과 리뷰**(raw 143,845건, 한국어 전처리본 139,258건)로
**이름 마스킹 → 약한 라벨·분할 → 감성 모델 비교 → 최종 모델 선정 → 전체 리뷰 감성 점수 → 지역·시술 집계 → Streamlit 대시보드**까지 수행한다.

- 감성 모델은 성형외과·피부과를 **합쳐서 학습**한다 (성형외과만으로는 부정 리뷰가 701건뿐)
- 대시보드 요약문: 문제지 '탭별 감성 지도와 요약문 함께 표시'에 맞춰 세 탭 모두 모델 요약을 보여준다. 시술 특화 탭은 지역×대표 시술의 긍정 리뷰 호감 요약, 감성 지도 탭은 지역 핵심 불만 요약(부정 리뷰)과 병원별 요약(`document_summary/results/summary_ko.csv` 의 `review_kobart_summary`), 추이·이벤트 탭은 최근 6개월 부정 리뷰 요약. 요약 모델은 문서요약 최종 선정인 **수정 KoBART**(팀 코드 `FocusDecoder` 그대로 호출, 지역 묶음은 TextRank 중요도 상위 리뷰 40건 입력). 모델이 없을 때는 `--model textrank` 로 TextRank+MMR 3문장을 만들 수 있고, 어떤 모델로 만들었는지는 대시보드에 그대로 표시된다. 사람 이름은 `mask_names.py` 로 가리고 [개인정보] 등이 남은 문장은 뺀다
- 대시보드 탭 (문제지 분석 수준에 맞춤): ① 부위별 병원(매장 수준: 병원×시술 리뷰 만족도 순위 + 병원 요약) ② 지역 특화(브랜드 수준: 지역별 시술 호감 분포, 진료과 버튼) ③ 지역 부정률(지자체 수준: 감성 지도 + 핵심 불만 요약) ④ 추이·이벤트(시간·이벤트 주석 추세 그래프 + 이벤트 불만 요약)
- 부위별 병원 순위: 그 병원에서 그 시술을 언급한 리뷰가 10건 이상인 병원만, 긍정률 95% 신뢰구간 하한(Wilson)으로 순위를 매긴다 (`procedures.hospital_ranking`). 리뷰 98%가 긍정이라 부정률 순으로는 0% 동점이 많고, 몇 건뿐인 100% 가 1위가 되는 것을 막기 위함. 리뷰 반응 기준이며 의료 실력 평가가 아니다
- 시술 특화도·순위는 성형외과·피부과를 **각각 따로** 계산한다. 두 진료과는 다루는 시술이 달라(피부과: 피부/레이저·필러/보톡스·리프팅 위주, 코 0.3%·가슴 0%) 합치면 지역의 진료과 비중이 특화도를 왜곡한다. 진료과 안에서 전국 언급 비중이 2% 미만인 시술은 몇 건만으로 배수가 폭발해 제외한다 (`procedures.MIN_SHARE`)
- 영어 리뷰 233건은 번역(`preprocessed_en_ko.csv` 의 `text_ko`)해서 한국어 리뷰와 함께 쓴다 (12/3 팀 결정). `collection_preprocessing/merge_translated_en.py` 가 번역문에 한국어 전처리(정규화·개인정보 가림·이벤트·Kiwi 형태소)를 적용해 `preprocessed_ko_translated.csv` 를 만들고, 01·04·05 단계가 이 파일을 `preprocessed_ko.csv` 뒤에 붙여 쓴다. 감성은 같은 KoELECTRA 로 판정 (전체 139,042건)
- KoELECTRA 는 12/3 Colab 에서 같은 분할·시드로 다시 학습했고, 검증·테스트 확률이 기존과 소수점까지 같아(최대 차이 0.0) 비교표·최종 선정은 그대로다. 학습된 모델은 이제 노트북이 zip 으로 내려받게 했으니 `sentiment/out/koelectra/` 에 풀어 두면 04 단계가 새 리뷰만 점수 매긴다
- 지역별 시술 특화 분석은 **성형외과 리뷰만** 쓴다 (`04_score_and_aggregate.py` 에서 진료과로 거름)
- 시술 특화도는 **긍정 리뷰만으로** 계산한다: 지역 긍정 시술 리뷰 중 그 시술 언급 비중 ÷ 전국 긍정 시술 리뷰 중 비중. 언급 빈도만 보면 불만이 많은 시술도 '특화'로 잡히기 때문. 예전 빈도 기준 값은 `spec_all` 열에 비교용으로 남긴다 (12/3 기준 16개 시도 대표 시술은 두 방식이 같음)

## 폴더 구조

```
PBL#2/
├─ raw.csv, preprocessed_ko.csv          # 팀 공용 입력 (수집·전처리 담당 산출물)
├─ data/
│  ├─ external/                          # KNU 감성사전, 행정구역 GeoJSON (출처: data/metadata_external.csv)
│  ├─ labeling/                          # 사람 라벨 표본·라벨 (리뷰 원문 포함 → 공개 저장소 제외)
│  └─ processed/                         # 대시보드 입력 (04 스크립트 산출물)
├─ sentiment/
│  ├─ 01_mask_tokens.py                  # [1] 의료진·직원 이름 [이름]으로 가림 → tokens.parquet, text_masked.parquet
│  ├─ 02_make_split.py                   # [2] 약한 라벨(AI 점수) + 토큰열 중복 제거 + 80/10/10 층화 분할
│  ├─ 03_make_label_sample.py            # [3] test셋에서 사람 라벨 표본 400건 추출 (한 번만)
│  ├─ sentiment_comparison.ipynb         # ★ 메인: KNU vs TF-IDF+LR vs 큰 모델 대표, 오류·편향 분석, 선정
│  ├─ sentiment_koelectra.ipynb          # 큰 모델 후보 ① (GPU)
│  ├─ sentiment_kobert.ipynb             # 큰 모델 후보 ② (GPU)
│  ├─ 04_score_and_aggregate.py          # [4] 최종 모델로 전체 리뷰 점수 + 대시보드 집계
│  ├─ 05_summaries.py                    # [5] 탭별 요약문(TextRank+MMR) + 추이 탭 변화 지도 집계
│  ├─ mask_names.py                      # 이름 마스킹 규칙
│  ├─ procedures.py                      # 시술 키워드 사전·태깅·특화도
│  ├─ geo.py / features.py               # 주소→시군구 / 1~2gram 함수
│  └─ out/                               # 분할·예측·결과표·모델
└─ dashboard/app.py
```

## 실행 순서 (sentiment 폴더에서)

```powershell
pip install -r requirements.txt                 # GPU torch 설치법은 파일 안 주석 참고
python 01_mask_tokens.py                        # 이름 마스킹 + 토큰 (~1분)
python 02_make_split.py                         # 라벨·중복 제거·분할 + out/split_log.json (단계별 건수)
# python 03_make_label_sample.py                # 표본은 이미 뽑아 라벨링 시트로 옮김 → 다시 실행하지 않음
# 노트북
#   1) sentiment_comparison.ipynb 0~4번      (KNU, LR — CPU 1분 이내)
#   2) sentiment_koelectra.ipynb             → out/probs/3_koelectra.npz, out/koelectra/   (GPU)
#   3) sentiment_kobert.ipynb                → out/probs/4_kobert.npz,  out/kobert/        (GPU)
#   4) 라벨링 시트 '라벨링' 탭을 CSV로 내려받아 ../data/labeling/human_labels.csv 로 저장
#   5) sentiment_comparison.ipynb 6번부터    → out/final_model.json (선정 결과)
python 04_score_and_aggregate.py                # final_model.json의 모델로 점수·집계 (큰 모델이면 GPU)
python ../document_summary/summary.py prepare ko  # 수정 KoBART 모델 받기 (처음 한 번, 인터넷 필요)
python 05_summaries.py                          # 탭별 요약문: 최종 선정 모델(수정 KoBART)을 지역·시술·기간 묶음에 적용
# python 05_summaries.py --model textrank       # 모델 없이 TextRank+MMR 로 대신 만들기 (~30초)
cd ..
streamlit run dashboard/app.py
```

Colab에서 큰 모델을 돌릴 때는 `out/split_ids.parquet`, `out/text_masked.parquet` 두 파일만 올리면 된다.
모든 난수는 `seed=42`이고, 세 노트북이 같은 `split_ids.parquet`를 읽어 **동일 평가 데이터**가 보장된다.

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
| 중립(4.0~4.5) 제외 | −2,524 |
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

