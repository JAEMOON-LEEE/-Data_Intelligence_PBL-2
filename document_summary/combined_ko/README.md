# 번역 리뷰를 반영한 성형외과·피부과 요약

**한국어 통합 요약 6종의 최종 모델은 TextRank+MMR이다.** 요약 CSV의 표시 문구는 `textrank_mmr_summary`에 있다. 근거 리뷰 ID와 문장 순번은 병원 전체 파일의 `textrank_mmr_review_id_sentence_index`, 나머지 통합 요약과 혜택별 요약의 `textrank_mmr_evidence`에서 확인할 수 있다.

화면에는 `textrank_mmr_summary`에 내용이 있는 행을 표시한다. CSV의 `default_model`은 결과 파일 생성 당시 설정이다. 빈 요약의 사유는 `summary_status`에서 확인한다.

| 상태 | 화면에 표시할 의미 |
|---|---|
| `no_reviews` | 해당 기간·조건의 리뷰 0건 |
| `no_eligible_evidence` | 해당 조건의 리뷰는 있으나 요약할 수 있는 직접 근거 문장이 없음 |
| `generation_failure` | 수정 KoBART 생성문이 원문 대조 기준을 충족하지 못함. 이 행에도 TextRank+MMR 요약이 있어 `textrank_mmr_summary`를 그대로 표시한다. |

## 네 탭에 연결할 파일

| 탭 | 요약 파일 | 집계와 연결 방법 |
|---|---|---|
| 부위별 병원 | [병원 전체](results/summary_hospital.csv), [병원×시술 호평](results/summary_hospital_procedure.csv) | 전체 소개는 `hospital_id`, 시술별 순위와 호평은 [병원×시술 집계](aggregates/hospital_procedure.csv)의 `key`로 연결한다. 순위 옆에 시술 리뷰 수와 비부정 건수를 함께 표시한다. |
| 지역별 특화 | [지역 전체](results/summary_region.csv), [지역×대표 시술 호평](results/summary_region_procedure.csv) | [지역별 전체 집계](aggregates/region.csv)와 [대표 시술 집계](aggregates/regional_procedure.csv)를 각 파일의 `key`로 연결한다. [전국 대비 지역 시술 비중](aggregates/specialization_by_procedure.csv)은 `region_path`, `dept_scope`, `procedure`로 조회한다. |
| 지역별 부정률 | [최근 6개월 지역 불만](results/summary_region_negative.csv) | [부정률 집계](aggregates/negative.csv)의 `key`로 연결한다. 분모는 해당 지역·진료과·기간에 기존 감성 판정이 있는 한국어 리뷰 수다. 2026년 6월 1일부터 11월 30일까지 작성한 리뷰를 사용했다. |
| 추이·이벤트 | [혜택별 요약](results/summary_event_benefit.csv) | 화면은 `benefit_type`으로 실제로 받은 혜택 7종의 요약을 선택한다. 월별 부정률은 `data/processed/agg_dept_month.parquet`와 `agg_proc_month.parquet`, 월별 혜택 건수는 `events_month.parquet`에서 읽는다. 진료과별 최고·최저 부정률은 [추이 주석 CSV](results/summary_trend_annotations.csv)를 사용한다. |

지도 경계는 [주소와 행정구역 코드 대응표](aggregates/region_boundary_crosswalk.csv)의 2018년 코드로 연결한다. 자료에 나타난 서로 다른 지역 경로는 209개다. 시·도 15개, 시 71개, 군 16개, 구 107개에 해당한다. 12개 경로는 한 지역에 여러 옛 경계 코드가 대응한다. 예를 들어 창원시는 5개 하위 경계로 나뉜다. 같은 지역의 수치를 이 경계마다 표시한 뒤 다시 합산하면 리뷰 수가 부풀려진다. 총계를 구할 때는 행정구역 수준과 진료과 범위 하나를 선택하고, 지역 키별로 한 번만 집계한다.

## 최종 결과 건수

| 묶음 | 집계 행 | 최종 TextRank+MMR 요약 | 리뷰·직접 근거 부족 | 수정 KoBART 요약 |
|---|---:|---:|---:|---:|
| 병원 전체 | 4,032 | 4,032 | 0 | 4,032 |
| 지역 전체 | 570 | 570 | 0 | 570 |
| 지역×대표 시술 호평 | 570 | 334 | 236 | 329 |
| 최근 6개월 지역 불만 | 570 | 411 | 159 | 408 |
| 이벤트 리뷰 | 188 | 61 | 127 | 61 |
| 병원×시술 호평 | 3,273 | 1,993 | 1,280 | 1,952 |
| **합계** | **9,203** | **7,401** | **1,802** | **7,352** |

이벤트 188행은 연속된 187개월과 최근 6개월 통합 1행이다. 유형별 집계가 겹치므로 전체 행 수는 서로 다른 병원 수나 리뷰 수와 구분한다.

[최종 검증 기록](release_checks.json)에는 여섯 결과 파일의 SHA-256, 입력 모집단, 세 모델의 후보 원문 대조 결과와 평가표 재집계 결과가 들어 있다. [오류 판정 검증 기록](evaluation/error_audit_verification.json)에서는 병원 전체 이외의 다섯 유형에 대해 실제 원문을 전부 검토한 묶음과 표본을 검토한 묶음을 구분한다.

## 어떤 리뷰를 사용했나

| 분석 | 입력 범위 |
|---|---|
| 병원 전체, 지역 전체, 이벤트 리뷰 | 한국어 본문 138,809건과 한국어로 번역한 영어 리뷰 233건을 합친 139,042건에서 각 조건을 적용했다. 번역 리뷰에는 원래의 리뷰 ID·병원·작성일을 연결했다. |
| 지역 대표 시술, 지역 부정률·불만, 병원×시술 순위·호평 | 한국어 본문 138,809건에 팀이 기존에 산출한 KoELECTRA 확률을 연결했다. `prob_neg >= 0.5`가 부정이다. 분석별 모집단은 [별도 표](aggregates/analysis_populations.csv)에 있다. |

병원 전체는 본문 리뷰 2건 이상인 4,032곳이다. 이전 결과의 입력과 본문이 같은 3,836곳은 결과를 재사용했다. 번역문이 추가된 기존 194곳과 새로 기준을 충족한 2곳에는 세 모델을 다시 실행했다. 병원 요약은 최대 두 문장이다.

지역 특화도는 해당 진료과에서 **지역의 시술 언급 비중을 같은 진료과 전국 비중으로 나눈 값**이다. 각각의 분모는 시술 태그가 있는 비부정 리뷰 수다. 통합 병원×시술 집계는 시술 리뷰 5건 이상을 대상으로 비부정률의 95% 윌슨 신뢰구간 하한을 계산했다. 현재 대시보드 순위는 별도 공개 집계 `data/processed/agg_hosp_proc.parquet`에서 해당 시술 리뷰 10건 이상인 병원을 보여 준다. 두 값은 수집된 리뷰의 분포를 나타낸다. 같은 시술을 언급하고 명시적으로 호평하는 근거 문장이 있을 때 요약을 제공한다. 한 건의 방문이나 상담 경험을 병원의 임상 성과로 일반화하지 않도록 근거 건수와 함께 읽는다.

[이벤트 리뷰 요약](results/summary_event.csv)과 [이벤트 집계](aggregates/event.csv)는 이벤트를 언급한 리뷰를 대상으로 한 이전 분석 결과다. 감성과 관계없이 고유 리뷰 ID로 집계했다. 187개월의 월별 합계는 2,225건(기타 1,421건, 할인 438건, 프로모션 366건)이며, 이 가운데 최근 완료 6개월은 1,797건이다. 현재 대시보드는 실제로 받은 혜택 7종의 건수와 별도 혜택 요약을 표시한다. 하나의 리뷰가 여러 혜택을 받았으면 유형별 집계에 각각 포함된다.

## 원문과 평가를 확인하는 법

- 집계를 재실행하면 `manifests`에 그룹별 요약 입력 목록이 생성된다. `source_review_ids_sha256`로 비교 대상이 된 리뷰를 대조한다. 긴 지역 묶음은 여러 병원과 주제에서 대표 후보 문장 최대 96개를 고른다. 두 추출 모델과 수정 KoBART 모두 이 공통 후보를 사용한다. 생성 모델은 후보를 입력 길이에 맞게 나눠 처리한다. `input_review_count`는 대상 리뷰 수, `encoder_review_count`는 실제로 인코딩한 고유 리뷰 수다. 세 모델별 `*_input_sha256`에는 공통 후보의 리뷰 ID·문장 순번·본문을 대조할 수 있는 해시가 있다. 이벤트는 해당 기간 모든 이벤트 리뷰가 실제로 입력됐는지도 별도 검사한다.
- 추출 요약은 원문 문장에 대응하는 리뷰 ID를 기록한다. 저장된 줄바꿈 하나가 분리된 문장 사이의 경계다. 한 문장 안에 직접 인용한 발언은 원래의 문장부호를 유지한다. 생성문 근거는 모델이 참고한 리뷰 범위 또는 대조된 후보 문장이다. 한 환자의 경험과 지역 여러 병원의 공통 경향은 근거 건수에 맞게 해석한다.
- 시술 태그에는 여러 세부 시술이 포함된다. 예를 들어 ‘필러/보톡스’로 집계한 리뷰 중에는 리쥬란만 언급한 사례도 있다. 실제 시술을 설명할 때는 근거 리뷰에 명시된 이름을 사용한다. 수술을 원했다는 말, 상담·예약, 시술 뒤 체감한 변화를 구분한다.
- [평가 표본](evaluation/samples/)은 병원 전체 50개, 지역 전체 60개, 나머지 네 종류 각 30개다. 참조 작성에서는 비교 모델의 출력을 숨겼다. 장문의 지역 묶음은 병원·주제별로 분산한 원문 표본과 전체 주제 언급 집계를 사용한다. 이벤트 참조는 전체 이벤트 원문을 구간별로 검토한다. 참조마다 검토한 리뷰 수, AI 모델과 검토 근거를 기록한다. **AI 작성·AI 검토, 사람 미검수**다.
- 입력이 같았던 병원 49곳의 참조는 기존 GPT-6.2-Sol(xhigh) 검증본이다. 새 참조 작성·검증에는 GPT-6.2-Astra 및 실행 환경에서 사용 가능한 GPT-6.1-Sol(xhigh)을 사용했다. [확정 참조](evaluation/results/reference_summaries.csv)의 `authoring_model`, `verification_model`, `verification_label`에서 각각 확인할 수 있다. 과거 기록에는 검토자 이름 AI-C만 남은 경우도 있다.
- 확정 결과의 [종류별 성능표](evaluation/results/evaluation_by_type.csv)는 같은 종류 안에서 평가 묶음을 동일 가중한다. [전체 성능표](evaluation/results/evaluation_overall.csv)는 여섯 종류를 동일 가중한다. 한국어 형태소를 기준으로 ROUGE-1·2·L·Lsum F1을 계산한다. [묶음별 평가](evaluation/results/evaluation_by_group.csv)에는 원문에 없는 사실, 주체·의미 반전, 핵심 누락, 반복을 기록한다. 생성 결과가 비면 ROUGE는 0이다.

| 모델 | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum |
|---|---:|---:|---:|---:|
| TextRank | 0.3103 | 0.0979 | 0.2148 | 0.2590 |
| TextRank+MMR | 0.3155 | 0.0976 | 0.2148 | 0.2608 |
| 수정 KoBART | 0.2821 | 0.0892 | 0.1924 | 0.2395 |

TextRank+MMR은 전체 ROUGE-Lsum이 **0.2608**로 가장 높았다. 평가 표본 230개에서 근거 없는 내용은 14개, 주체·의미 반전은 0개, 핵심 누락은 131개, 반복은 18개였다. TextRank의 핵심 누락은 136개, 반복은 29개였다. 병원 전체에서는 수정 KoBART가 ROUGE-Lsum 0.2286, 병원×시술 호평에서는 TextRank가 0.3855로 해당 유형에서 가장 높았다. 여섯 유형의 종합 결과와 원문 대조 오류를 기준으로 대시보드 4개 탭에 같은 모델을 적용한다. [유형별 성능과 오류](evaluation/results/evaluation_by_type.csv)

## 클론 후 평가 재현

[루트 README의 설치 절차](../../README.md#설치)로 Python 3.13 통합 환경을 준비한다. 저장소 루트에서 공개 요약·참조 CSV 230개 묶음의 ROUGE 점수 690개와 고정 AI 오류 판정을 다시 집계해 기존 결과와 대조한다.

```powershell
$python = "./.venv/Scripts/python.exe"
& $python document_summary/combined_ko/score_combined.py --verify-published
```

## 팀 입력으로 요약·집계 재생성

- 아래 명령은 **기존 실험의 고정 입력**을 대상으로 한다. `$inputDir`에는 `raw.csv`, `preprocessed_ko.csv`, `preprocessed_en.csv`, `preprocessed_en_ko.csv`를 둔다. 한국어 입력으로는 이전 15열 스키마와 이벤트 분류(기타·할인·프로모션)를 쓴 CSV가 필요하다. [입력 기록](corpus_manifest.json)의 SHA-256으로 파일을 확인한다. 현재 한국어 전처리기의 23열 출력으로 이 명령을 실행하면 추가 혜택 열에서 CSV 쓰기 오류가 발생한다. 현재 전처리본은 [병원별 요약 명령](../README.md#실행)의 입력으로 사용할 수 있다.
- 집계는 원래 사용한 팀 저장소 커밋 `1c29291c8c8008cccde03533b13b03d48a6e0c8e`의 감성 예측과 시술 사전을 사용한다. 최신 팀 브랜치의 감성 결과와 시술 사전은 이후에 갱신됐다. 아래처럼 커밋을 별도 작업 트리로 꺼내 사용한다. `koelectra_all.parquet`의 SHA-256은 `4bcce5b7f56dcee4c253409a222f8e9bf9966bb73dfd27b4fa84702a3b241b19`다.
- 한국어 생성에는 리뷰로 미세조정한 `dnrso/koBART_Sum_Review_finetuning`의 고정 리비전 `9e4d718867a56d1b7fbe2d7d441a343b4e06ae72`를 사용한다. 이전 병원 결과는 상위 폴더의 기존 `summary_ko.csv`와 [병원 근거 ID·해시](baseline_kobart_evidence.csv)를 사용한다.

```powershell
$scripts = "document_summary/combined_ko"
$inputDir = "C:/path/to/team-inputs"
$teamRepo = "../datawave-summary-baseline"
git fetch origin 1c29291c8c8008cccde03533b13b03d48a6e0c8e
git worktree add --detach $teamRepo FETCH_HEAD
& $python "$scripts/hospital.py" corpus --input-dir $inputDir
& $python "$scripts/hospital.py" summarize
& $python "$scripts/hospital.py" verify
& $python "$scripts/groups.py" --team-repo $teamRepo --input-dir $inputDir
& $python "$scripts/group_models.py"
& $python "$scripts/recover_groups.py"
& $python "$scripts/verify_group_models.py"
& $python "$scripts/verify_release.py" --team-repo $teamRepo --stage release
```

재생성 과정에서 생성되는 합본·그룹별 원문 자료·체크포인트는 로컬에 둔다. 참조를 새로 작성하거나 AI 오류 판정을 다시 수행하는 코드는 팀 내부의 원문·검토 기록과 Codex 환경을 사용한다. 공개 성능표를 재현할 때는 저장된 참조 요약과 오류 판정을 고정한다.
