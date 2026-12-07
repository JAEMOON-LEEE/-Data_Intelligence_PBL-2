# DATAWAVE 문서요약

성형외과·피부과 리뷰를 병원별·언어별로 묶어 **TextRank**, **TextRank + MMR**, **리뷰에 미세조정한 KoBART·BART**의 요약을 비교한다. 한국어 4,030곳과 영어 24곳의 병원별 결과를 제공한다. 성능평가에 사용한 병원은 한국어 50곳과 영어 24곳이다.

| 파일 | 내용 |
|---|---|
| [reference_validation_v2/reference_summaries_ko.csv](reference_validation_v2/reference_summaries_ko.csv), [영어](reference_validation_v2/reference_summaries_en.csv) | GPT-6.2-Sol Extra High 참조 요약 v2 두 개 |
| [reference_validation_v2/](reference_validation_v2/) | 언어별 병원 단위 검증 기록, 최초 판정 일치율, 잠긴 참조 파일 해시 |
| [results/summary_ko.csv](results/summary_ko.csv), [영어](results/summary_en.csv) | 병원별 최신 요약 세 가지와 추출 요약의 근거 리뷰 ID·문장 인덱스 |
| [results/evaluation_by_model.csv](results/evaluation_by_model.csv), [병원별 상세표](results/evaluation_by_hospital.csv) | ROUGE-1·2·L·Lsum F1과 AI 원문 대조 오류분석 |
| [summary.py](summary.py) | 참조 검증, 평가 재계산, 모델 준비, 요약 실행 |
| [extract.py](extract.py), [generate.py](generate.py) | TextRank·TextRank+MMR 및 수정 생성 설정 |
| [score.py](score.py), [revalidate.py](revalidate.py), [finalize.py](finalize.py) | ROUGE 계산, v2 참조 및 검증 기록 대조, CSV 입출력 |

## 한국어 통합 요약 최종 선정

번역 리뷰를 반영한 병원 전체, 지역 전체, 지역×대표 시술, 지역별 불만, 이벤트, 병원×시술 요약은 모두 **TextRank+MMR**을 최종 사용한다. 대시보드 표시 열은 `textrank_mmr_summary`다. [통합 결과와 평가](combined_ko/README.md)

## 언어별 병원 요약 실험의 선정 기록

- **한국어 — 수정 KoBART.** 한국어 요약은 구체적 불만 보존과 반복 감소를 우선했다. 평가 50곳에서 TextRank+MMR과 비교해 불만을 전혀 담지 못한 병원은 34곳 중 26곳에서 18곳으로, 반복은 12곳에서 4곳으로 줄었다. ROUGE-Lsum은 0.2207에서 0.2294로 높았다. 근거·의미 오류는 2곳에서 확인됐고, 핵심 경험 누락은 48곳이었다. 최종 결과 열은 `review_kobart_summary`다. [한국어 요약](results/summary_ko.csv)
- **영어 — 수정 BART.** 평가 24곳에서 근거·의미 오류가 0곳이고 핵심 경험 누락이 7곳으로 가장 적었다. ROUGE-Lsum은 0.1876이다. 최종 결과 열은 `amazon_bart_summary`다. [영어 요약](results/summary_en.csv)

최종 모델 표시는 성능을 확인한 뒤 정한 활용 기준을 반영한다. 성능표의 `final_selected=1`은 최종 선정 모델을 뜻한다. `fidelity_first_rank`는 근거·의미 오류 수, 핵심 경험 누락 수, ROUGE-Lsum 순으로 계산한 비교 순위다. [모델별 성능표](results/evaluation_by_model.csv)

## 모델 체크포인트

- 한국어는 [dnrso/koBART_Sum_Review_finetuning](https://huggingface.co/dnrso/koBART_Sum_Review_finetuning)의 리비전 **9e4d718867a56d1b7fbe2d7d441a343b4e06ae72**.
- 영어는 [mabrouk/amazon-review-summarizer-bart](https://huggingface.co/mabrouk/amazon-review-summarizer-bart)의 리비전 **3c299ad0ff9ed17aaff25666a469749f4fea9878**.

PyTorch 가중치는 준비 명령이 Hugging Face에서 내려받고 SHA-256 대조 후 CTranslate2 INT8로 변환한다. 가중치와 변환 설정은 `generate.py`의 `REVIEW_MODELS`, `REVIEW_WEIGHTS`, `FOCUS_SETTINGS`에서 확인할 수 있다. 구체적인 경험이 포함된 리뷰 묶음에서 서로 다른 두 문장을 우선하고, 단순 호평 묶음은 한 문장으로 요약한다.

## 실행

[루트 README의 설치 절차](../README.md#설치)로 Python 3.13 통합 환경을 준비합니다. 아래 명령은 PowerShell의 저장소 루트에서 실행합니다.

```powershell
$python = "./.venv/Scripts/python.exe"
& $python document_summary/summary.py verify-references
& $python document_summary/summary.py evaluate --output-dir run_outputs/evaluation
```

`verify-references`는 두 참조 요약의 SHA-256과 검증 기록, 병원·리뷰 건수, 판정 일치율을 대조합니다. `evaluate`는 공개된 최종 요약과 고정 참조로 병원·모델별 ROUGE 점수 222개를 다시 계산합니다. 한국어는 Kiwi 형태소, 영어는 ROUGE 기본 토큰화·어간 추출을 적용하고 Lsum은 줄바꿈으로 문장 경계를 구분합니다. 기존 AI 원문 대조 판정을 재사용하며, 참조 요약과 오류판정은 사람 미검수 상태입니다.

직접 요약할 때는 로컬 전처리 CSV 경로를 지정합니다. 생성 모델은 처음 사용할 때 준비하며, `prepare`로 두 모델을 먼저 받을 수도 있습니다.

```powershell
& $python document_summary/summary.py prepare both
& $python document_summary/summary.py summarize ko --input collection_preprocessing/preprocessed_ko.csv --output run_outputs/summary_ko.csv
& $python document_summary/summary.py summarize en --input collection_preprocessing/preprocessed_en.csv --output run_outputs/summary_en.csv
```

한국어는 `text_kind=ko_text`의 `review_text`, `morphs_by_sentence`, `content_tokens_by_sentence`를, 영어는 `text_model`을 사용한다. 병원마다 리뷰가 2건 이상이어야 하며, `review_id` 순으로 정렬한다. 특정 병원 1곳은 `--hospital-id`, 빠른 시험 실행은 `--limit`으로 지정한다. 새 요약과 새 평가표는 지정한 결과 경로에 저장된다.

요약·검증 기록에는 리뷰에서 뽑은 문장과 근거 ID가 포함된다.
