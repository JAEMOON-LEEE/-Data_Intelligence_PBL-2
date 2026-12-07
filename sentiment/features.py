# 감성 분류 모델과 점수 계산에서 공유하는 토큰 n-gram 특성을 만든다.
"""공통 특징 함수 (joblib 저장 모델이 import 할 수 있도록 별도 모듈로 분리)."""


# 토큰 목록을 모델이 사용할 단일 토큰과 연속 토큰 특성으로 변환한다.
def ngrams(tokens):
    return list(tokens) + [a + "_" + b for a, b in zip(tokens, tokens[1:])]
