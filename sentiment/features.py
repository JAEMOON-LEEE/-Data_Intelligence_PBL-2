"""공통 특징 함수 (joblib 저장 모델이 import 할 수 있도록 별도 모듈로 분리)."""


# 토큰 리스트 → 1-gram + 2-gram('a_b') 특성. TF-IDF의 analyzer로 쓴다.
def ngrams(tokens):
    return list(tokens) + [a + "_" + b for a, b in zip(tokens, tokens[1:])]
