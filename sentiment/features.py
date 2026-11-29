"""공통 특징 함수 (joblib 저장 모델이 import 할 수 있도록 별도 모듈로 분리)."""


def ngrams(tokens):
    """표제어 토큰 리스트 → unigram + bigram('a_b') 리스트."""
    return list(tokens) + [a + "_" + b for a, b in zip(tokens, tokens[1:])]
