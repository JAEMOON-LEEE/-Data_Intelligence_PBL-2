"""공통 특징 함수 (joblib 저장 모델이 import 할 수 있도록 별도 모듈로 분리)."""


def ngrams(tokens):
    result = []                               # 2그램을 담을 빈 목록
    for a, b in zip(tokens, tokens[1:]):      # 바로 옆 토큰과 짝을 하나씩 꺼냄 (a=앞 토큰, b=뒤 토큰)
        result.append(a + "_" + b)            # _로 붙여 2그램을 만들어 추가 (예: 안_아프다)
    return list(tokens) + result              # 1그램(토큰 그대로) + 2그램
