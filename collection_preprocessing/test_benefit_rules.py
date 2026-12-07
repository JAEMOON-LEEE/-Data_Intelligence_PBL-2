# 이벤트 혜택을 실제로 받은 표현과 단순 언급을 규칙이 구분하는지 검증한다.
"""Regression checks for actual receipt of benefits mentioned in reviews."""

import unittest

from benefit_rules import rule_benefits


# 여러 표현에 대해 기대하는 혜택 유형을 단위 테스트로 비교한다.
class BenefitReceiptTests(unittest.TestCase):
    def test_inquiry_refusal_or_unused_offer_has_no_benefit(self):
        statements = (
            "할인받지 못했고 무료 시술도 문의만 했어요.",
            "무료 시술을 문의만 했어요. 나중에 유료로 시술을 받았어요.",
            "무료 시술 문의만 하였습니다.",
            "무료 시술 문의드리고 레이저 받았어요.",
            "무료 시술에 대해 물어봤고 레이저도 받았어요.",
            "무료로 레이저 받을 수 있냐고 문의만 드렸어요.",
            "무료 시술을 받았나요?",
            "무료로 레이저를 해주신다고 안내만 받았어요.",
            "무료 시술을 받기로 했지만 예약을 취소했어요.",
            "무료 상담 후 레이저 시술을 받았어요.",
            "무료 상담받고 레이저 시술은 유료로 했어요.",
            "무료로 시술해준다고 해서 상담만 받았어요.",
            "무료 레이저 쿠폰을 받았지만 쓰지 못했어요.",
            "할인 되는지 문의하고 정가로 구매했어요.",
            "쿠폰 적용이 불가해 정가로 결제했어요.",
            "포인트 적립은 안 됐어요.",
            "캐시백을 받을 예정이에요.",
            "사은품을 못 받았어요.",
            "1+1 이벤트를 문의만 했어요.",
        )
        for text in statements:
            with self.subTest(text=text):
                self.assertEqual(rule_benefits(text), set())

    def test_explicitly_received_free_treatment_is_retained(self):
        statements = (
            "무료로 레이저 치료를 받았어요.",
            "무료로 레이저 했어요.",
            "레이저를 무료로 했어요.",
            "무료로 레이저를 해주셨어요.",
            "처음에는 무료 시술을 문의했고, 방문해서 무료 시술을 받았어요.",
            "처음엔 무료 상담만 했고 오늘은 레이저를 무료로 받았어요.",
            "무료 안내만 하고 나중에 무료로 레이저 받았어요.",
            "수술 뒤 무료 광선 치료까지 제공해 주셨어요.",
        )
        for text in statements:
            with self.subTest(text=text):
                self.assertEqual(rule_benefits(text), {"무료시술·관리"})

    def test_only_refused_benefit_is_excluded_from_mixed_review(self):
        statements = (
            ("할인은 못 받았지만 무료 관리는 받았어요.", {"무료시술·관리"}),
            ("할인은 받을 수 없었는데 무료 시술은 받았어요.", {"무료시술·관리"}),
            ("할인 못 받았고무료 레이저는 받았어요.", {"무료시술·관리"}),
            ("쿠폰을 못 썼는데 무료 레이저는 받았어요.", {"무료시술·관리"}),
            ("할인이 안 된대서 모바일 쿠폰을 썼어요.", {"할인쿠폰"}),
            ("무료 관리 해주셨고 할인은 안 됐어요.", {"무료시술·관리"}),
            ("할인 못 받았는데 포인트는 적립됐어요.", {"포인트·적립금"}),
            ("할인쿠폰은 쓰지 못했지만 할인 가격으로 결제했어요.", {"가격할인·특가"}),
            ("할인을 못 받았어요. 대신 사은품은 주셨어요.", {"사은품·경품"}),
            ("할인가로 결제했고 무료로 관리 받았어요.", {"가격할인·특가", "무료시술·관리"}),
            ("쿠폰을 써서 할인받았어요.", {"가격할인·특가", "할인쿠폰"}),
        )
        for text, expected in statements:
            with self.subTest(text=text):
                self.assertEqual(rule_benefits(text), expected)


if __name__ == "__main__":
    unittest.main()
