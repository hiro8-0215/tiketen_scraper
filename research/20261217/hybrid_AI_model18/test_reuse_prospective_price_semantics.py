from unittest import TestCase

from reuse_prospective_price_semantics import combine


class PriceSemanticReuseTests(TestCase):
    def test_sealed_value_and_availability_are_never_overwritten(self):
        failed = {'semantic_available': 0}
        self.assertEqual(combine(['sealed', 'checkpoint', 'legacy', 'absent'],
                                 {'sealed': failed}, {'sealed': 3, 'legacy': 4, 'unrequested': 5},
                                 {'sealed': 6, 'checkpoint': 7}),
                         {'sealed': failed, 'checkpoint': 7, 'legacy': 4})
