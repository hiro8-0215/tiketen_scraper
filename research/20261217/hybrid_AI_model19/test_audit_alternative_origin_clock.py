import unittest

import pandas as pd

from alternative_candidate import REQUIRED_CONDITIONS
from audit_alternative_origin_clock import summarize_labels, summarize_source
from endpoint_labels import WINDOWS


class OriginClockSensitivityTests(unittest.TestCase):
    def test_condition_count_keeps_late_and_unverified_separate(self):
        known = {f'{term}_known':True for term in REQUIRED_CONDITIONS} | {'public_ask_known':True}
        inputs = pd.DataFrame([
            dict(known,days_to_show=8,abstain_reason=''),
            dict(known,days_to_show=7,abstain_reason=''),
            dict(known,days_to_show=8,abstain_reason='content_not_known_by_origin'),
            dict(known,days_to_show=8,abstain_reason='content_not_known_by_origin',seat_tier_known=False),
            dict(known,days_to_show=8,abstain_reason='source_price_or_conditions_unverified',handover_timing_known=False),
        ])
        report = summarize_source(inputs)
        self.assertEqual(report['by_horizon']['7'],dict(source_rows=4,
            all_terms_usable_before_outcomes=1,all_terms_present_but_clock_late=1))
        self.assertEqual(report['by_horizon']['5']['all_terms_usable_before_outcomes'],2)
        self.assertEqual(report['missing_terms_in_clock_eligible_rows']['handover_timing_known'],1)
        self.assertEqual(report['missing_terms_in_clock_eligible_rows']['seat_tier_known'],0)

    def test_unverified_outcome_is_not_a_negative_or_purchase_input(self):
        labels = pd.DataFrame([dict(horizon_days=h,outcome=y,prefix_certified_for_buy_proxy=y==0)
                               for h in WINDOWS for y in (-1,0,1)])
        evidence = {'poll_covered_events':{str(h):1 for h in WINDOWS},
                    'reasons':{str(h):{} for h in WINDOWS}}
        names = ('known_negative','known_positive','unknown','eligible_for_buy_proxy')
        for recorded in summarize_labels(labels,evidence).values():
            self.assertEqual([recorded[k] for k in names],[1,1,1,1])


if __name__ == '__main__':
    unittest.main()
