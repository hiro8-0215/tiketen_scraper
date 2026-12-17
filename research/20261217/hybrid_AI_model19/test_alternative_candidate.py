from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from alternative_candidate import FEATURES, fit, predict, source_features
from endpoint_labels import WINDOWS
from fit_alternative_candidate import ROLES, temporal_issues


class AlternativeCandidateTest(unittest.TestCase):
    def setUp(self):
        self.origin = pd.Timestamp('2026-11-20 12:00:00')

    def test_conditioned_source_and_late_exclusion(self):
        template = dict(event_id='shared-tour', perf_date='2026-12-10', perf_time='12:00',
                        venue='会場', quantity='2', raw_description='アリーナ 同行',
                        delivery_method='', status='listing', observation_state='active',
                        last_observed_at=self.origin, first_observed_at=self.origin - pd.Timedelta(days=1),
                        state_checked_at=self.origin, content_checked_at=self.origin,
                        description_checked_at=self.origin)
        frame = pd.DataFrame([
            dict(template, ticket_id='1', logical_id='1', price='10000'),
            dict(template, ticket_id='2', logical_id='2', price='6000'),
            dict(template, ticket_id='3', logical_id='3', price='4000', perf_time='18:00'),
            dict(template, ticket_id='4', logical_id='4', price='3000',
                 content_checked_at=self.origin + pd.Timedelta(minutes=1)),
        ])
        result = source_features(frame,self.origin).set_index('ticket_id')
        self.assertAlmostEqual(result.loc['1','log_cheaper'], np.log(2))
        self.assertAlmostEqual(result.loc['1','log_inventory'], np.log(3))
        self.assertAlmostEqual(result.loc['3','log_cheaper'], 0.)
        self.assertEqual(result.loc['4','abstain_reason'], 'content_not_known_by_origin')
        self.assertTrue(np.isnan(result.loc['4','log_cheaper']))

    @staticmethod
    def cohort(prefix, one_class=False):
        src = []
        for i in range(100):
            outcome = 0 if one_class else i % 2
            for h in WINDOWS:
                src.append(dict(event_id='t', ticket_id=f'{prefix}{i}', physical=f'{prefix}{i}',
                                text_hash=f'{prefix}{i}', horizon_days=h,
                                days_to_show=20., abstain_reason='', outcome=outcome,
                                group=('t', i%5), **{key: float((i%2)*2+i/100) for key in FEATURES}))
        return pd.DataFrame(src)

    def test_rejects_zero_positives_and_overlapping_split(self):
        one_class = self.cohort('f', one_class=True)
        one_class.loc[one_class.ticket_id.str.endswith('0'), 'outcome'] = -1
        model, report = fit(one_class,self.cohort('c'),self.cohort('d'),
                            temporal_issues=['chronology'])
        self.assertIsNone(model)
        self.assertEqual(report['support']['fit']['1']['1']['rows'], 0)
        self.assertEqual(report['support']['fit']['1']['-1']['rows'], 10)
        self.assertFalse(report['training_performed'])
        self.assertEqual(report['temporal_issues'], ['chronology'])

    def test_temporal_guard_checks_maturity_and_separation(self):
        days = lambda n: pd.Timedelta(days=n)
        periods = {name: SimpleNamespace(start=self.origin+days(7*i), end=self.origin+days(7*i+7))
                   for i,name in enumerate(ROLES)}
        self.assertFalse(temporal_issues(periods))
        periods['fit'].end += days(1)
        periods['development_check'].end -= days(2)
        self.assertEqual(len(temporal_issues(periods)), 2)

    def test_fit_calibrate_and_future_horizon_abstention(self):
        train, cal, dev = [self.cohort(i) for i in ('f','c','d')]
        cal.loc[cal.ticket_id.eq('c0'), 'text_hash'] = 'f0'
        bundle, report = fit(train,cal,dev,temporal_issues=[])
        self.assertTrue(report['training_performed'])
        self.assertFalse(report['adoption_verified'])
        self.assertEqual(report['rows_purged_by_listing_or_text']['calibration'],4)
        self.assertLess(report['development_check']['7']['candidate']['brier'],
                        report['development_check']['7']['training_prevalence']['brier'])
        features = dev.drop_duplicates(['event_id','ticket_id']).iloc[:2].copy()
        features.loc[features.ticket_id.eq('d1'),'days_to_show'] = 4.
        out = predict(bundle,features)
        complete = out.loc[out.ticket_id.eq('d0'),'candidate'].to_numpy()
        self.assertTrue((np.diff(complete)>=0).all())
        self.assertTrue(((complete>=0)&(complete<=1)).all())
        partial = out.loc[out.ticket_id.eq('d1')]
        self.assertEqual(partial.served.tolist(),[True,True,False,False])
        self.assertTrue(partial.loc[~partial.served,'candidate'].isna().all())


if __name__ == '__main__':
    unittest.main()
