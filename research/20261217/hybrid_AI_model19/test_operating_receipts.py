import unittest

import pandas as pd

from benchmark_origin import measure
from operating_receipts import SCHEMA, grade, phase_samples


class OperatingReceiptTest(unittest.TestCase):
    def make_packet(self, slot=1, warm=.1):
        x=pd.DataFrame({'slot':slot,'event_id':'one','ticket_id':[str(i) for i in range(100)]})
        models=['demand','alternative','reference_price','conditional_sale_price']
        manifest=dict(slot=slot,source_evidence_sha256='a'*64,
                      forecast_sha256={k+'.joblib':'b'*64 for k in models},
                      operating_measurement=dict(schema=SCHEMA,scope='complete_source_only_forecast',
                          slot=slot,source_evidence_sha256='a'*64,outcomes_read=False,
                          tasks=[k+'.joblib' for k in models],cached_listings=100,
                          warm_seconds=[warm]*5,cold_seconds=2.1,semantic_mode='measured_uncached',
                          semantic_seconds=4.3))
        return manifest,{k:x.copy() for k in models}

    def test_complete_origins_and_missing_are_distinguished(self):
        samples=[phase_samples(*self.make_packet(i),uses_semantics=True) for i in range(1,6)]
        self.assertAlmostEqual(grade(samples)['warm_p95_seconds_per_1000'],1.)
        self.assertTrue(grade(samples)['passes_on_supplied_outcomes'])
        partial=grade(samples[:4]+[None])
        self.assertFalse(partial['passes_on_supplied_outcomes'])
        self.assertEqual(partial['missing_slots'],[5])
        with self.assertRaisesRegex(ValueError,'every prespecified origin'):
            grade(samples+[samples[-1]])
        samples[4]=phase_samples(*self.make_packet(5,1.0),uses_semantics=True)
        self.assertFalse(grade(samples)['passes_on_supplied_outcomes'])

    def test_prohibits_component_and_denominator_substitutions(self):
        m,fs=self.make_packet()
        with self.assertRaisesRegex(ValueError,'Timing must cover'):
            phase_samples(m,{'demand':fs['demand']},uses_semantics=True)
        fs['alternative'].loc[1,'ticket_id']='other'
        with self.assertRaisesRegex(ValueError,'denominator'):
            phase_samples(m,fs,uses_semantics=True)
        m,fs=self.make_packet()
        m['operating_measurement'].update(semantic_mode='no_semantics_in_frozen_recipe',semantic_seconds=0)
        with self.assertRaisesRegex(ValueError,'semantic extraction'):
            phase_samples(m,fs,uses_semantics=True)
        self.assertEqual(phase_samples(m,fs,uses_semantics=False)['semantic_seconds'],0)

    def test_benchmark_rejects_varying_predictions(self):
        values=iter([1,2,1])
        with self.assertRaises(AssertionError):
            measure(lambda:pd.DataFrame({'x':[next(values)]}),2)


if __name__=='__main__':
    unittest.main()
