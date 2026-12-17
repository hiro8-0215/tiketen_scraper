import unittest
import pandas as pd
from coverage_diagnostics import audit_event_coverage, invalid_inventory_reasons
from observation import covered


class CoverageDiagnosticTests(unittest.TestCase):
    def polls(self):
        return [{'event_id':'e','complete':True,'observed_at':str(t)}
                for t in pd.date_range('2026-10-27', '2026-10-28', freq='h')]

    def test_diagnostic_agrees_with_existing_certification(self):
        records = self.polls()
        for selected in [records, records[:4]+records[8:], records[:-1], []]:
            report = audit_event_coverage(selected, 'e', '2026-10-27', '2026-10-28')
            self.assertEqual(report['inventory_certified'], covered(selected, 'e',
                             pd.Timestamp('2026-10-27'), pd.Timestamp('2026-10-28'), purpose='inventory'))

    def test_gap_is_not_silently_repaired(self):
        records = self.polls()
        report = audit_event_coverage(records[:4]+records[8:], 'e', '2026-10-27', '2026-10-28')
        self.assertFalse(report['inventory_certified'])
        self.assertEqual(report['valid_inventory']['gaps_over_limit'][0]['hours'], 5)

    def test_present_but_invalid_polls_are_distinguished_from_missing_polls(self):
        record = {'schema_version':'event_poll_v3','event_id':'e','observed_at':'2026-10-27',
                  'api_fetch_complete':True,'api_active_ids':['x'],'api_active_count':1,
                  'api_ticket_keys':['shareCode','status','pricePerTicket','quantity']}
        self.assertEqual(invalid_inventory_reasons(record), ['required_api_fields_missing'])
        report = audit_event_coverage([record], 'e', '2026-10-27', '2026-10-28')
        self.assertEqual(report['all_recorded_polls']['observations_in_window'], 1)
        self.assertEqual(report['valid_inventory']['observations_in_window'], 0)

    def test_bad_timestamp_is_explicitly_reported(self):
        report = audit_event_coverage([{'event_id':'e','observed_at':'bad'}], 'e',
                                     '2026-10-27','2026-10-28')
        self.assertEqual(report['malformed_timestamps'], 1)
        self.assertFalse(report['inventory_certified'])
