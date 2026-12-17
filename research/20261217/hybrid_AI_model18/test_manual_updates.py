"""Manual metadata updates must not silently weaken model/data guards."""
import unittest
from unittest.mock import patch
from manual_updates import row_changes, manual_audit
from workflow import verify_future_inputs


class ManualUpdateTests(unittest.TestCase):
    def test_addition_and_correction_are_separate(self):
        changes = row_changes('venue,capacity\na,10\nb,20\n',
                              'venue,capacity\na,12\nc,30\n', ('venue',))
        self.assertEqual(changes['added'], [{'venue':'c','capacity':'30'}])
        self.assertEqual(changes['removed'], [{'venue':'b','capacity':'20'}])
        self.assertEqual(changes['corrected'][0]['before']['capacity'], '10')
        self.assertEqual(changes['corrected'][0]['after']['capacity'], '12')

    def test_legacy_missing_snapshot_is_not_claimed_as_additions(self):
        self.assertEqual(row_changes(None, 'venue,capacity\na,10\n', ('venue',))['classification'],
                         'previous_rows_not_saved')

    def test_conflicting_keys_keep_existing_loader_policy_and_are_reported(self):
        audit = row_changes(None, 'venue,capacity\na,10\na,20\n', ('venue',))
        conflict = audit['conflicting_duplicate_rows'][0]
        self.assertEqual(conflict['selected_first_row']['capacity'], '10')
        self.assertEqual(conflict['ignored_later_row']['capacity'], '20')

    def test_manual_update_passes_but_raw_data_change_fails(self):
        key = '手動_data/master_venue.csv'
        contract = {'manifest':{key:'old','snapshot.csv':'same'}, 'semantic_entry_hashes':{}}
        current = {key:'new','snapshot.csv':'same'}
        with patch('workflow.input_manifest', return_value=current), \
             patch('workflow.read_json',return_value={}), \
             patch('manual_updates.capture_manual',return_value={key:'venue,capacity\na,10\n'}):
            audit = verify_future_inputs(contract)
            self.assertEqual(audit['changes'][key]['evaluation_sha256'],'new')
            self.assertFalse(audit['historical_availability_verified'])
            current['snapshot.csv'] = 'modified'
            with self.assertRaisesRegex(ValueError, 'Frozen inputs changed'):
                verify_future_inputs(contract)

    def test_removal_is_not_a_routine_update(self):
        with patch('manual_updates.capture_manual',return_value={}):
            with self.assertRaisesRegex(ValueError, 'removed'):
                manual_audit({'manifest':{'手動_data/master_venue.csv':'old'}},{})


if __name__ == '__main__':
    unittest.main()
