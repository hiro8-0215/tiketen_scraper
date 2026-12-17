import unittest
import pandas as pd
from demand_observations import ActiveObservationIndex, label_with_active_evidence


class ActiveDemandTests(unittest.TestCase):
    start = pd.Timestamp('2026-10-01 12:00')

    def poll(self, stamp='2026-10-02T03:30:00Z', **changes):
        return dict({'schema_version':'event_poll_v2', 'api_fetch_complete':True,
                     'event_id':'e', 'observed_at_utc':stamp,
                     'api_active_count':1, 'api_active_ids':['a'],
                     'complete':False, 'identity_uncertain':True}, **changes)

    def final(self, status='sold', when='2026-10-10 12:00'):
        return pd.Series({'status':status,'sold_at':pd.Timestamp(when),
                          'sold_at_source':'transition_observed',
                          'last_observed_at':pd.Timestamp(when),
                          'observation_state':'sold_confirmed' if status=='sold' else 'deleted_confirmed'})

    def test_later_sale_does_not_erase_dated_active_evidence(self):
        index=ActiveObservationIndex([self.poll()],cutoff='2026-10-11')
        self.assertEqual(label_with_active_evidence(None,self.final(),self.start,1,index,'e|ticket:a'),0)
        self.assertEqual(label_with_active_evidence(None,self.final('deleted'),self.start,1,index,'e|ticket:a'),0)

    def test_extending_snapshot_keeps_the_same_observed_active_label(self):
        index=ActiveObservationIndex([self.poll()],cutoff='2026-10-11')
        early=pd.Series({'status':'listing','observation_state':'active',
                         'last_observed_at':pd.Timestamp('2026-10-03')})
        before=label_with_active_evidence(None,early,self.start,1,index,'e|ticket:a')
        after=label_with_active_evidence(None,self.final(),self.start,1,index,'e|ticket:a')
        self.assertEqual((before,after),(0,0))

    def test_no_evidence_still_unknown_and_other_id_event_never_negative(self):
        index=ActiveObservationIndex([self.poll()])
        for key in ['e|ticket:b','other|ticket:a']:
            self.assertEqual(label_with_active_evidence(None,self.final(),self.start,1,index,key),-1)
        self.assertEqual(label_with_active_evidence(None,self.final(),self.start,1),-1)

    def test_no_unbounded_survival_or_future_cutoff_use(self):
        for stamp in ['2026-10-02T02:59:59Z','2026-10-02T05:00:01Z','2026-10-10T03:30:00Z']:
            index=ActiveObservationIndex([self.poll(stamp)])
            self.assertIsNone(index.active_after('e|ticket:a',self.start+pd.Timedelta(days=1)))
        index=ActiveObservationIndex([self.poll()],cutoff='2026-10-02 12:15')
        self.assertIsNone(index.active_after('e|ticket:a',self.start+pd.Timedelta(days=1)))

    def test_unproven_or_inconsistent_polls_rejected(self):
        for changes in [dict(observed_at_utc='2026-10-02 03:30'),dict(api_fetch_complete=False),
                        dict(api_active_count=2),dict(api_active_ids=['a','a'],api_active_count=2),
                        dict(schema_version='old'),dict(observed_at_utc=None)]:
            index=ActiveObservationIndex([self.poll(**changes)])
            self.assertFalse(index.times)

    def test_explicit_alias_mapping_is_event_scoped(self):
        index=ActiveObservationIndex([self.poll()],{'e|ticket:a':'physical:e'},wanted={'physical:e'})
        self.assertIsNotNone(index.active_after('physical:e',self.start+pd.Timedelta(days=1)))

    def test_known_sale_and_conflicting_terminal_are_not_overwritten(self):
        index=ActiveObservationIndex([self.poll()])
        row=self.final(when='2026-10-02 10:00')
        self.assertEqual(label_with_active_evidence(None,row,self.start,1,index,'e|ticket:a'),1)
        row['sold_at_source']='historical_unknown'
        self.assertEqual(label_with_active_evidence(None,row,self.start,1,index,'e|ticket:a'),-1)

    def test_label_export_recovers_dated_active_without_changing_features(self):
        from snapshot_worker import export_missing_labels
        index=ActiveObservationIndex([self.poll()])
        frame=pd.DataFrame({'ticket_id':['a'],'price':[12345],
                            'performance_at':[pd.Timestamp('2026-11-01')]})
        later=pd.DataFrame([self.final()])
        later.index=['e|ticket:a']
        result=export_missing_labels(frame,'demand',[1],later,self.start,
                                     {'a':'e|ticket:a'},active_index=index)
        self.assertEqual(result.state_1d.tolist(),[0])
        self.assertEqual(result.price.tolist(),[12345])

    def test_missing_target_and_event_boundary_stay_unknown(self):
        from snapshot_worker import demand_labels
        index=ActiveObservationIndex([self.poll()])
        frame=pd.DataFrame({'ticket_id':['a'],
                            'performance_at':[self.start+pd.Timedelta(days=1)]})
        later=pd.DataFrame([self.final()]);later.index=['e|ticket:a']
        self.assertEqual(demand_labels(frame,{'a':'e|ticket:a'},later,self.start,1,
                                      active_index=index),[-1])
        self.assertEqual(label_with_active_evidence(None,None,self.start,1,index,'e|ticket:a'),-1)


if __name__ == '__main__':
    unittest.main()
