"""Fabricated clock-trace corruption fixtures; never measured GPU evidence."""
import copy
import unittest
import audit


def fixture():
    bursts=[];previous=100.
    for index in range(79):
        left=previous+.001;right=left+.05
        bursts.append(dict(index=index,graph_replays=8,cuda_event_seconds=.04,
            start_monotonic_seconds=left,end_monotonic_seconds=right));previous=right
    return dict(pool=1,seed=8301),dict(rows=2048,index=0,backend='A',replay_bursts=79,graph_replays=632,
        bursts=bursts,cuda_event_seconds=sum(b['cuda_event_seconds'] for b in bursts),
        period_start_monotonic_seconds=100.,period_end_monotonic_seconds=previous+.002,
        wall_seconds=previous+.002-100.)


class BurstAudit(unittest.TestCase):
    def test_outer_and_inner_clock_envelopes_remain_distinct(self):
        record,period=fixture();summary,rows=audit.summarize_period(record,period,{768:284,2048:79})
        self.assertEqual(len(rows),79)
        self.assertAlmostEqual(summary['outside_recorded_burst_envelopes_seconds'],.081)
        self.assertAlmostEqual(summary['wall_minus_event_seconds_median'],.01)
        self.assertAlmostEqual(summary['total_cuda_event_seconds'],3.16)

    def test_missing_reordered_or_changed_event_evidence_is_rejected(self):
        for kind in ('missing','reordered','event_sum','out_of_window','work'):
            record,p=fixture()
            if kind=='missing':p['bursts'].pop()
            elif kind=='reordered':p['bursts'][2]['start_monotonic_seconds']=100.
            elif kind=='event_sum':p['bursts'][0]['cuda_event_seconds']+=.01
            elif kind=='out_of_window':p['bursts'][-1]['end_monotonic_seconds']+=1.
            else:p['graph_replays']+=1
            with self.subTest(kind=kind),self.assertRaises(ValueError):audit.summarize_period(record,p,{768:284,2048:79})


if __name__=='__main__':unittest.main()
