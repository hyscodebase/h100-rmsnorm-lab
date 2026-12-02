"""CPU-only prospective schedule tests; fabricated samples are not GPU evidence."""
import copy
import unittest
import contract as c
import protocol as k

class DraftContract(unittest.TestCase):
    def test_false_guard_uses_the_actual_sealed_protocol(self):
        p=copy.deepcopy(k.load_plan());p['registered']=False
        with self.assertRaisesRegex(ValueError,'registered=false'):k.require_registered(p)
    def test_marginal_orders_and_work(self):
        p=c.load_plan()
        for rows in (768,2048):
            first=sum(p['timing']['orders'][str(s)]['row_order'][0]==rows for s in p['timing']['seeds'])
            abba=sum(p['timing']['orders'][str(s)]['backend_order_by_rows'][str(rows)]=='ABBA' for s in p['timing']['seeds'])
            self.assertEqual((first,abba),(3,3))
        for seed in p['timing']['seeds']:
            order=c.period_order(p,seed);self.assertEqual(len(order),8)
            self.assertEqual({x:order.count(x) for x in set(order)},{(m,b):2 for m in (768,2048) for b in 'AB'})
        self.assertEqual(768*c.work(2048,79)['normalized_rows'],2048*c.work(768,79)['normalized_rows'])
    def test_each_size_calibrates_all_six_conditions(self):
        values=[dict(rows=m,backend=b,pool=p,samples=[dict(replay_count=8,cuda_event_seconds=.1 if m==768 else .4,wall_seconds=.11 if m==768 else .41) for _ in range(5)]) for m in (768,2048) for b in 'AB' for p in (1,64,1152)]
        self.assertEqual(c.calibrate(values)['replay_bursts_by_rows'],{'768':300,'2048':75})
        values[0]['samples'][0]['wall_seconds']=float('nan')
        with self.assertRaises(ValueError):c.calibrate(values)

if __name__=='__main__':unittest.main()
