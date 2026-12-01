"""CPU mathematical address/ownership invariants; not compiler/runtime proof."""
import unittest

class LogicalGroupMapping(unittest.TestCase):
    def test_every_C_logical_lane_and_column_has_one_owner_in_order(self):
        columns=[];logical_lanes=[];shared_slots=[]
        for physical_thread in range(64):
            warp,lane=divmod(physical_thread,32)
            for partial in range(4):
                logical_thread=physical_thread+64*partial
                logical_lanes.append(logical_thread)
                self.assertEqual(divmod(logical_thread,32),(warp+2*partial,lane))
                # C logical thread: first8 then next2048+8 values, unchanged order.
                first=[logical_thread*8+j for j in range(8)]
                second=[2048+logical_thread*8+j for j in range(8)]
                columns.extend(first+second)
                if lane==0:shared_slots.append(warp+2*partial)
        self.assertEqual(sorted(logical_lanes),list(range(256)))
        self.assertEqual(sorted(columns),list(range(4096)))
        self.assertEqual(sorted(shared_slots),list(range(8)))

if __name__=='__main__':unittest.main()
