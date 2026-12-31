import unittest
from dataclasses import dataclass
import numpy as np
from final_rim_pass import recover_thin_rims


@dataclass
class Trace:
    row: int
    points: tuple
    votes: int = 10
    uncertain: bool = False


class FinalRimPassTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.full((400, 200), 35, dtype=np.uint8)
        self.traces = [Trace(y, ((20,y),(179,y))) for y in (50,100,150,250,300,350)]
        for trace in self.traces:
            self.gray[trace.row-2:trace.row+3] = 215

    def test_recovers_thin_dim_ridge(self):
        self.gray[199:202] = 59
        traces, rows = recover_thin_rims(self.gray,self.traces,18)
        self.assertEqual(len(traces),7)
        self.assertLessEqual(abs(rows[0]-200),1)

    def test_flat_face_does_not_add_a_line(self):
        self.gray[180:225] = 85
        self.assertEqual(recover_thin_rims(self.gray,self.traces,18)[1],[])

    def test_vetoed_surface_line_cannot_return(self):
        self.gray[199:202] = 59
        self.assertEqual(recover_thin_rims(self.gray,self.traces,18,[200])[1],[])
