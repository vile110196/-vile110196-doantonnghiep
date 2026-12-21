import unittest
import torch

from cdtn.ranking import stable_top
from cdtn.diagnose import score
from cdtn.audit5k import paired_interval


class Test5k(unittest.TestCase):
    def test_exact_topk(self):
        generator = torch.Generator().manual_seed(11)
        for width in (7,50,51,1024):
            raw = torch.randn((17,width),generator=generator)
            for scores in [raw, raw.round(), raw*0]:
                ref = scores.argsort(dim=1,descending=True,stable=True)[:,:50]
                self.assertTrue(torch.equal(stable_top(scores,50),ref))

    def test_nan(self):
        for invalid in (float("nan"),float("-inf"),float("inf")):
            with self.assertRaises(FloatingPointError):
                stable_top(torch.tensor([[1.,invalid,2.]]),1)

    def test_oov_is_still_a_target(self):
        row = score([2,4,6],{2,9})
        self.assertEqual(row["Recall@20"],.5)
        self.assertAlmostEqual(row["NDCG@20"],.6131471927654584)

    def test_bootstrap_uses_paired_users(self):
        base = {("day7",10):[0,0,0],("day8",10):[0,0,0],("day7",11):[0,0,0]}
        other = {k:[0,.5,1] for k in reversed(base)}
        row = paired_interval({"M0":base,"other":other})[1]
        self.assertEqual(row["unique_users"],2)
        self.assertEqual(row["queries"],3)
        self.assertEqual(row["lower"],.5)
        self.assertEqual(row["upper"],.5)
