import unittest
from types import SimpleNamespace

import torch

from cdtn.intent import PairHistory,IntentOnly,hard_negatives,balanced_loss
from cdtn.run import parser,build,train_epoch
from cdtn.ranking import replay

class Tiny:
    users = list(range(3))
    items = list(range(101))
    per_day = 1
    width = 86400

    def edges(self,k):
        t = k*self.width
        return torch.tensor([[0,k,3,t],[1,k,1,t],[0,8,2,t],[2,20,3,t+1]])

class IntentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.d = Tiny()

    def test_sparse_exact(self):
        m = IntentOnly(self.d,SimpleNamespace())
        replay(m,self.d,6)
        pop = torch.arange(101)%3
        with torch.no_grad():
            for sign in [1,0,-1]:
                m.pairs.weights.fill_(sign)
                lists = m.top_lists(pop,[(0,0),(1,1),(2,2)],20)
                ref = m.ranking(pop)(torch.arange(3)).argsort(descending=True,stable=True)[:,:20]
                self.assertEqual(lists,ref.tolist())

    def test_prefix(self):
        h = PairHistory(3,101)
        h.reset()
        with self.assertRaises(ValueError):
            h.advance(self.d.edges(1),0,self.d.width)
        h.advance(self.d.edges(0),0,self.d.width)
        with self.assertRaises(ValueError):
            h.advance(self.d.edges(0),0,self.d.width)
        self.assertEqual(h.lookup(torch.tensor([0]),torch.tensor([1]),h.scores()).item(),0)
        rows = self.d.edges(1).repeat(100,1)
        neg,n = hard_negatives(rows,torch.full((len(rows),),99),h,torch.Generator())
        self.assertGreater(n,0)
        for row,i in zip(rows,neg):
            self.assertNotIn(i.item(),rows[rows[:,0]==row[0],1].tolist())

    def test_balanced(self):
        loss = balanced_loss(torch.tensor([1.,1.,1.,3.]),torch.tensor([0,0,0,3]),torch.ones(4))
        self.assertAlmostEqual(loss.item(),2.)

    def test_snapshot_training_and_replay(self):
        for model in ["M0","M1","M2","M3","M4","M5","M6","M7","M8"]:
            with self.subTest(model=model):
                cfg = parser().parse_args(["a","b","--models",model,"--update","snapshot","--dim","8"])
                cfg.model = model
                m = build(self.d,cfg)
                start = [p.detach().clone() for p in m.parameters()]
                train_epoch(m,self.d,torch.optim.Adam(m.parameters()),torch.Generator())
                self.assertEqual(m.optim_stats["steps"],5 if model=="M4" else 6)
                self.assertTrue(any(not torch.equal(a,b) for a,b in zip(start,m.parameters())))
                if hasattr(m,"ranking"):
                    saved = build(self.d,cfg)
                    saved.load_state_dict(m.state_dict())
                    results = []
                    for net in [m,saved]:
                        replay(net,self.d,6)
                        results.append(net.ranking(torch.ones(101))(torch.arange(3)))
                    torch.testing.assert_close(*results)
                    self.assertTrue(torch.isfinite(results[0]).all())
