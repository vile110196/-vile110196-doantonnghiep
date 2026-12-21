import math
import tempfile
import unittest
from pathlib import Path

import torch

from cdtn.data import Dataset
from cdtn.model import grouped_softmax
from cdtn.prepare import DAY, START, prepare
from cdtn.ranking import evaluate, metrics, recommend, replay
from cdtn.run import MODELS, build, parser, sample, train_epoch


class PurchaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        rows = [
            (1,999,1,"buy",-1),
            (1,11,1,"pv",0),(1,11,1,"pv",0),(1,12,1,"cart",0),
            (2,13,1,"fav",1),(2,13,2,"buy",1),
            (1,11,1,"buy",DAY),(2,11,1,"cart",3*DAY),
            (1,12,1,"pv",6*DAY-1),
            (1,14,1,"buy",6*DAY),(1,15,1,"buy",6*DAY),(1,11,1,"buy",6*DAY),
            (3,11,1,"buy",7*DAY-1),(1,13,1,"buy",7*DAY),
            (2,13,1,"buy",8*DAY),(4,17,1,"buy",9*DAY)]
        raw = root/"rows.csv"
        raw.write_text("".join(f"{u},{i},{c},{b},{START+t}\n" for u,i,c,b,t in rows))
        cls.path = root/"data"
        prepare(raw,cls.path,0)
        cls.data = Dataset(cls.path,24)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def model(self, name="M3", flags=()):
        cfg = parser().parse_args(["a","b","--dim","8",*flags])
        cfg.model = name
        return build(self.data,cfg)

    def test_dates_and_mapping(self):
        d = self.data
        self.assertEqual(d.items.tolist(),[11,12,13])
        self.assertEqual(d.users.tolist(),[1,2])
        self.assertEqual(d.conflicts,1)
        self.assertEqual(d.categories[d.cat[2]],1)
        self.assertEqual(len(d.edges(0)),5)
        self.assertEqual(d.manifest["full"],dict(train=8,validation=4,test=2))
        self.assertEqual(d.labels(6)[(1,0)],{11:0,14:-1,15:-1})
        self.assertIn((3,-1),d.labels(6))
        self.assertEqual(len(d.edges(6)),1)

    def test_metrics(self):
        m = metrics([2,0,1],{0,3},2)
        self.assertAlmostEqual(m["NDCG@2"],1/math.log2(3)/(1+1/math.log2(3)))
        self.assertEqual(m["HR@2"],1)
        self.assertEqual(m["Recall@2"],.5)

    def test_ties_and_unknown(self):
        model = self.model("mf")
        with torch.no_grad():
            model.initial.zero_()
            replay(model,self.data,6)
            rows,_ = recommend(model,self.data,[(1,0),(3,-1)],6)
            self.assertEqual(rows[0][1],[0,1,2])
            self.assertEqual(rows[1][1][0],0)
            score,_ = evaluate(model,self.data,6)
            self.assertAlmostEqual(score["Recall@10"],2/3)
            self.assertEqual(score["target_coverage"],.5)

    def test_no_future_and_inactive(self):
        m = self.model()
        m.reset()
        first = self.data.edges(0)
        with self.assertRaises(ValueError):
            m.advance(first,0,1)
        m.advance(first,0,DAY)
        before = m.memory.clone()
        m.advance(self.data.edges(1),DAY,2*DAY)
        self.assertTrue(torch.equal(before[1],m.memory[1]))
        m.advance(self.data.edges(2),2*DAY,3*DAY)
        self.assertEqual(m.count.sum().item(),6)
        m.reset()
        m.advance(first.flip(0),0,DAY)
        torch.testing.assert_close(before,m.memory)

    def test_softmax(self):
        dst = torch.tensor([0,0,2])
        p = grouped_softmax(torch.tensor([[999.],[999.],[-999.]]),dst,3)
        torch.testing.assert_close(p.flatten(),torch.tensor([.5,.5,1.]))

    def test_negative(self):
        rows = self.data.edges(0)
        a,b = sample(rows,3,torch.Generator().manual_seed(2),5)
        self.assertEqual(len(a),25)
        for u,i in zip(a[:,0],b):
            self.assertNotIn(i.item(),rows[rows[:,0]==u,1].tolist())
        a,_ = sample(rows[:3],2,torch.Generator(),1)
        self.assertEqual(len(a),0)

    def test_replay_and_train(self):
        for name in MODELS:
            with self.subTest(model=name):
                m = self.model(name,["--heads","2","--layers","2","--location","both"])
                if name!="popularity":
                    loss = train_epoch(m,self.data,torch.optim.Adam(m.parameters()),torch.Generator())
                    self.assertTrue(math.isfinite(loss))
                with torch.no_grad():
                    replay(m,self.data,6)
                    before = m.output.clone()
                    self.assertEqual(tuple(before.shape),(5,8))
                    self.assertTrue(torch.isfinite(before).all())
                    other = self.model(name,["--heads","2","--layers","2","--location","both"])
                    other.load_state_dict(m.state_dict())
                    replay(other,self.data,6)
                    torch.testing.assert_close(before,other.output)

    def test_splits_immutable(self):
        d = Dataset(self.path,6)
        m = self.model()
        replay(m,d,6)
        before = m.output.clone()
        d.load("test")
        d.windows[24].zero_()
        replay(m,d,6)
        torch.testing.assert_close(m.output,before)

    def test_readers(self):
        for name in ["early","separate"]:
            m = self.model("M0",["--reader",name,"--cross","--budget","3"])
            m.reader.observe(torch.tensor([[1,1,0,1],[1,0,0,2],[0,0,2,3]]))
            entries,paths = m.reader.select(0)
            self.assertEqual(paths,1)
            self.assertEqual(entries[-1],(1,0,1))
            self.assertLessEqual(len(entries)+paths,3)
            loss = train_epoch(m,self.data,torch.optim.Adam(m.parameters()),torch.Generator())
            self.assertTrue(math.isfinite(loss))

    def test_ablations(self):
        for decay in ("none","behavior","personal","context"):
            m = self.model("M3",["--decay",decay,"--no-time","--no-gate","--no-gru",
                                "--location","message","--fusion","fixed"])
            replay(m,self.data,6)
            self.assertTrue(torch.isfinite(m.output).all())


if __name__ == "__main__":
    unittest.main()
