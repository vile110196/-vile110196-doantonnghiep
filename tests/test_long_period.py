import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from cdtn.ranking import evaluate_days
from cdtn.retailrocket_long import DATES,split_boundaries


class EventLog:
    def __init__(self,frozen):
        self.cfg = SimpleNamespace(frozen=frozen)
        self.initial = torch.zeros(1)

    def eval(self):
        pass

    def reset(self):
        self.observed = []

    def advance(self,edges,start,end):
        self.observed.append(int(edges[0,3]))


class Calendar:
    per_day = width = 1
    train_days = 2
    users = items = (0,1)

    def edges(self,slot):
        return torch.tensor([[0,0,0,slot]])

    def labels(self,day):
        return {day:1} if day!=4 else {}


class TestLongPeriod(unittest.TestCase):
    def test_default_ranges(self):
        _,bounds = split_boundaries(DATES)
        self.assertEqual(bounds,dict(train=(0,95),validation=(95,109),test=(109,137)))
        with self.assertRaises(ValueError):
            split_boundaries((DATES[0],DATES[1],DATES[1],DATES[-1]))

    def test_empty_target_day_advances_history_only_after_cutoff(self):
        def snapshot(model,data,day,counts):
            self.assertEqual(counts.pop.sum().item(),len(model.observed))
            return day,tuple(model.observed)
        with patch("cdtn.ranking.evaluate",side_effect=snapshot):
            rolling = list(evaluate_days(EventLog(False),Calendar(),2,6))
            frozen = list(evaluate_days(EventLog(True),Calendar(),2,6))
        self.assertEqual(rolling,[(2,(0,1)),(3,(0,1,2)),(5,(0,1,2,3,4))])
        self.assertEqual(frozen,[(2,(0,1)),(3,(0,1)),(5,(0,1))])
