import unittest
import torch
from policies.rma import AdaptationActor, HistoryBuffer


class RmaTests(unittest.TestCase):
    def test_history_reset_and_actor(self):
        h=HistoryBuffer(10)
        for _ in range(12): h.append(torch.ones(45),torch.zeros(12))
        self.assertEqual(h.valid,10)
        output=AdaptationActor()(torch.zeros(3,45),h.data.unsqueeze(0).repeat(3,1,1))
        self.assertEqual(tuple(output.shape),(3,12))
        self.assertTrue(torch.isfinite(output).all())
        self.assertLessEqual(float(torch.max(torch.abs(output.detach()))),1.)
        h.reset();self.assertEqual(h.valid,0);self.assertEqual(float(h.data.sum()),0.)
        with self.assertRaises(ValueError):h.append(torch.zeros(44),torch.zeros(12))
