import unittest
import math
from reproduce import ndcg

class MetricTests(unittest.TestCase):
    def test_known_ranks(self):
        self.assertAlmostEqual(ndcg(['a','x','b'],{'a','b'}),(1+.5)/(1+1/math.log2(3)))
    def test_empty_truth(self):
        self.assertEqual(ndcg(['a'],set()),0)
    def test_ideal_and_truncation(self):
        self.assertAlmostEqual(ndcg([str(i) for i in range(20)],{str(i) for i in range(20)}),1)
        self.assertEqual(ndcg([str(i) for i in range(20)],{'15'}),0)

if __name__=='__main__':unittest.main()
