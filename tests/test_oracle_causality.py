import math
import unittest
from pokemon_game.evaluate_oracle_causality import js_divergence


class JensenShannonTests(unittest.TestCase):
    def test_symmetric_bounded_and_zero_for_equal_distributions(self):
        self.assertEqual(js_divergence([.2,.8],[.2,.8]),0)
        self.assertAlmostEqual(js_divergence([1,0],[0,1]),math.log(2))
        self.assertAlmostEqual(js_divergence([.2,.8],[.7,.3]),js_divergence([.7,.3],[.2,.8]))

    def test_invalid_probabilities_fail(self):
        for a,b in [([1,1],[.5,.5]),([-.1,1.1],[.5,.5]),([1],[.5,.5])]:
            with self.subTest(a=a,b=b),self.assertRaises(ValueError):js_divergence(a,b)


if __name__=='__main__':unittest.main()
