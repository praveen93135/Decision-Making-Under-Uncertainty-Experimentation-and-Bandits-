"""Small checks for evaluation arithmetic and reproducible streams."""

import unittest

import numpy as np

from baseline_experiment import POLICIES, RATES, run_policy, summarize


class BaselineTests(unittest.TestCase):
    def test_pointwise_sample_confidence_interval(self):
        mean, lower, upper = summarize(np.array([[1., 2.], [3., 6.]]))
        np.testing.assert_allclose(mean, [2, 4])
        np.testing.assert_allclose(upper - mean, [1.96, 3.92])
        np.testing.assert_allclose(mean - lower, [1.96, 3.92])

    def test_known_arm_sequence(self):
        class CyclingPolicy:
            def __init__(self, n_arms, seed):
                self.pulls = np.zeros(n_arms, dtype=int)

            def select_arm(self):
                return int(self.pulls.sum() % len(self.pulls))

            def update(self, arm, reward):
                self.pulls[arm] += 1

        result = run_policy(CyclingPolicy, {}, 10, 2, np.random.SeedSequence(1))
        expected = np.cumsum(np.tile(RATES.max() - RATES, 2))
        np.testing.assert_allclose(result, np.tile(expected, (2, 1)))

    def test_all_policies_reproduce(self):
        for name, cls, settings in POLICIES:
            with self.subTest(policy=name):
                first = run_policy(cls, settings, 100, 3, np.random.SeedSequence(42))
                second = run_policy(cls, settings, 100, 3, np.random.SeedSequence(42))
                np.testing.assert_array_equal(first, second)
                self.assertFalse(np.array_equal(first[0], first[1]))


if __name__ == "__main__":
    unittest.main()
