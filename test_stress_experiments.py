import unittest
import numpy as np
from baseline_experiment import RATES, run_policy, POLICIES
from policies import EpsilonGreedyPolicy, UCB1Policy
from stress_experiments import run_one, SwitchingSimulator


class StressTests(unittest.TestCase):
    def test_zero_delay_matches_original_runner(self):
        condition = dict(rates=RATES.tolist(), delay=0, switch=False)
        for index, (_, cls, settings) in enumerate(POLICIES):
            expected = run_policy(cls, settings, 300, 2, np.random.SeedSequence(123))
            seeds = np.random.SeedSequence(123).spawn(2)
            for run in range(2):
                actual = run_one(index, condition, 300, seeds[run])
                np.testing.assert_array_equal(actual['regrets'], expected[run])

    def test_delay_applies_to_successes_and_failures(self):
        for reward in (0, 1):
            for index in range(4):
                condition = dict(rates=[reward], delay=120, switch=False)
                result = run_one(index, condition, 125, np.random.SeedSequence(1), trace=True)
                np.testing.assert_array_equal(result['rewards'], np.full(125, reward))
                np.testing.assert_array_equal(result['observations_before'][:120], np.zeros(120))
                np.testing.assert_array_equal(result['observations_before'][120:], np.arange(1, 6))
                np.testing.assert_array_equal(result['observed'], [5])
                np.testing.assert_array_equal(result['shown'], [125])
                np.testing.assert_array_equal(result['conversions'], [5 * reward])

    def test_switch_boundary(self):
        simulator = SwitchingSimulator([0, 1], seed=1, switch_after=3)
        self.assertEqual([simulator.pull(0) for _ in range(6)], [0, 0, 0, 1, 1, 1])

    def test_zero_observed_initialization_and_clock(self):
        for cls in (EpsilonGreedyPolicy, UCB1Policy):
            policy = cls(3, seed=1)
            choices = [policy.select_arm() for _ in range(120)]
            self.assertEqual(set(choices), {0, 1, 2})
            self.assertEqual(policy.pulls.sum(), 0)
            policy.update(0, 0)
            self.assertNotIn(0, [policy.select_arm() for _ in range(20)])
            if cls is UCB1Policy:
                self.assertEqual(policy._decisions, 140)


if __name__ == '__main__':
    unittest.main()
