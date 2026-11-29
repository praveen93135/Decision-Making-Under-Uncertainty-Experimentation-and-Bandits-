"""Run a short, reproducible immediate-feedback demo of all four policies."""

import numpy as np

from banner_simulator import BannerSimulator
from policies import (
    EpsilonGreedyPolicy,
    ThompsonSamplingPolicy,
    UCB1Policy,
    UniformPolicy,
)


def main():
    visitors = 1000
    rates = [0.02, 0.025, 0.03, 0.04, 0.05]
    for policy_class in (
        UniformPolicy, EpsilonGreedyPolicy, UCB1Policy, ThompsonSamplingPolicy
    ):
        simulator = BannerSimulator(rates, seed=42)
        policy = policy_class(simulator.n_arms, seed=123)
        for _ in range(visitors):
            arm = policy.select_arm()
            policy.update(arm, simulator.pull(arm))

        assert policy.pulls.sum() == visitors
        print(f"\n{policy_class.__name__} ({visitors} visitors)")
        print("Banner  Pulls  Conversions")
        for arm in range(policy.n_arms):
            print(f"{arm:6d}  {policy.pulls[arm]:5d}  {policy.conversions[arm]:11d}")

    # Verify both success and failure affect only the selected arm's posterior.
    probe = ThompsonSamplingPolicy(5, seed=123)
    for reward in (1, 0):
        expected_alpha, expected_beta = probe.alpha.copy(), probe.beta.copy()
        expected_alpha[2] += reward
        expected_beta[2] += 1 - reward
        probe.update(2, reward)
        np.testing.assert_array_equal(probe.alpha, expected_alpha)
        np.testing.assert_array_equal(probe.beta, expected_beta)
    print("\nChecks passed: pull totals and selected-arm-only posterior updates.")


if __name__ == "__main__":
    main()
