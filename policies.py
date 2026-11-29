"""Banner policies using only observed rewards, with independent RNGs.

Call update only when an outcome is revealed. pulls counts revealed outcomes,
not pending exposures. Unobserved arms remain eligible for initialization.
"""

from numbers import Integral, Real

import numpy as np


class _Policy:
    def __init__(self, n_arms, seed=None):
        if (
            isinstance(n_arms, (bool, np.bool_))
            or not isinstance(n_arms, Integral)
            or n_arms < 1
        ):
            raise ValueError("n_arms must be a positive integer")
        self.n_arms = int(n_arms)
        self.pulls = np.zeros(self.n_arms, dtype=np.int64)
        self.conversions = np.zeros(self.n_arms, dtype=np.int64)
        self._rng = np.random.default_rng(seed)

    def update(self, arm, reward):
        """Record one observed binary reward for a zero-based arm index."""
        if isinstance(arm, (bool, np.bool_)) or not isinstance(arm, Integral):
            raise TypeError("arm must be an integer index")
        if not 0 <= arm < self.n_arms:
            raise IndexError(f"arm must be between 0 and {self.n_arms - 1}")
        if not isinstance(reward, Real) or reward not in (0, 1):
            raise ValueError("reward must be 0 or 1")
        self.pulls[arm] += 1
        self.conversions[arm] += int(reward)

    def _random_argmax(self, values):
        return int(self._rng.choice(np.flatnonzero(values == np.max(values))))

    def _untried_arm(self):
        untried = np.flatnonzero(self.pulls == 0)
        return int(self._rng.choice(untried)) if untried.size else None


class UniformPolicy(_Policy):
    """Choose independently and uniformly on every visit."""

    def select_arm(self):
        return int(self._rng.integers(self.n_arms))


class EpsilonGreedyPolicy(_Policy):
    """Try all arms once, then explore with fixed probability epsilon."""

    def __init__(self, n_arms, epsilon=0.1, seed=None):
        super().__init__(n_arms, seed=seed)
        if not isinstance(epsilon, Real) or not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be a finite number between 0 and 1")
        self.epsilon = float(epsilon)

    def select_arm(self):
        arm = self._untried_arm()
        if arm is not None:
            return arm
        if self._rng.random() < self.epsilon:
            return int(self._rng.integers(self.n_arms))
        return self._random_argmax(self.conversions / self.pulls)


class UCB1Policy(_Policy):
    """Use the decision number for t and revealed outcome counts for n."""

    def __init__(self, n_arms, seed=None):
        super().__init__(n_arms, seed=seed)
        self._decisions = 0

    def select_arm(self):
        self._decisions += 1
        arm = self._untried_arm()
        if arm is not None:
            return arm
        t = self._decisions
        scores = self.conversions / self.pulls + np.sqrt(
            2 * np.log(t) / self.pulls
        )
        return self._random_argmax(scores)


class ThompsonSamplingPolicy(_Policy):
    """Independent Beta(1, 1) priors with Bernoulli observations."""

    def __init__(self, n_arms, seed=None):
        super().__init__(n_arms, seed=seed)
        self.alpha = np.ones(self.n_arms)
        self.beta = np.ones(self.n_arms)

    def select_arm(self):
        return self._random_argmax(self._rng.beta(self.alpha, self.beta))

    def update(self, arm, reward):
        super().update(arm, reward)
        self.alpha[arm] += int(reward)
        self.beta[arm] += 1 - int(reward)
