"""Task 1: independent Bernoulli outcomes for homepage banners."""

from numbers import Integral, Real

import numpy as np


class BannerSimulator:
    """An environment whose public interface is n_arms and pull(arm).

    Arm indices are zero-based. True rates are environment configuration,
    not information to pass to a banner-selection algorithm.
    """

    def __init__(self, rates, seed=None):
        try:
            values = list(rates)
        except TypeError as exc:
            raise ValueError("rates must be a non-empty sequence of probabilities") from exc
        if not values or any(
            isinstance(p, (bool, np.bool_))
            or not isinstance(p, Real)
            or not 0 <= p <= 1
            for p in values
        ):
            raise ValueError("rates must contain finite numbers between 0 and 1")
        self._rates = np.array(values, dtype=float, copy=True)
        self._rng = np.random.default_rng(seed)

    @property
    def n_arms(self):
        """Number of banners available to the algorithm."""
        return len(self._rates)

    def pull(self, arm):
        """Show a banner to one new visitor and return 0 or 1."""
        if isinstance(arm, (bool, np.bool_)) or not isinstance(arm, Integral):
            raise TypeError("arm must be an integer index")
        if not 0 <= arm < self.n_arms:
            raise IndexError(f"arm must be between 0 and {self.n_arms - 1}")
        return int(self._rng.random() < self._rates[arm])


if __name__ == "__main__":
    simulator = BannerSimulator([0.02, 0.025, 0.03, 0.04, 0.05], seed=42)
    print(f"Number of banners: {simulator.n_arms}")
    print("Outcomes for 20 visitors seeing banner 4:")
    print([simulator.pull(4) for _ in range(20)])
