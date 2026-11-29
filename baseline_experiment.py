"""Task 4: stationary, immediate-feedback cumulative expected regret."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from banner_simulator import BannerSimulator
from policies import (
    UniformPolicy, EpsilonGreedyPolicy, UCB1Policy, ThompsonSamplingPolicy,
)

RATES = np.array([0.02, 0.025, 0.03, 0.04, 0.05])
POLICIES = (
    ("Uniform A/B/n", UniformPolicy, {}),
    ("Epsilon-greedy (epsilon=0.1)", EpsilonGreedyPolicy, {"epsilon": 0.1}),
    ("UCB1", UCB1Policy, {}),
    ("Thompson Sampling", ThompsonSamplingPolicy, {}),
)


def run_policy(policy_class, settings, horizon, runs, seed):
    """Return one cumulative regret trajectory per independent run."""
    regrets = np.empty((runs, horizon))
    gaps = RATES.max() - RATES
    for run, run_seed in enumerate(seed.spawn(runs)):
        simulator_seed, policy_seed = run_seed.spawn(2)
        simulator = BannerSimulator(RATES, seed=simulator_seed)
        policy = policy_class(simulator.n_arms, seed=policy_seed, **settings)
        total = 0.0
        for t in range(horizon):
            arm = policy.select_arm()
            policy.update(arm, simulator.pull(arm))
            total += gaps[arm]
            regrets[run, t] = total
        assert policy.pulls.sum() == horizon
        if (run + 1) % 50 == 0:
            print(f"  {run + 1}/{runs} runs complete", flush=True)
    assert np.isfinite(regrets).all()
    assert (regrets[:, 0] >= 0).all()
    assert (np.diff(regrets, axis=1) >= 0).all(), "Regret decreased"
    return regrets


def summarize(regrets):
    mean = regrets.mean(axis=0)
    half_width = 1.96 * regrets.std(axis=0, ddof=1) / np.sqrt(len(regrets))
    return mean, mean - half_width, mean + half_width


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, default=10_000)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42, help="master seed")
    parser.add_argument("--output-dir", type=Path, default=Path("baseline_results"))
    args = parser.parse_args()
    if args.horizon < 1 or args.runs < 2 or args.seed < 0:
        parser.error("horizon must be >= 1, runs >= 2, and seed >= 0")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Hierarchy: master -> policy -> run -> simulator/policy RNG.
    seeds = np.random.SeedSequence(args.seed).spawn(len(POLICIES))
    visitors = np.arange(1, args.horizon + 1)
    fig, ax = plt.subplots(figsize=(10, 6))
    rows, curves, trajectories = [], [], {}
    uniform_check = None
    for index, ((name, cls, settings), seed) in enumerate(zip(POLICIES, seeds)):
        print(f"Running {name}...", flush=True)
        regrets = run_policy(cls, settings, args.horizon, args.runs, seed)
        mean, lower, upper = summarize(regrets)
        trajectories[cls.__name__] = regrets
        rows.append([name, float(mean[-1]), float(lower[-1]), float(upper[-1])])
        curves.extend(zip([name] * args.horizon, visitors, mean, lower, upper))
        line, = ax.plot(visitors, mean, label=name)
        ax.fill_between(visitors, lower, upper, color=line.get_color(), alpha=0.2)
        if index == 0:
            expected = args.horizon * (RATES.max() - RATES.mean())
            theoretical_se = np.sqrt(args.horizon * np.var(RATES) / args.runs)
            uniform_check = {
                "theoretical_final_regret": float(expected),
                "observed_final_regret": float(mean[-1]),
                "difference": float(mean[-1] - expected),
                "theoretical_standard_error_of_mean": float(theoretical_se),
                "difference_in_standard_errors": float((mean[-1] - expected) / theoretical_se),
                "expectation_inside_observed_95_percent_ci": bool(lower[-1] <= expected <= upper[-1]),
            }

    ax.set_xlabel("Visitors")
    ax.set_ylabel("Cumulative regret (expected conversions lost).")
    ax.set_title(f"Baseline: {args.runs} runs per policy; pointwise 95% confidence intervals")
    ax.set_xlim(1, max(2, args.horizon))
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output_dir / "regret.png", dpi=180)
    plt.close(fig)
    for filename, header, data in (
        ("summary.csv", ["policy", "mean_final_regret", "ci_lower", "ci_upper"], rows),
        ("curves.csv", ["policy", "visitors", "mean_regret", "ci_lower", "ci_upper"], curves),
    ):
        with (args.output_dir / filename).open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(data)
    np.savez_compressed(args.output_dir / "trajectories.npz", **trajectories)
    metadata = {
        "rates": RATES.tolist(), "horizon": args.horizon, "runs": args.runs,
        "master_seed": args.seed, "epsilon": 0.1,
        "seed_hierarchy": "master -> policy (listed order) -> run -> simulator, policy",
        "policy_order": [name for name, _, _ in POLICIES],
        "numpy_version": np.__version__, "matplotlib_version": matplotlib.__version__,
        "ci": "mean +/- 1.96 * sample std (ddof=1) / sqrt(runs); pointwise",
        "all_trajectories_nondecreasing": True, "uniform_check": uniform_check,
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("\nPolicy | Mean final regret | 95% CI")
    for name, mean, lower, upper in rows:
        print(f"{name} | {mean:.4f} | [{lower:.4f}, {upper:.4f}]")
    print("\nSanity checks: all trajectories nondecreasing; all pull totals correct.")
    print("Uniform comparison:", json.dumps(uniform_check, indent=2))
    print(f"\nResults saved to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
