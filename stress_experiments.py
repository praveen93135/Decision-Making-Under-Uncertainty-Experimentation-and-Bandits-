"""Task 5: controlled changes to stationary, immediate-feedback experiments."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from banner_simulator import BannerSimulator
from baseline_experiment import POLICIES, RATES, summarize

CONDITIONS = {
    'switch': {'rates': RATES.tolist(), 'delay': 0, 'switch': True},
    'delay120': {'rates': RATES.tolist(), 'delay': 120, 'switch': False},
    'wide': {'rates': [0.02, 0.02, 0.02, 0.03, 0.04], 'delay': 0, 'switch': False},
    'close': {'rates': [0.02, 0.02, 0.02, 0.03, 0.031], 'delay': 0, 'switch': False},
}


class SwitchingSimulator(BannerSimulator):
    """Change environment rates after switch_after visits, without resetting RNG."""
    def __init__(self, rates, seed=None, switch_after=None):
        super().__init__(rates, seed=seed)
        self._visits = 0
        self._switch_after = switch_after

    def pull(self, arm):
        if self._visits == self._switch_after:
            self._rates[[0, -1]] = self._rates[[-1, 0]]
        reward = super().pull(arm)
        self._visits += 1
        return reward


def run_one(policy_index, condition, horizon, run_seed, trace=False):
    """Deliver both 0 and 1 outcomes at their due visit, before selection."""
    simulator_seed, policy_seed = run_seed.spawn(2)
    name, cls, settings = POLICIES[policy_index]
    rates = np.array(condition['rates'])
    switch = horizon // 2 if condition['switch'] else None
    simulator = SwitchingSimulator(rates, seed=simulator_seed, switch_after=switch)
    policy = cls(simulator.n_arms, seed=policy_seed, **settings)
    delay = condition['delay']
    arms = np.empty(horizon, dtype=np.uint8)
    rewards = np.empty(horizon, dtype=np.uint8)
    regrets = np.empty(horizon)
    shown = np.zeros(simulator.n_arms, dtype=np.int64)
    observations_before = np.empty(horizon, dtype=int) if trace else None
    total = 0.0
    gaps = rates.max() - rates
    for t in range(horizon):
        if delay and t >= delay:
            previous = t - delay
            policy.update(int(arms[previous]), int(rewards[previous]))
        if trace:
            observations_before[t] = policy.pulls.sum()
        if t == switch:
            rates[[0, -1]] = rates[[-1, 0]]
            gaps = rates.max() - rates
        arm = policy.select_arm()
        reward = simulator.pull(arm)
        arms[t], rewards[t] = arm, reward
        shown[arm] += 1
        if delay == 0:
            policy.update(arm, reward)
        total += gaps[arm]
        regrets[t] = total
    revealed = horizon if delay == 0 else max(0, horizon - delay)
    np.testing.assert_array_equal(shown, np.bincount(arms, minlength=len(rates)))
    np.testing.assert_array_equal(policy.pulls, np.bincount(arms[:revealed], minlength=len(rates)))
    np.testing.assert_array_equal(policy.conversions,
        np.bincount(arms[:revealed], weights=rewards[:revealed], minlength=len(rates)))
    if hasattr(policy, 'alpha'):
        np.testing.assert_array_equal(policy.alpha, 1 + policy.conversions)
        np.testing.assert_array_equal(policy.beta, 1 + policy.pulls - policy.conversions)
    assert shown.sum() == horizon and policy.pulls.sum() == revealed
    assert np.isfinite(regrets).all() and (np.diff(regrets) >= 0).all()
    result = dict(regrets=regrets, arms=arms, shown=shown,
                  observed=policy.pulls.copy(), conversions=policy.conversions.copy())
    if trace:
        result.update(rewards=rewards, observations_before=observations_before)
    return result


def policy_seed(master_seed, policy_index):
    # Identical to baseline_experiment; fresh hierarchy per condition pairs runs.
    return np.random.SeedSequence(master_seed).spawn(len(POLICIES))[policy_index]


def run_batch(condition_name, policy_index, horizon, runs, seed, output_dir):
    condition = CONDITIONS[condition_name]
    results = []
    for run, run_seed in enumerate(policy_seed(seed, policy_index).spawn(runs)):
        results.append(run_one(policy_index, condition, horizon, run_seed))
        if (run + 1) % 50 == 0:
            print(f'{condition_name} / {POLICIES[policy_index][0]}: {run+1}/{runs}', flush=True)
    arrays = {key: np.stack([r[key] for r in results]) for key in results[0]}
    target = Path(output_dir) / f'{condition_name}_{POLICIES[policy_index][1].__name__}.npz'
    np.savez_compressed(target, **arrays)
    return str(target)


def load_baseline(folder, horizon, runs, seed):
    meta = json.loads((folder / 'metadata.json').read_text())
    assert (meta['horizon'], meta['runs'], meta['master_seed'], meta['epsilon']) == (horizon, runs, seed, .1)
    np.testing.assert_array_equal(meta['rates'], RATES)
    with np.load(folder / 'trajectories.npz') as archive:
        baseline = {cls.__name__: archive[cls.__name__] for _, cls, _ in POLICIES}
    for value in baseline.values():
        assert value.shape == (runs, horizon)
    return baseline


def verify_zero_delay(baseline, horizon, runs, seed):
    immediate = dict(rates=RATES.tolist(), delay=0, switch=False)
    # Two complete trajectories per policy, compared bit-for-bit to saved runs.
    for index, (_, cls, _) in enumerate(POLICIES):
        seeds = policy_seed(seed, index).spawn(runs)
        for run in range(min(2, runs)):
            result = run_one(index, immediate, horizon, seeds[run])
            np.testing.assert_array_equal(result['regrets'], baseline[cls.__name__][run])
    print('PASS: delay=0 exactly reproduces saved baseline (8 full trajectories).', flush=True)


def interval(values):
    mean, lo, hi = summarize(np.asarray(values))
    return float(mean), float(lo), float(hi)


def write_outputs(folder, baseline, horizon, runs):
    data = {}
    for condition in CONDITIONS:
        for _, cls, _ in POLICIES:
            with np.load(folder / f'{condition}_{cls.__name__}.npz') as archive:
                data[condition, cls.__name__] = {key: archive[key] for key in archive.files}
    for _, cls, _ in POLICIES:
        np.testing.assert_array_equal(data['switch', cls.__name__]['regrets'][:, :horizon//2],
                                      baseline[cls.__name__][:, :horizon//2])
    np.testing.assert_array_equal(data['delay120', 'UniformPolicy']['regrets'], baseline['UniformPolicy'])
    np.testing.assert_array_equal(data['wide', 'UniformPolicy']['arms'], data['close', 'UniformPolicy']['arms'])
    t = np.arange(1, horizon + 1)
    table = []
    checkpoints = []
    for condition in ('baseline', *CONDITIONS):
        for name, cls, _ in POLICIES:
            key = cls.__name__
            regret = baseline[key] if condition == 'baseline' else data[condition, key]['regrets']
            m, lo, hi = interval(regret[:, -1])
            row = dict(condition=condition, policy=name, mean_final_regret=m, ci_lower=lo, ci_upper=hi)
            if condition != 'baseline':
                arms = data[condition, key]['arms']
                best = np.full(horizon, 4)
                if condition == 'switch':
                    best[horizon//2:] = 0
                    for window, selected in (
                        ('first', arms[:, horizon//2:horizon//2+1000]), ('last', arms[:, -1000:])
                    ):
                        m, lower, upper = interval((selected == 0).mean(axis=1))
                        row[f'new_best_{window}_1000'] = m
                        row[f'new_best_{window}_1000_ci_lower'] = lower
                        row[f'new_best_{window}_1000_ci_upper'] = upper
                fractions = (arms == best).mean(axis=1)
                row['best_fraction'], row['best_fraction_ci_lower'], row['best_fraction_ci_upper'] = interval(fractions)
                row['mean_observed'] = float(data[condition, key]['observed'].sum(axis=1).mean())
                row['mean_shown'] = float(data[condition, key]['shown'].sum(axis=1).mean())
            table.append(row)
            if condition in ('switch', 'delay120'):
                delta = regret[:, -1] - baseline[key][:, -1]
                dm, dl, du = interval(delta)
                checkpoints.append(dict(condition=condition, policy=name, mean_difference=dm, ci_lower=dl, ci_upper=du))
    columns = list(dict.fromkeys(key for row in table for key in row))
    for filename, rows, fields in (('summary.csv', table, columns),
                                   ('paired_differences.csv', checkpoints, list(checkpoints[0]))):
        with (folder / filename).open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader(); writer.writerows(rows)

    def band(ax, curves, label, color, linestyle='-'):
        mean, lo, hi = summarize(curves)
        ax.plot(t, mean, label=label, color=color, linestyle=linestyle)
        ax.fill_between(t, lo, hi, color=color, alpha=.14)

    for experiment, conditions in (('changing_rates', ('baseline', 'switch')),
                                    ('delayed_feedback', ('baseline', 'delay120')),
                                    ('close_arms', ('wide', 'close'))):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True, layout='constrained')
        readable = {'baseline': 'Fixed rates, immediate', 'switch': 'Swap after visit 5,000',
                    'delay120': '120-minute delay', 'wide': 'Top rates: 3% vs 4%', 'close': 'Top rates: 3% vs 3.1%'}
        for ax, (name, cls, _) in zip(axes.flat, POLICIES):
            for color, condition in zip(('tab:blue', 'tab:orange'), conditions):
                curves = baseline[cls.__name__] if condition == 'baseline' else data[condition, cls.__name__]['regrets']
                band(ax, curves, readable[condition], color)
            if experiment == 'changing_rates':
                ax.axvline(horizon//2 + .5, color='black', linestyle=':', label='Switch')
            ax.set_title(name)
            ax.set_xlabel('Visitors')
            ax.set_ylabel('Cumulative regret\n(expected conversions lost)')
            ax.grid(alpha=.2); ax.legend(fontsize=8)
        fig.suptitle(f'{experiment.replace("_", " ").title()} — {runs} runs; pointwise 95% confidence bands')
        fig.savefig(folder / f'{experiment}.png', dpi=160)
        plt.close(fig)
    return table, checkpoints


def write_report(folder, rows, paired, runs, seed):
    by_key = {(r['condition'], r['policy']): r for r in rows}
    def value(condition, name):
        r = by_key[condition, name]
        return f"{r['mean_final_regret']:.2f} [{r['ci_lower']:.2f}, {r['ci_upper']:.2f}]"
    lines = [
        '# Task 5: controlled stress experiments', '',
        f'Each condition uses {runs} independent runs of 10,000 visitors per policy, master seed {seed}. '
        'Epsilon remains 0.1; Thompson priors remain Beta(1,1). Policies retain all historical observations. '
        'The existing immediate-feedback baseline is reused. Four new conditions contribute 3,200 runs '
        '(32 million visitors) at the default run count. Each run starts fresh.', '',
        'The same seed hierarchy pairs corresponding runs across conditions, with separate simulator and policy '
        'streams; runs within each condition remain independent. Regret is the sum of the current best probability '
        'minus the selected probability. Policies never receive those probabilities. Tables show mean final regret '
        'and pointwise 95% confidence intervals: mean ± 1.96 × sample standard deviation / sqrt(runs). '
        'The figures use this interval at every visitor. These are intervals for means, not individual-run ranges '
        'or simultaneous confidence bands. Paired effect intervals are calculated across run-wise differences.', '',
        '## 1. Changing conversion rates', '',
        'Only the rate schedule changes. Visits 1–5,000 use the baseline rates; visits 5,001–10,000 swap '
        'banners 0 and 4. Banner 0 becomes best. Neither policies nor their histories are reset or notified. '
        'The oracle uses the best banner at each visit.', '',
        '![Fixed versus changing rates](changing_rates.png)', '',
        '| Policy | Fixed regret [95% CI] | Swap regret [95% CI] | New best, visits 5,001–6,000 | New best, visits 9,001–10,000 |',
        '|---|---:|---:|---:|---:|',
    ]
    for name, _, _ in POLICIES:
        r = by_key['switch', name]
        lines.append(f"| {name} | {value('baseline', name)} | {value('switch', name)} | "
                     f"{100*r['new_best_first_1000']:.2f}% | {100*r['new_best_last_1000']:.2f}% |")
    lines += ['',
        'Epsilon-greedy has the largest observed absolute increase (+74.55 regret), followed by Thompson '
        'Sampling (+70.27); their paired 95% effect intervals are [66.89, 82.20] and [66.34, 74.19]. '
        'Both learned that banner 0 was poor before the change and initially choose it rarely. '
        'Accumulated means and posterior evidence take time to reverse. Thompson Sampling eventually increases '
        'its new-best share to 42.18%, while epsilon-greedy reaches only 19.87%. UCB1 continues exploring '
        'under-sampled arms and reacts sooner, but its already high baseline regret increases by 4.57 '
        '[3.92, 5.21]. Uniform remains near 20% new-best selection; its change of −0.11 [−0.32, 0.09] '
        'is consistent with no mean effect. Small deterioration does not imply good absolute performance.', '',
        '## 2. Two-hour delayed feedback', '',
        'Rates stay fixed. One visitor arrives per minute. For delay 120, the outcome generated at visit t is '
        'revealed immediately before selecting at visit t+120, whether it is 0 or 1. For delay 0, selection '
        'and reward generation precede the immediate update, as in the baseline. No pending reward is used '
        'and no outcome is imputed. Each delayed run ends with 10,000 shown, 9,880 observed, and 120 pending; '
        'the pending tail is not flushed into decisions or counted as revealed. Per-arm shown, observed, and '
        'conversion counts are saved separately in each archive.', '',
        'Epsilon-greedy and UCB1 randomly choose among arms with zero observed outcomes, including arms '
        'already shown with pending feedback. Thus all first 120 choices are uniform, with repetition. '
        'They stay in this initialization rule until every arm has an observed outcome. Epsilon-greedy '
        'then uses revealed conversions / revealed counts and its usual 0.1 exploration probability. '
        'UCB1 uses the actual visitor number t and revealed count n in sqrt(2 ln(t)/n). Zero denominators '
        'are avoided by the initialization rule. Equal maximum scores break uniformly at random. '
        'Thompson Sampling draws from unchanged priors/posteriors until feedback arrives; only revealed '
        'successes and failures change its parameters. Uniform ignores outcomes.', '',
        '![Immediate versus delayed feedback](delayed_feedback.png)', '',
        '| Policy | Immediate regret [95% CI] | Delayed regret [95% CI] | Paired delayed − immediate [95% CI] |',
        '|---|---:|---:|---:|',
    ]
    for name, _, _ in POLICIES:
        p = next(r for r in paired if r['condition'] == 'delay120' and r['policy'] == name)
        lines.append(f"| {name} | {value('baseline', name)} | {value('delay120', name)} | "
                     f"{p['mean_difference']:+.2f} [{p['ci_lower']:.2f}, {p['ci_upper']:.2f}] |")
    lines += ['',
        'Epsilon-greedy changes most: its measured regret improves by 15.41. Delay prolongs randomized '
        'initialization, plausibly reducing commitment to an early lucky banner. That mechanism is consistent '
        'with the decision rule, but this experiment does not separately identify the contribution of '
        'initialization versus later delayed updates. It is not evidence that delay generally improves learning. '
        'UCB1 worsens slightly: it uses stale, smaller evidence counts while the visitor clock continues. '
        'Thompson Sampling changes by only +0.68 with a paired interval containing zero, so a mean degradation '
        'is not established. Uniform has identical choices and regret for every paired run.', '',
        '## 3. Very close arms', '',
        'Only the last banner rate changes: [0.02, 0.02, 0.02, 0.03, 0.04] versus '
        '[0.02, 0.02, 0.02, 0.03, 0.031]. Feedback is immediate. Banner 4 is uniquely best in both. '
        'Best-banner share is measured over all 10,000 visitors, not just the final decision.', '',
        '![Wider versus close top-arm gap](close_arms.png)', '',
        '| Policy | Wider-gap regret [95% CI] | Close-gap regret [95% CI] | Wider-gap best share | Close-gap best share |',
        '|---|---:|---:|---:|---:|',
    ]
    for name, _, _ in POLICIES:
        wide, close = by_key['wide', name], by_key['close', name]
        lines.append(f"| {name} | {value('wide', name)} | {value('close', name)} | "
                     f"{100*wide['best_fraction']:.2f}% | {100*close['best_fraction']:.2f}% |")
    lines += ['',
        'Thompson Sampling has the largest drop in best-banner share (72.90% to 42.58%, a 30.32 percentage-point '
        'drop), followed by epsilon-greedy (62.81% to 41.26%). Their sampled posteriors or empirical means '
        'struggle to distinguish 3% from 3.1%. UCB1 falls from 26.66% to 22.94%; its broad exploration already '
        'limits best-arm allocation. Uniform stays at 19.98% exactly under paired seeds.', '',
        'Nevertheless, cumulative regret falls for every policy. Choosing the runner-up costs 0.001 per visit '
        'instead of 0.01, and choosing one of the three 2% arms costs 0.011 instead of 0.02. Thus lower regret '
        'does not mean more reliable identification: the mistakes are cheaper. Epsilon-greedy has a slightly '
        'lower close-arm point estimate than Thompson Sampling, but these mean confidence intervals overlap; '
        'the table alone does not establish a reliable ordering.', '',
        '## Validation and reproduction', '',
        'Seven tests cover exact agreement with the original immediate runner, the switch boundary, delayed '
        'successes and failures, initialization, the UCB visitor clock, and existing baseline checks. '
        'Eight full 10,000-visitor zero-delay trajectories match saved baseline trajectories bit-for-bit '
        '(two runs per policy). All 200 switch trajectories per policy match baseline before the switch. '
        'Every new run checks monotone regret, exposure totals, revealed counts, and conversion counts; '
        'Thompson parameters are checked against revealed outcomes. Uniform delayed trajectories match '
        'baseline exactly, and uniform choices match across the wide/close conditions. '
        'summary.csv includes selection-share confidence intervals; paired_differences.csv contains '
        'effect intervals. Archives preserve per-run regret, choices, and per-arm counts.', '',
        'From the project folder:', '',
        '```bash',
        '.venv/bin/python stress_experiments.py --horizon 10000 --runs 200 --seed 42 --workers 4',
        '```', '',
        'Add `--reuse` to regenerate the figures, tables, and report from matching cached batches. '
        'A non-default seed/run count requires a matching baseline generated by baseline_experiment.py. '
        'Checks: `.venv/bin/python -m unittest test_stress_experiments.py test_baseline_experiment.py`.', '',
    ]
    if (seed, runs) != (42, 200):
        # Keep reference-run interpretations clearly attributed when generating
        # tables for an alternative configuration.
        reference_starts = ('Epsilon-greedy has the largest', 'Epsilon-greedy changes most:',
                            'Thompson Sampling has the largest', 'Nevertheless, cumulative regret')
        lines = [('Reference-run interpretation (seed 42, 200 runs; the tables above use the current '
                  'configuration): ' + line) if line.startswith(reference_starts) else line for line in lines]
    (folder / 'results.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--horizon', type=int, default=10000)
    parser.add_argument('--runs', type=int, default=200)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--baseline-dir', type=Path, default=Path('baseline_results'))
    parser.add_argument('--output-dir', type=Path, default=Path('stress_results'))
    parser.add_argument('--reuse', action='store_true', help='Reuse completed batches with matching metadata')
    args = parser.parse_args()
    if args.horizon != 10000 or args.runs < 200 or args.seed < 0 or args.workers < 1:
        parser.error('Task 5 requires horizon=10000, runs>=200, seed>=0, workers>=1')
    baseline = load_baseline(args.baseline_dir, args.horizon, args.runs, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = dict(horizon=args.horizon, runs=args.runs, seed=args.seed, conditions=CONDITIONS,
                  numpy_version=np.__version__, epsilon=.1, delay_rule='reveal before t+120; delay=0 update after t',
                  streams='same master/policy/run/simulator-policy hierarchy across paired conditions',
                  ucb_clock='visitor number; denominators use revealed outcomes',
                  implementation_version=1)
    meta_path = args.output_dir / 'metadata.json'
    if args.reuse:
        assert json.loads(meta_path.read_text()) == config, 'Cached configuration differs'
    else:
        meta_path.write_text(json.dumps(config, indent=2)+'\n')
    verify_zero_delay(baseline, args.horizon, args.runs, args.seed)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = []
        for condition in CONDITIONS:
            for index, (_, cls, _) in enumerate(POLICIES):
                target = args.output_dir / f'{condition}_{cls.__name__}.npz'
                if not (args.reuse and target.exists()):
                    futures.append(executor.submit(run_batch, condition, index, args.horizon, args.runs, args.seed, args.output_dir))
        for future in as_completed(futures):
            print('Saved', future.result(), flush=True)
    table, paired = write_outputs(args.output_dir, baseline, args.horizon, args.runs)
    write_report(args.output_dir, table, paired, args.runs, args.seed)
    for row in table:
        print(json.dumps(row), flush=True)
    print('Paired changes:', json.dumps(paired), flush=True)
    print('All experiments and figures completed.', flush=True)


if __name__ == '__main__':
    main()
