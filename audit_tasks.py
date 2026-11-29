"""Validate saved Task 1–5 results without rerunning full experiments."""
import csv
import json
from pathlib import Path

import numpy as np

from banner_simulator import BannerSimulator
from baseline_experiment import POLICIES, RATES
from stress_experiments import CONDITIONS, load_baseline, verify_zero_delay


def ci(values):
    mean = values.mean(axis=0)
    half = 1.96 * values.std(axis=0, ddof=1) / np.sqrt(values.shape[0])
    return mean, mean - half, mean + half


def read_rows(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


def main():
    simulator = BannerSimulator([0, 1], seed=4)
    assert simulator.n_arms == 2
    assert all(simulator.pull(0) == 0 and simulator.pull(1) == 1 for _ in range(1000))
    a, b = BannerSimulator(RATES, seed=7), BannerSimulator(RATES, seed=7)
    choices = [0, 4, 2, 1, 3] * 200
    assert [a.pull(i) for i in choices] == [b.pull(i) for i in choices]
    for invalid in ([], [-1], [1.1], [float('nan')], [float('inf')], ['0.1']):
        try:
            BannerSimulator(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(f'Accepted invalid rates: {invalid}')
    for invalid in (-1, 2, 0.5, True):
        try:
            simulator.pull(invalid)
        except (IndexError, TypeError):
            pass
        else:
            raise AssertionError(f'Accepted invalid arm: {invalid}')

    meta = json.loads(Path('baseline_results/metadata.json').read_text())
    runs, horizon, seed = meta['runs'], meta['horizon'], meta['master_seed']
    assert runs >= 200 and horizon == 10000
    baseline = load_baseline(Path('baseline_results'), horizon, runs, seed)
    seed_paths = []
    for policy in np.random.SeedSequence(seed).spawn(4):
        for run in policy.spawn(runs):
            seed_paths.extend(child.spawn_key for child in run.spawn(2))
    assert len(seed_paths) == len(set(seed_paths)) == 8 * runs
    summaries = {r['policy']: r for r in read_rows('baseline_results/summary.csv')}
    curves = read_rows('baseline_results/curves.csv')
    for name, cls, settings in POLICIES:
        values = baseline[cls.__name__]
        assert np.isfinite(values).all() and (values >= 0).all() and (np.diff(values) >= 0).all()
        expected = np.stack(ci(values), axis=1)
        rows = [r for r in curves if r['policy'] == name]
        assert [int(r['visitors']) for r in rows] == list(range(1, horizon+1))
        actual = [[float(r[k]) for k in ('mean_regret', 'ci_lower', 'ci_upper')] for r in rows]
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose([float(summaries[name][k]) for k in ('mean_final_regret', 'ci_lower', 'ci_upper')], expected[-1])
        policy = cls(5, seed=7, **settings)
        assert not hasattr(policy, '_rates') and not hasattr(policy, 'simulator')
    verify_zero_delay(baseline, horizon, runs, seed)

    stress_meta = json.loads(Path('stress_results/metadata.json').read_text())
    assert (stress_meta['runs'], stress_meta['horizon'], stress_meta['seed']) == (runs, horizon, seed)
    assert stress_meta['conditions'] == CONDITIONS
    summaries = {(r['condition'], r['policy']): r for r in read_rows('stress_results/summary.csv')}
    stress_finals = {}
    for condition_name, condition in CONDITIONS.items():
        for name, cls, _ in POLICIES:
            path = Path('stress_results') / f'{condition_name}_{cls.__name__}.npz'
            with np.load(path) as archive:
                arms, regret = archive['arms'], archive['regrets']
                assert arms.shape == regret.shape == (runs, horizon)
                assert (arms < 5).all() and (np.diff(regret) >= 0).all()
                rates = np.broadcast_to(condition['rates'], (horizon, 5)).copy()
                if condition['switch']:
                    rates[horizon//2:, [0, 4]] = rates[horizon//2:, [4, 0]]
                    np.testing.assert_array_equal(regret[:, :horizon//2], baseline[cls.__name__][:, :horizon//2])
                # Recompute the oracle independently for EVERY saved visitor.
                selected = rates[np.arange(horizon)[None, :], arms]
                recomputed = np.cumsum(rates.max(axis=1)[None, :] - selected, axis=1)
                np.testing.assert_array_equal(regret, recomputed)
                reveal_end = horizon - condition['delay']
                shown = np.stack([(arms == arm).sum(axis=1) for arm in range(5)], axis=1)
                observed = np.stack([(arms[:, :reveal_end] == arm).sum(axis=1) for arm in range(5)], axis=1)
                np.testing.assert_array_equal(archive['shown'], shown)
                np.testing.assert_array_equal(archive['observed'], observed)
                assert ((archive['conversions'] >= 0) & (archive['conversions'] <= observed)).all()
                row = summaries[condition_name, name]
                np.testing.assert_allclose([float(row[k]) for k in ('mean_final_regret', 'ci_lower', 'ci_upper')], ci(regret[:, -1]))
                best_fraction = (arms == rates.argmax(axis=1)[None, :]).mean(axis=1)
                np.testing.assert_allclose([float(row[k]) for k in ('best_fraction', 'best_fraction_ci_lower', 'best_fraction_ci_upper')], ci(best_fraction))
                if condition['switch']:
                    for window, selected_arms in [('first', arms[:,5000:6000]), ('last', arms[:,-1000:])]:
                        prefix = f'new_best_{window}_1000'
                        np.testing.assert_allclose([float(row[prefix+suffix]) for suffix in ('', '_ci_lower', '_ci_upper')], ci((selected_arms == 0).mean(axis=1)))
                stress_finals[condition_name, name] = regret[:, -1].copy()
                if condition_name == 'delay120' and cls.__name__ == 'UniformPolicy':
                    np.testing.assert_array_equal(regret, baseline[cls.__name__])
    for row in read_rows('stress_results/paired_differences.csv'):
        cls = next(cls for name, cls, _ in POLICIES if name == row['policy'])
        delta = stress_finals[row['condition'], row['policy']] - baseline[cls.__name__][:,-1]
        np.testing.assert_allclose([float(row[k]) for k in ('mean_difference', 'ci_lower', 'ci_upper')], ci(delta))
    for row in read_rows('task3_results/checkpoints.csv'):
        cls = next(cls for name, cls, _ in POLICIES if name == row['policy'])
        t = int(row['visitors'])
        values = ci(baseline[cls.__name__][:, t-1])
        np.testing.assert_allclose([float(row[k]) for k in ('mean_regret','ci_lower','ci_upper')], values)
        np.testing.assert_allclose(float(row['regret_per_visitor']), values[0]/t)
    for file in ('baseline_results/regret.png', 'task3_results/regret_diagnostics.png',
                 'task3_results/regret_diagnostics.pdf', 'stress_results/changing_rates.png',
                 'stress_results/delayed_feedback.png', 'stress_results/close_arms.png',
                 'task3_results/task3_report.md', 'stress_results/results.md'):
        assert Path(file).stat().st_size > 0
    uniform = ci(baseline['UniformPolicy'][:, -1])
    expected = horizon * (RATES.max() - RATES.mean())
    assert uniform[1] <= expected <= uniform[2]
    result = dict(status='PASS', baseline_runs_per_policy=runs, horizon=horizon,
                  baseline_trajectories=4*runs, stress_trajectories=16*runs,
                  unique_baseline_rng_seed_paths=len(seed_paths),
                  uniform_expected=float(expected), uniform_mean=float(uniform[0]),
                  uniform_ci=[float(uniform[1]),float(uniform[2])],
                  checks=['simulator endpoints, seeds and validation', 'baseline curves and mean CIs',
                          'eight full zero-delay replays', 'all stress regret values independently recomputed',
                          'time-dependent best arm after switch', 'shown versus revealed per-arm counts',
                          'stress summary, selection fractions and paired CIs', 'Task 3 numerical checkpoints',
                          'report and figure files present'])
    Path('audit_results.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
