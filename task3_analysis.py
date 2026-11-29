"""Generate Task 3 figures and a Markdown report from saved baseline trajectories."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from baseline_experiment import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=Path('baseline_results'))
    parser.add_argument('--output-dir', type=Path, default=Path('task3_results'))
    args = parser.parse_args()
    meta = json.loads((args.input_dir / 'metadata.json').read_text())
    # This report interprets the specific baseline requested in Task 3.
    if (meta['runs'], meta['horizon'], meta['epsilon']) != (200, 10000, 0.1):
        raise ValueError('Report requires the 200-run, 10,000-visitor, epsilon=0.1 baseline')
    np.testing.assert_allclose(meta['rates'], [0.02, 0.025, 0.03, 0.04, 0.05])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    t = np.arange(1, meta['horizon'] + 1)
    stats = {}
    with np.load(args.input_dir / 'trajectories.npz') as data:
        for key in ('UCB1Policy', 'EpsilonGreedyPolicy', 'ThompsonSamplingPolicy'):
            values = data[key]
            assert values.shape == (meta['runs'], meta['horizon'])
            assert np.isfinite(values).all() and (values >= 0).all()
            assert (np.diff(values, axis=1) >= 0).all()
            stats[key] = summarize(values)
    # Independently verify the regenerated endpoint statistics against saved CSV.
    labels = {'UCB1Policy': 'UCB1', 'EpsilonGreedyPolicy': 'Epsilon-greedy (epsilon=0.1)',
              'ThompsonSamplingPolicy': 'Thompson Sampling'}
    with (args.input_dir / 'summary.csv').open() as handle:
        saved = {row['policy']: row for row in csv.DictReader(handle)}
    for key, arrays in stats.items():
        row = saved[labels[key]]
        np.testing.assert_allclose([a[-1] for a in arrays],
            [float(row[c]) for c in ('mean_final_regret', 'ci_lower', 'ci_upper')])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
    rows = []
    for key in ('UCB1Policy', 'EpsilonGreedyPolicy'):
        mean, lo, hi = stats[key]
        for ax, divisor in zip(axes, (1, t)):
            line, = ax.plot(t, mean / divisor, label=labels[key])
            ax.fill_between(t, lo / divisor, hi / divisor, color=line.get_color(), alpha=.2)
        for visitor in (100, 1000, 5000, 10000):
            i = visitor - 1
            rows.append([labels[key], visitor, mean[i], lo[i], hi[i], mean[i]/visitor])
    floor = meta['epsilon'] * (max(meta['rates']) - np.mean(meta['rates']))
    axes[1].axhline(floor, color='black', linestyle=':', label='Exploration contribution: 0.0017')
    for ax in axes:
        ax.set_xscale('log')
        ax.set_yscale('linear')
        ax.set_xlim(1, 10000)
        ax.set_xlabel('Visitors T (logarithmic scale)')
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    axes[0].set_ylabel('Cumulative regret (expected conversions lost)')
    axes[1].set_ylabel('Cumulative regret / T')
    axes[0].set_title('Mean cumulative regret')
    axes[1].set_title('Mean regret per visitor')
    fig.suptitle('Stationary baseline: 200 runs; pointwise 95% confidence bands')
    fig.savefig(args.output_dir / 'regret_diagnostics.png', dpi=180)
    fig.savefig(args.output_dir / 'regret_diagnostics.pdf')
    plt.close(fig)
    with (args.output_dir / 'checkpoints.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['policy', 'visitors', 'mean_regret', 'ci_lower', 'ci_upper', 'regret_per_visitor'])
        writer.writerows(rows)
    table = '\n'.join(f'| {name} | {n:,} | {m:.4f} | [{lo:.4f}, {hi:.4f}] | {avg:.6f} |'
                      for name, n, m, lo, hi, avg in rows)
    u, e, ts = (stats[key][0][-1] for key in ('UCB1Policy', 'EpsilonGreedyPolicy', 'ThompsonSamplingPolicy'))
    report = REPORT.replace('@@TABLE@@', table).replace('@@SEED@@', str(meta['master_seed']))
    report = report.replace('@@UCB@@', f'{u:.4f}').replace('@@EG@@', f'{e:.4f}').replace('@@TS@@', f'{ts:.4f}')
    (args.output_dir / 'task3_report.md').write_text(report)
    print(table)
    print(f'Checks passed; report and figures saved in {args.output_dir.resolve()}')


REPORT = r'''# Task 3: theory and the stationary banner experiment

This report reuses the saved 200 independent runs per policy, each with 10,000 visitors, master seed @@SEED@@, and immediate feedback. Rates are (0.02, 0.025, 0.03, 0.04, 0.05). Policies receive K and selected-arm outcomes; only the simulator and evaluator use true probabilities. No simulations were rerun or policies changed. The assignment and paper are source material; the scope follows the user's request.

## Connection to Chapelle and Li (2011)

In **Section 3, Figure 1 (pp. 2–3)**, the authors vary K in {10, 100} and a reward gap ε in {0.02, 0.1}: one arm has probability 0.5 and every other arm has probability 0.5 − ε. Their ε denotes a gap, unlike our epsilon-greedy exploration probability. Thompson Sampling uses Beta(1,1) priors. The horizontal axis is T on a logarithmic scale, and the linear vertical axis is cumulative regret, averaged over 100 repetitions. Depending on the panel, horizons reach 10^6, 10^7, or 10^8. Parameters update only every 100 iterations. The red asymptotic lower-bound reference is shifted vertically; its slope, not its absolute height, is the comparison of interest. The authors interpret the late straight segments as logarithmic growth, with slopes near the lower-bound constants. This is their empirical finding, not a finite-time guarantee for our experiment. [Chapelle and Li, Section 3 and Figure 1](https://proceedings.neurips.cc/paper/2011/file/e53a0a2978c28872a4505bdb51db06dc-Paper.pdf)

Their **Equation (1)** uses the Chernoff-derived index

\[
\frac{k}{m}+\sqrt{\frac{2(k/m)\ln(1/\delta)}{m}}
 +\frac{2\ln(1/\delta)}{m},\qquad \delta=\sqrt{1/t},
\]

where k is successes and m is arm pulls. It depends on the empirical reward rate and differs from our Hoeffding-based UCB1. We use five low-conversion arms with unequal gaps (0.03, 0.025, 0.02, 0.01, 0), immediate updates, 200 repetitions, and a much shorter horizon. Our Thompson prior agrees with theirs. Our comparison is therefore related, but does not reproduce Figure 1 or directly benchmark their UCB variant against ours.

## Beta–Bernoulli posterior and the implementation

For a single arm, let θ be its unknown conversion probability and α, β > 0. Its prior density is

\[
p(\theta)=\frac{\theta^{\alpha-1}(1-\theta)^{\beta-1}}{B(\alpha,\beta)}.
\]

For s successes and f failures the Bernoulli likelihood is θ^s(1−θ)^f. Using unordered counts adds a binomial coefficient independent of θ, which cancels in normalization. Bayes' rule gives

\[
p(\theta\mid D)\propto
\theta^{\alpha+s-1}(1-\theta)^{\beta+f-1},\qquad
p(\theta\mid D)=\frac{\theta^{\alpha+s-1}(1-\theta)^{\beta+f-1}}
{B(\alpha+s,\beta+f)}.
\]

Thus θ | D ~ Beta(α+s, β+f). In `ThompsonSamplingPolicy`, each arm starts with alpha=beta=1. An observed reward r updates only that arm: alpha += r and beta += 1−r. Selection draws one independent posterior sample per arm and takes the largest (randomly breaking ties). This matches **Section 2, Algorithm 2** of Chapelle and Li. Adaptive selection does not supply outcomes for unselected arms; the observed rewards update their respective arm posteriors.

## UCB1's confidence bonus

For n independent [0,1] rewards of one arm with mean μ, one-sided Hoeffding gives

\[
\Pr(\mu-\widehat\mu_n\ge b)\le e^{-2nb^2}.
\]

Set this bound equal to t^−4:

\[
-2nb^2=-4\ln t\quad\Longrightarrow\quad
b=\sqrt{\frac{2\ln t}{n}}.
\]

The upper index is therefore the empirical mean plus this bonus. For fixed t it falls as n^−1/2, so less-observed arms receive more exploration incentive. Our code first samples every arm; then t is previous total pulls + 1 and n is previous pulls of that arm. For adaptive counts, the proof controls deviations over possible sample counts; simply treating a random n as fixed is insufficient. The t^−4 choice makes the resulting error sums manageable. This is an exploration confidence bound, distinct from the experiment's across-run 95% confidence bands.

## Expected regret predictions

Define Δ_i = p* − p_i and the random trajectory R_T = Σ_(t=1)^T Δ_(A_t). The evaluator saves this cumulative expected loss conditional on chosen arms, often called pseudo-regret. Averaging over policy and reward randomness estimates E[R_T].

For fixed positive suboptimal gaps, UCB1 satisfies

\[
\mathbb E[R_T]\le 8\sum_{i:\Delta_i>0}\frac{\ln T}{\Delta_i}
+\left(1+\frac{\pi^2}{3}\right)\sum_i\Delta_i
=O(\log T).
\]

This is an upper bound, not an exact curve or a promise that a short simulation looks logarithmic. Source: [Auer, Cesa-Bianchi and Fischer (2002), Theorem 1; Hoeffding proof in Section 3](https://people.eecs.berkeley.edu/~russell/classes/cs294/s11/readings/Auer%2Bal%3A2002.pdf).

For our fixed epsilon-greedy, let G_t be the greedy choice after initialization. Conditional on the history,

\[
\mathbb E[\Delta_{A_t}\mid H_{t-1}]
=\frac{\epsilon}{K}\sum_i\Delta_i
 +(1-\epsilon)\mathbb E[\Delta_{G_t}\mid H_{t-1}].
\]

The second term includes random tie-breaking and is nonnegative. Here mean(p)=0.033 and p*=0.05, so uniform exploration alone contributes

\[
c=0.1(0.05-0.033)=0.0017
\]

expected conversions lost **per visitor after the first five**. Consequently

\[
\mathbb E[R_T]=0.085+0.0017(T-5)
 +0.9\sum_{t=6}^T\mathbb E[\Delta_{G_t}],\qquad T\ge5.
\]

Initialization costs exactly ΣΔ_i=0.085. At T=10,000 exploration contributes 16.9915; including initialization gives a lower bound of 17.0765. This linear lower bound and R_T ≤ 0.03T give Θ(T) expected regret. With stationary independent rewards and a unique best arm, constant exploration makes every empirical mean consistent; greedy error probabilities vanish and E[R_T]/T tends to 0.0017. Extra finite-horizon loss from wrong greedy choices can remain substantial.

## Saved baseline results and growth diagnostics

![Mean cumulative regret and mean regret per visitor, with pointwise 95% bands](regret_diagnostics.png)

Both panels use logarithmic horizontal axes and linear vertical axes. Bands are recomputed from the 200 raw trajectories as mean ± 1.96 × sample standard deviation / sqrt(200), with ddof=1. On the right each mean and endpoint is divided by T; these are pointwise intervals for the mean, not simultaneous bands or ranges containing 95% of individual runs.

| Policy | Visitors | Mean cumulative regret | Pointwise 95% CI | Mean regret / T |
|---|---:|---:|---:|---:|
@@TABLE@@

A sustained straight segment of R_T against log T would suggest R_T ≈ a log T+b over that range. Sustained positive flattening of R_T/T would suggest linear growth, R_T ≈ cT; logarithmic regret instead gives R_T/T → 0. Neither finite-window pattern proves an asymptotic rate.

**Our observations:** UCB1's curve bends upward on the semilog plot. Its regret per visitor declines only from 0.016139 at 1,000 visitors to 0.014475 at 10,000. Epsilon-greedy's ratio drops from 0.012096 to 0.006038, still about 3.55 times its limiting exploration contribution. Neither establishes a limiting plateau; UCB1 has not reached a clearly logarithmic-looking regime. Between 5,000 and 10,000 visitors, average additional regret per visitor is 0.013765 for UCB1 and 0.004327 for epsilon-greedy. Epsilon-greedy's final mean @@EG@@ substantially exceeds 17.0765, consistent with additional greedy-selection errors; the difference is a Monte Carlo estimate, not an observed count of exploration mistakes.

**Why the horizon is insufficient:** low conversion rates supply relatively few successes, and the smallest gap is 0.01. At t=10,000, an arm with 2,000 pulls has a UCB1 bonus around 0.096, much larger than any gap here. This is an illustrative scale, not a measured per-arm pull count. The gap-dependent theoretical bound is correspondingly loose (about 16,456 at T=10,000, versus even the trivial maximum regret of 300). A better asymptotic guarantee can coexist with worse short-horizon regret. Longer horizons would be needed to see whether the predicted regimes emerge; these runs alone cannot distinguish their eventual growth rates reliably.

Thompson Sampling's final mean is @@TS@@, compared with UCB1's @@UCB@@. That ranking agrees qualitatively with the paper's favorable empirical assessment of Thompson Sampling, but the different rates, index, update schedule, and horizons prevent a direct quantitative comparison. The UCB1 guarantee comes from Auer et al.; the Figure 1 claims come from Chapelle and Li; the values and finite-horizon conclusions here come from our saved baseline.

## Reproduction

From the project folder, using the existing virtual environment and baseline outputs:

```bash
.venv/bin/python task3_analysis.py --input-dir baseline_results --output-dir task3_results
```

This regenerates this report, the two-panel PNG and PDF figures, and `checkpoints.csv`. It checks trajectory dimensions, finiteness, nondecreasing regret, and agreement with the saved summary endpoints. No stress tests, delayed feedback, non-stationarity, or new simulation runs are included.
'''

if __name__ == '__main__':
    main()
