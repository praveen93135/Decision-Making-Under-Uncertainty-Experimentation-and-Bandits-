# Task 5: controlled stress experiments

Each condition uses 200 independent runs of 10,000 visitors per policy, master seed 42. Epsilon remains 0.1; Thompson priors remain Beta(1,1). Policies retain all historical observations. The existing immediate-feedback baseline is reused. Four new conditions contribute 3,200 runs (32 million visitors) at the default run count. Each run starts fresh.

The same seed hierarchy pairs corresponding runs across conditions, with separate simulator and policy streams; runs within each condition remain independent. Regret is the sum of the current best probability minus the selected probability. Policies never receive those probabilities. Tables show mean final regret and pointwise 95% confidence intervals: mean ± 1.96 × sample standard deviation / sqrt(runs). The figures use this interval at every visitor. These are intervals for means, not individual-run ranges or simultaneous confidence bands. Paired effect intervals are calculated across run-wise differences.

## 1. Changing conversion rates

Only the rate schedule changes. Visits 1–5,000 use the baseline rates; visits 5,001–10,000 swap banners 0 and 4. Banner 0 becomes best. Neither policies nor their histories are reset or notified. The oracle uses the best banner at each visit.

![Fixed versus changing rates](changing_rates.png)

| Policy | Fixed regret [95% CI] | Swap regret [95% CI] | New best, visits 5,001–6,000 | New best, visits 9,001–10,000 |
|---|---:|---:|---:|---:|
| Uniform A/B/n | 170.02 [169.86, 170.17] | 169.90 [169.75, 170.06] | 20.09% | 20.02% |
| Epsilon-greedy (epsilon=0.1) | 60.38 [54.10, 66.67] | 134.93 [130.37, 139.49] | 2.95% | 19.87% |
| UCB1 | 144.75 [144.12, 145.39] | 149.32 [148.74, 149.91] | 25.57% | 29.31% |
| Thompson Sampling | 46.38 [43.74, 49.01] | 116.64 [113.64, 119.65] | 3.87% | 42.18% |

Epsilon-greedy has the largest observed absolute increase (+74.55 regret), followed by Thompson Sampling (+70.27); their paired 95% effect intervals are [66.89, 82.20] and [66.34, 74.19]. Both learned that banner 0 was poor before the change and initially choose it rarely. Accumulated means and posterior evidence take time to reverse. Thompson Sampling eventually increases its new-best share to 42.18%, while epsilon-greedy reaches only 19.87%. UCB1 continues exploring under-sampled arms and reacts sooner, but its already high baseline regret increases by 4.57 [3.92, 5.21]. Uniform remains near 20% new-best selection; its change of −0.11 [−0.32, 0.09] is consistent with no mean effect. Small deterioration does not imply good absolute performance.

## 2. Two-hour delayed feedback

Rates stay fixed. One visitor arrives per minute. For delay 120, the outcome generated at visit t is revealed immediately before selecting at visit t+120, whether it is 0 or 1. For delay 0, selection and reward generation precede the immediate update, as in the baseline. No pending reward is used and no outcome is imputed. Each delayed run ends with 10,000 shown, 9,880 observed, and 120 pending; the pending tail is not flushed into decisions or counted as revealed. Per-arm shown, observed, and conversion counts are saved separately in each archive.

Epsilon-greedy and UCB1 randomly choose among arms with zero observed outcomes, including arms already shown with pending feedback. Thus all first 120 choices are uniform, with repetition. They stay in this initialization rule until every arm has an observed outcome. Epsilon-greedy then uses revealed conversions / revealed counts and its usual 0.1 exploration probability. UCB1 uses the actual visitor number t and revealed count n in sqrt(2 ln(t)/n). Zero denominators are avoided by the initialization rule. Equal maximum scores break uniformly at random. Thompson Sampling draws from unchanged priors/posteriors until feedback arrives; only revealed successes and failures change its parameters. Uniform ignores outcomes.

![Immediate versus delayed feedback](delayed_feedback.png)

| Policy | Immediate regret [95% CI] | Delayed regret [95% CI] | Paired delayed − immediate [95% CI] |
|---|---:|---:|---:|
| Uniform A/B/n | 170.02 [169.86, 170.17] | 170.02 [169.86, 170.17] | +0.00 [0.00, 0.00] |
| Epsilon-greedy (epsilon=0.1) | 60.38 [54.10, 66.67] | 44.97 [40.33, 49.61] | -15.41 [-22.67, -8.16] |
| UCB1 | 144.75 [144.12, 145.39] | 145.91 [145.30, 146.51] | +1.16 [0.34, 1.97] |
| Thompson Sampling | 46.38 [43.74, 49.01] | 47.05 [44.41, 49.70] | +0.68 [-3.10, 4.45] |

Epsilon-greedy changes most: its measured regret improves by 15.41. Delay prolongs randomized initialization, plausibly reducing commitment to an early lucky banner. That mechanism is consistent with the decision rule, but this experiment does not separately identify the contribution of initialization versus later delayed updates. It is not evidence that delay generally improves learning. UCB1 worsens slightly: it uses stale, smaller evidence counts while the visitor clock continues. Thompson Sampling changes by only +0.68 with a paired interval containing zero, so a mean degradation is not established. Uniform has identical choices and regret for every paired run.

## 3. Very close arms

Only the last banner rate changes: [0.02, 0.02, 0.02, 0.03, 0.04] versus [0.02, 0.02, 0.02, 0.03, 0.031]. Feedback is immediate. Banner 4 is uniquely best in both. Best-banner share is measured over all 10,000 visitors, not just the final decision.

![Wider versus close top-arm gap](close_arms.png)

| Policy | Wider-gap regret [95% CI] | Close-gap regret [95% CI] | Wider-gap best share | Close-gap best share |
|---|---:|---:|---:|---:|
| Uniform A/B/n | 140.02 [139.91, 140.14] | 68.01 [67.93, 68.08] | 19.98% | 19.98% |
| Epsilon-greedy (epsilon=0.1) | 51.95 [45.99, 57.91] | 27.53 [24.21, 30.86] | 62.81% | 41.26% |
| UCB1 | 125.23 [124.79, 125.68] | 62.15 [61.91, 62.39] | 26.66% | 22.94% |
| Thompson Sampling | 41.34 [39.26, 43.41] | 29.25 [27.83, 30.67] | 72.90% | 42.58% |

Thompson Sampling has the largest drop in best-banner share (72.90% to 42.58%, a 30.32 percentage-point drop), followed by epsilon-greedy (62.81% to 41.26%). Their sampled posteriors or empirical means struggle to distinguish 3% from 3.1%. UCB1 falls from 26.66% to 22.94%; its broad exploration already limits best-arm allocation. Uniform stays at 19.98% exactly under paired seeds.

Nevertheless, cumulative regret falls for every policy. Choosing the runner-up costs 0.001 per visit instead of 0.01, and choosing one of the three 2% arms costs 0.011 instead of 0.02. Thus lower regret does not mean more reliable identification: the mistakes are cheaper. Epsilon-greedy has a slightly lower close-arm point estimate than Thompson Sampling, but these mean confidence intervals overlap; the table alone does not establish a reliable ordering.

## Validation and reproduction

Seven tests cover exact agreement with the original immediate runner, the switch boundary, delayed successes and failures, initialization, the UCB visitor clock, and existing baseline checks. Eight full 10,000-visitor zero-delay trajectories match saved baseline trajectories bit-for-bit (two runs per policy). All 200 switch trajectories per policy match baseline before the switch. Every new run checks monotone regret, exposure totals, revealed counts, and conversion counts; Thompson parameters are checked against revealed outcomes. Uniform delayed trajectories match baseline exactly, and uniform choices match across the wide/close conditions. summary.csv includes selection-share confidence intervals; paired_differences.csv contains effect intervals. Archives preserve per-run regret, choices, and per-arm counts.

From the project folder:

```bash
.venv/bin/python stress_experiments.py --horizon 10000 --runs 200 --seed 42 --workers 4
```

Add `--reuse` to regenerate the figures, tables, and report from matching cached batches. A non-default seed/run count requires a matching baseline generated by baseline_experiment.py. Checks: `.venv/bin/python -m unittest test_stress_experiments.py test_baseline_experiment.py`.
