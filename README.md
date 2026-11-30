# Decision-Making Under Uncertainty

**Submission:** [Final report (PDF, 3 pages)](submission/report.pdf) · [Five-minute walkthrough](walkthrough.md) · [Product recommendation memo (PDF, 1 page)](recommendation_memo.pdf)

A product team must choose among five homepage banners while losing as few conversions as possible. Each visitor generates an independent Bernoulli outcome for the selected banner. The simulator and evaluator know the true probabilities; policies receive only the number of arms and revealed 0/1 outcomes.

The policies are **Uniform A/B/n** (uniform random allocation), **Epsilon-greedy** (fixed epsilon = 0.1 after initialization), **UCB1** (empirical mean plus a confidence bonus), and **Thompson Sampling** (independent Beta–Bernoulli posteriors). All support separate reproducible random streams.

## Quick start

Python 3.12 was used for verification. These commands use a POSIX shell (Linux/macOS); run them from the repository root after cloning:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python demo_policies.py
```

The demo runs 1,000 visitors per policy and prints pulls and conversions per banner. NumPy and Matplotlib are the only direct dependencies; no notebook, LaTeX installation, course PDF, or local research-paper copy is needed. Dependency versions are pinned to the saved experiment environment.

## Reproduce the experiments

```bash
.venv/bin/python baseline_experiment.py --horizon 10000 --runs 200 --seed 42
.venv/bin/python task3_analysis.py
.venv/bin/python stress_experiments.py --horizon 10000 --runs 200 --seed 42 --workers 4
.venv/bin/python build_submission.py
.venv/bin/python build_memo.py
```

The baseline uses rates `[0.02, 0.025, 0.03, 0.04, 0.05]` and immediate feedback. The stress runner changes one feature at a time: a halfway rate swap, a 120-visitor feedback delay, or a smaller top-arm gap. It reuses the matching baseline and runs 200 fresh simulations per policy per new condition. Full reproduction processes 40 million visitors and can take several minutes. Reduce `--workers` if memory or CPU is limited. Baseline horizon, run count and seed are configurable; the submission report describes the saved 10,000-visitor, 200-run, seed-42 experiment.

For report/figure regeneration using the results already included in the repository:

```bash
.venv/bin/python task3_analysis.py
.venv/bin/python stress_experiments.py --horizon 10000 --runs 200 --seed 42 --workers 4 --reuse
.venv/bin/python build_submission.py
.venv/bin/python build_memo.py
```

`--reuse` checks the cached configuration, replays eight baseline trajectories for verification, and regenerates the stress figures and report without rerunning all stress simulations. `build_submission.py` reads the saved arrays/CSVs, cross-checks submission numbers, and builds `submission/report.pdf`, `submission/baseline_comparison.png`, and `submission/verification.json`. `build_memo.py` regenerates the one-page `recommendation_memo.pdf` directly from the verified saved baseline results.

## Files and checks

- `banner_simulator.py`, `policies.py`: environment and four policy implementations.
- `baseline_results/`: 200-run trajectories, confidence bands, final summary, metadata, and baseline plot.
- `task3_results/`: detailed math/paper discussion and logarithmic-axis diagnostics.
- `stress_results/`: per-run data, three comparison figures, tables, and explanations.
- `submission/report.pdf`, `walkthrough.md`, `recommendation_memo.pdf`: final submission documents.

```bash
.venv/bin/python -m unittest test_baseline_experiment.py test_stress_experiments.py
.venv/bin/python audit_tasks.py
```

Regret is measured in **expected conversions lost**. Bands are pointwise 95% confidence intervals for the mean across runs, not ranges for individual runs. Delayed feedback keeps exposures separate from revealed outcomes; only revealed outcomes update policies. Paired conditions reuse corresponding random streams, while runs within each condition are independent.

**Scope:** Tasks 1–6 are complete, including the one-page product-manager recommendation. Optional contextual LinUCB remains pending.

**Submission verification:** [Final checks](submission/final_checks.json) record the clean-environment demo, seven passing tests, saved-data audit, and portable report regeneration. The report has 3 pages, the memo has 1 page, and the walkthrough has 607 spoken words (641 including headings and plot cues). Both PDFs were rendered and visually checked; all submission links point to tracked files.

Virtual environments, bytecode, caches, and the course PDF are excluded from Git. Research references use public URLs; simulation data, plots, and project-authored reports are retained.
