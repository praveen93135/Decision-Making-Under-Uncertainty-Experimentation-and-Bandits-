"""Build the one-page Task 6 recommendation from verified saved results."""
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from build_submission import Page

ROOT = Path(__file__).resolve().parent


def main():
    with (ROOT/'baseline_results/summary.csv').open() as handle:
        rows = {row['policy']: row for row in csv.DictReader(handle)}
    meta = json.loads((ROOT/'baseline_results/metadata.json').read_text())
    assert (meta['runs'], meta['horizon'], meta['epsilon']) == (200, 10000, 0.1)
    np.testing.assert_array_equal(meta['rates'], [.02, .025, .03, .04, .05])
    with np.load(ROOT/'baseline_results/trajectories.npz') as data:
        for policy, key in [('Uniform A/B/n', 'UniformPolicy'), ('Thompson Sampling', 'ThompsonSamplingPolicy')]:
            values = data[key]
            assert values.shape == (200, 10000)
            np.testing.assert_allclose(values[:, -1].mean(), float(rows[policy]['mean_final_regret']))
    uniform = float(rows['Uniform A/B/n']['mean_final_regret'])
    thompson = float(rows['Thompson Sampling']['mean_final_regret'])
    target = ROOT/'recommendation_memo.pdf'
    with PdfPages(target, metadata={'Title': 'Recommendation: testing the five banners',
                  'Author': '', 'Subject': 'Task 6 — product-manager memo',
                  'CreationDate': None, 'ModDate': None}) as pdf:
        page = Page(1, 'How to test the five banners', 'To: Product manager  |  Subject: choosing a testing approach',
                    total=1, footer='Task 6  /  Product recommendation')
        page.heading('Recommendation: learn while protecting conversions')
        page.paragraph('Use Thompson Sampling, a bandit method, when our main goal is to earn more '
                       'conversions while testing and banner performance is reasonably stable. It keeps '
                       'trying alternatives, but gradually sends more visitors to banners that look promising. '
                       'Before starting, confirm that impressions and conversions are recorded correctly and '
                       'define which action counts as a conversion. Update choices only when outcomes arrive; '
                       'do not treat a visitor whose conversion is still pending as a failure.',size=11)
        page.heading('The measured tradeoff')
        page.paragraph(f'Across 200 simulations of 10,000 visitors each, equal random allocation lost an average of '
                       f'{uniform:.2f} expected conversions compared with always showing the true best banner. '
                       f'Thompson Sampling lost {thompson:.2f}. That is about {uniform-thompson:.2f} additional '
                       'expected conversions retained during testing. These runs assumed fixed conversion '
                       'rates from 2% to 5% and immediate feedback; this is a simulation result, not a '
                       'promised increase on our website. The price of directing traffic toward likely '
                       'winners is that other banners receive less evidence, making a balanced comparison '
                       'harder to interpret.',size=11)
        page.heading('When I would choose a classic equal-split test')
        page.paragraph('Suppose we must select one banner for next quarter and present a defensible '
                       'comparison of all five designs before committing the launch budget. I would use '
                       'a classic randomized A/B/n test: give each banner 20% of visitors, keep the '
                       'assignment rule fixed, and agree on the measurement window and sample size before '
                       'launch. Allow the full conversion window to finish before comparing results. '
                       'This gives every design comparable exposure over the same period and makes '
                       'differences easier to explain. We accept some missed conversions during testing '
                       'in return for clearer evidence for a lasting decision.',size=11)
        page.heading('How I would manage the rollout')
        page.paragraph('For an ongoing campaign with quick feedback, I would choose the bandit and '
                       'monitor conversion quality as well as volume. If a promotion, audience shift, '
                       'or redesign changes the environment, I would reassess the test rather than trust '
                       'the old winner. Our changing-rates experiment showed that accumulated evidence '
                       'can slow adaptation. An equal split does not remove every measurement problem, '
                       'but it is the simpler choice when the priority is comparing designs rather than '
                       'maximizing conversions during the test.',size=11)
        page.y -= 8
        page.paragraph('Evidence: baseline_results/summary.csv, checked against the 200 saved trajectories '
                       'per policy; baseline_results/metadata.json; stress_results/results.md '
                       '(changing-rates experiment).',size=8.5)
        page.save(pdf)
        assert pdf.get_pagecount() == 1
    print(f'Created {target.name}: 1 page. Verified expected-conversion difference: {uniform-thompson:.4f}.')


if __name__ == '__main__':
    main()
