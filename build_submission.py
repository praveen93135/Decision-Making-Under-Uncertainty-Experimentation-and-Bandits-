"""Build the three-page submission from saved data; no external PDFs or network."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'submission'
LABELS = ['Uniform A/B/n', 'Epsilon-greedy', 'UCB1', 'Thompson Sampling']
KEYS = ['UniformPolicy', 'EpsilonGreedyPolicy', 'UCB1Policy', 'ThompsonSamplingPolicy']
COLORS = ['#377eb8', '#e68619', '#34884b', '#c53b49']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'font.size': 10})


def rows(path):
    with (ROOT / path).open() as handle:
        return list(csv.DictReader(handle))


def summary(values):
    mean = values.mean(axis=0)
    half = 1.96 * values.std(axis=0, ddof=1) / np.sqrt(values.shape[0])
    return mean, mean-half, mean+half


class Page:
    def __init__(self, number, title, subtitle, total=3,
                 footer='Stationary baseline and controlled stress experiments'):
        self.fig = plt.figure(figsize=(8.27, 11.69), facecolor='white')
        self.y = 785
        self.artists = []
        self.line('PROBLEM C  /  EXPERIMENTATION AND BANDITS', 9, '#315c78')
        self.y -= 7
        self.line(title, 21, '#153a52', bold=True)
        self.line(subtitle, 10, '#52616b')
        self.y -= 12
        self.fig.text(.075, .035, footer, fontsize=8, color='#52616b')
        self.fig.text(.925, .035, f'{number} / {total}', ha='right', fontsize=8, color='#52616b')

    def line(self, text, size=10.5, color='#202a31', bold=False):
        a = self.fig.text(.075, self.y/(11.69*72), text, va='top', fontsize=size,
                          color=color, weight='bold' if bold else 'normal')
        self.artists.append(a)
        self.y -= size*1.38

    def paragraph(self, text, size=10.5, width=94):
        renderer = self.fig.canvas.get_renderer()
        font = FontProperties(family='DejaVu Sans', size=size)
        line = ''
        for word in text.split():
            candidate = (line + ' ' + word).strip()
            pixels = renderer.get_text_width_height_descent(candidate, font, ismath=False)[0]
            if line and pixels > self.fig.bbox.width * .85:
                self.line(line, size)
                line = word
            else:
                line = candidate
        if line:
            self.line(line, size)
        self.y -= 6

    def heading(self, text):
        self.y -= 3
        self.line(text, 12, '#153a52', True)
        self.y -= 3

    def equation(self, text):
        top = self.y
        self.line(text, 12)
        extent = self.artists[-1].get_window_extent(self.fig.canvas.get_renderer())
        self.y = top - extent.height / self.fig.dpi * 72 - 9

    def table(self, headers, data, widths, row_height=26, size=9.5):
        height = row_height*(len(data)+1)
        ax = self.fig.add_axes([.075, (self.y-height)/(11.69*72), .85, height/(11.69*72)])
        ax.axis('off')
        table = ax.table(cellText=data, colLabels=headers, colWidths=widths,
                         cellLoc='left', colLoc='left', bbox=[0,0,1,1])
        table.auto_set_font_size(False)
        table.set_fontsize(size)
        for (r,c), cell in table.get_celld().items():
            cell.set_edgecolor('#d3dde5')
            cell.set_linewidth(.5)
            if r==0:
                cell.set_facecolor('#153a52'); cell.get_text().set_color('white')
                cell.get_text().set_weight('bold')
            elif r%2:
                cell.set_facecolor('#f1f5f8')
        self.y -= height+12

    def save(self, pdf):
        assert self.y > 48, f'Page content exceeds bottom margin: {self.y}'
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        bbox = self.fig.bbox
        for artist in self.artists:
            extent = artist.get_window_extent(renderer)
            assert extent.x1 <= bbox.x1-20, f'Text clipped at right: {artist.get_text()}'
            assert extent.y0 > 25, f'Text clipped at bottom: {artist.get_text()}'
        pdf.savefig(self.fig)
        plt.close(self.fig)


def charts(axes, curves, size=9):
    t=np.arange(1,10001)
    for index,(label,key,color) in enumerate(zip(LABELS,KEYS,COLORS)):
        mean,lo,hi=summary(curves[key])
        for j,ax in enumerate(axes):
            if j==1 and index not in (1,2): continue
            ax.plot(t, mean, label=label, color=color, linewidth=1.6)
            ax.fill_between(t,lo,hi,color=color,alpha=.2)
    for ax in axes:
        ax.set_xlabel('Visitors',fontsize=size)
        ax.set_ylabel('Cumulative regret\n(expected conversions lost)',fontsize=size)
        ax.tick_params(labelsize=size-1)
        ax.grid(alpha=.2)
        ax.legend(fontsize=size-1,loc='upper left')
        ax.set_ylim(bottom=0)
    axes[0].set_xlim(0,10000)
    axes[1].set_xscale('log'); axes[1].set_xlim(1,10000)
    axes[0].set_title('Baseline: all four policies',fontsize=size+1)
    axes[1].set_title('Growth diagnostic: log horizontal axis',fontsize=size+1)


def main():
    OUT.mkdir(exist_ok=True)
    baseline=rows('baseline_results/summary.csv')
    stress=rows('stress_results/summary.csv')
    paired=rows('stress_results/paired_differences.csv')
    meta=json.loads((ROOT/'baseline_results/metadata.json').read_text())
    assert (meta['horizon'],meta['runs'],meta['master_seed'],meta['epsilon'])==(10000,200,42,.1)
    np.testing.assert_array_equal(meta['rates'],[.02,.025,.03,.04,.05])
    with np.load(ROOT/'baseline_results/trajectories.npz') as archive:
        curves={key:archive[key] for key in KEYS}
    for row,key in zip(baseline,KEYS):
        assert curves[key].shape==(200,10000)
        np.testing.assert_allclose([float(row[c]) for c in ('mean_final_regret','ci_lower','ci_upper')],
                                   summary(curves[key][:,-1]))
    def s(condition,index):return next(r for r in stress if r['condition']==condition and r['policy']==baseline[index]['policy'])
    def p(condition,index):return next(r for r in paired if r['condition']==condition and r['policy']==baseline[index]['policy'])
    def mean(condition,index):return float(s(condition,index)['mean_final_regret'])
    def pct(condition,index,field='best_fraction'):return 100*float(s(condition,index)[field])
    def base(index):return float(baseline[index]['mean_final_regret'])
    # Validate every stress figure cited below against raw saved arrays.
    for condition in ('switch','delay120','wide','close'):
        for index,key in enumerate(KEYS):
            with np.load(ROOT/f'stress_results/{condition}_{key}.npz') as archive:
                np.testing.assert_allclose(summary(archive['regrets'][:,-1]),
                    [float(s(condition,index)[c]) for c in ('mean_final_regret','ci_lower','ci_upper')])
                if condition in ('wide','close'):
                    np.testing.assert_allclose((archive['arms']==4).mean(),float(s(condition,index)['best_fraction']))
                if condition=='switch':
                    for window,arms in [('first',archive['arms'][:,5000:6000]),('last',archive['arms'][:,-1000:])]:
                        np.testing.assert_allclose((arms==0).mean(),float(s(condition,index)[f'new_best_{window}_1000']))
    walkthrough=(ROOT/'walkthrough.md').read_text()
    spoken=' '.join(line for line in walkthrough.splitlines() if line and not line.startswith(('#','[')))
    word_count=len(spoken.split())
    assert 600<=word_count<=650,word_count
    expected_script=[f'{base(i):.2f}' for i in range(4)]+[
        f'{mean("switch",3):.2f}',f'{pct("switch",3,"new_best_first_1000"):.2f}',
        f'{pct("switch",3,"new_best_last_1000"):.2f}']
    assert all(number in walkthrough for number in expected_script)
    assert np.isclose(.05-.02,.03)
    assert np.isclose(.1*(.05-np.mean(meta['rates'])),.0017)
    assert np.isclose(10000*(.05-np.mean(meta['rates'])),170)
    fig,axes=plt.subplots(1,2,figsize=(12.6,4.6),layout='constrained')
    charts(axes,curves,size=11)
    fig.savefig(OUT/'baseline_comparison.png',dpi=180);plt.close(fig)

    with PdfPages(OUT/'report.pdf', metadata={'Title':'Problem C: Learning to select a banner',
                 'Author':'', 'Subject':'Tasks 1–5: simulation, theory and controlled experiments',
                 'CreationDate':None,'ModDate':None}) as pdf:
        page=Page(1,'Learning to select a banner','Approach, policy rules and mathematical expectations')
        page.paragraph('A product team chooses a homepage banner for each visitor while learning which banner '
                       'converts best. The simulator supports K arms; the baseline uses five. For arm i, '
                       'the reward is an independent Bernoulli draw with hidden probability p_i. Policies '
                       'receive K and only the selected arm’s revealed outcome, never the true rates.')
        page.equation(r'$Y_t\mid A_t=i\sim\mathrm{Bernoulli}(p_i),\qquad R_T=\sum_{t=1}^{T}(p^*-p_{A_t})$')
        page.paragraph('Here p* is the best rate and the arm gap is Delta_i = p* − p_i. R_T measures '
                       'expected conversions lost: an evaluator sums probability gaps, rather than comparing '
                       'two noisy realized totals. Its average across runs estimates expected regret.')
        page.heading('Four policies; the same observation interface')
        page.paragraph('Uniform A/B/n chooses each arm with probability 1/K. Epsilon-greedy first tries '
                       'every arm, then explores uniformly with fixed epsilon = 0.1; otherwise it maximizes '
                       'the observed conversion rate. UCB1 also initializes every arm, then maximizes its '
                       'observed mean plus an uncertainty bonus. Thompson Sampling draws one rate from each '
                       'arm’s Beta posterior and picks the largest. Ties are broken randomly.')
        page.heading('Beta–Bernoulli learning [1, Algorithm 2]')
        page.paragraph('For one arm, multiply a Beta(alpha, beta) prior by the likelihood of s successes '
                       'and f failures. Factors independent of the probability cancel on normalization:')
        page.equation(r'$p(\theta\mid D)\ \propto\ \theta^{\alpha-1}(1-\theta)^{\beta-1}\theta^s(1-\theta)^f$')
        page.equation(r'$p(\theta\mid D)=\frac{\theta^{\alpha+s-1}(1-\theta)^{\beta+f-1}}{B(\alpha+s,\beta+f)}$')
        page.paragraph('Thus the posterior is Beta(alpha+s, beta+f). The implementation starts each arm at '
                       'Beta(1,1); a revealed reward r adds r to alpha and 1−r to beta for that arm only.')
        page.heading('UCB1: optimism from Hoeffding [2]')
        page.equation(r'$\Pr(\mu-\widehat\mu_n\geq b)\leq e^{-2nb^2}=t^{-4}\quad\Rightarrow\quad b=\sqrt{2\ln(t)/n}$')
        page.paragraph('For independent rewards in [0,1], this one-sided bound gives the index mean + b. '
                       'Fewer observations mean a larger bonus. Here t is the visitor number and n the '
                       'arm’s revealed-outcome count. A full adaptive proof controls all possible sample '
                       'counts; the summable tail choice supports that argument.')
        page.heading('Growth under stationary rates and fixed positive gaps')
        page.equation(r'$\mathbb{E}[R_T]\leq 8\sum_{i:\Delta_i>0}\frac{\ln T}{\Delta_i}+ (1+\pi^2/3)\sum_i\Delta_i=O(\log T)$')
        page.paragraph('For UCB1, this is a gap-dependent upper bound, not a finite-horizon ranking [2]. '
                       'For fixed Epsilon-greedy, uniform exploration alone costs epsilon × (p* − mean(p)) '
                       '= 0.1 × (0.05 − 0.033) = 0.0017 per visitor after initialization. Including the '
                       'first five visits gives E[R_T] ≥ 0.085 + 0.0017(T−5), hence linear growth. '
                       'Greedy errors add loss; with consistent estimates, E[R_T]/T tends to 0.0017.')
        page.save(pdf)

        page=Page(2,'Baseline: learning has a cost','200 independent runs per policy; 10,000 visitors per run')
        page.paragraph('Rates: [0.02, 0.025, 0.03, 0.04, 0.05]; immediate feedback; epsilon = 0.1. '
                       'Master seed 42 spawns distinct streams for each policy, run, and simulator/policy '
                       'pair. Every run starts with a fresh simulator and policy.')
        chart_height=195
        bottom=(page.y-chart_height)/(11.69*72)
        ax1=page.fig.add_axes([.12,bottom+.04,.36,.17])
        ax2=page.fig.add_axes([.61,bottom+.04,.35,.17])
        charts([ax1,ax2],curves,size=8.5)
        page.y-=chart_height+15
        page.paragraph('Figure 1. Mean cumulative regret with pointwise 95% confidence bands. Left: '
                       'linear visitor axis, all four policies. Right: logarithmic visitor axis and linear '
                       'regret axis, UCB1 versus fixed Epsilon-greedy.',size=9.5,width=102)
        page.heading('Final cumulative regret: expected conversions lost')
        table=[[LABELS[i],f"{float(r['mean_final_regret']):.2f}",
                f"[{float(r['ci_lower']):.2f}, {float(r['ci_upper']):.2f}]"] for i,r in enumerate(baseline)]
        page.table(['Policy','Mean regret','Pointwise 95% CI'],table,[.43,.23,.34],row_height=22)
        page.paragraph('At each visitor number, the interval is mean ± 1.96 × sample SD / sqrt(200), '
                       'with sample variance denominator 199. These are intervals for the mean, not '
                       'individual-run ranges or simultaneous bands.')
        page.paragraph(f'Thompson Sampling has the lowest mean regret: {base(3):.2f}, compared with '
                       f'{base(0):.2f} for Uniform A/B/n—about {base(0)-base(3):.2f} fewer expected '
                       'conversions lost over 10,000 visits. Uniform’s theoretical expectation is '
                       '10,000 × (0.05 − 0.033) = 170, inside its observed confidence interval.')
        page.heading('Does this horizon reveal the theoretical rates?')
        u1=curves['UCB1Policy'][:,999].mean()/1000;u2=base(2)/10000
        e1=curves['EpsilonGreedyPolicy'][:,999].mean()/1000;e2=base(1)/10000
        page.paragraph('A sustained straight line on the right would suggest logarithmic growth. '
                       'UCB1 still bends upward: this horizon does not establish its asymptotic regime. '
                       f'From 1,000 to 10,000 visitors, UCB1 regret per visitor falls from {u1:.6f} '
                       f'to {u2:.6f}; Epsilon-greedy falls from {e1:.6f} to {e2:.6f}, above 0.0017. '
                       'Low rates and small gaps slow learning. A better asymptotic guarantee need not '
                       'give lower regret at this finite horizon.',size=10)
        page.save(pdf)

        page=Page(3,'Stress tests: what changes, what breaks','One feature changes at a time; all policy settings stay fixed')
        page.paragraph('Each condition uses 200 runs per policy and 10,000 visitors, paired by seed. '
                       'The immediate baseline is reused. Regret uses the best rate at each visit.')
        page.table(['Scenario','Controlled change','Numerical finding'],[
            ['Changing rates','Swap arms 0 and 4\nafter visit 5,000',
             f'Thompson Sampling regret\n{base(3):.2f} → {mean("switch",3):.2f}'],
            ['Delayed feedback','Both outcomes arrive\n120 visitors later',
             f'Epsilon-greedy regret\n{base(1):.2f} → {mean("delay120",1):.2f}'],
            ['Close arms','Top rates: 3% vs 4%\nbecome 3% vs 3.1%',
             f'Thompson Sampling best share\n{pct("wide",3):.2f}% → {pct("close",3):.2f}%'],
        ],[.22,.34,.44],row_height=36,size=9.5)
        page.heading('Changing rates: old evidence can delay adaptation')
        page.paragraph(f'Thompson Sampling selects the new best arm in {pct("switch",3,"new_best_first_1000"):.2f}% '
                       f'of the first 1,000 post-switch visits and {pct("switch",3,"new_best_last_1000"):.2f}% '
                       'of the last 1,000. Old evidence slows adaptation. Epsilon-greedy’s regret rises by '
                       f'{mean("switch",1)-base(1):.2f}, versus {mean("switch",2)-base(2):.2f} for UCB1, '
                       'which continues sampling uncertain arms but already has high baseline regret.')
        page.heading('Delayed feedback: cold-start behavior matters')
        delay=p('delay120',1)
        page.paragraph('At one visitor per minute, outcome t arrives before decision t+120. Each run ends '
                       'with 10,000 exposures, 9,880 revealed outcomes and 120 pending. Pending outcomes '
                       'never update estimates. Epsilon-greedy and UCB1 choose randomly among arms with '
                       'zero revealed outcomes, even if exposures are pending. UCB1 uses visitor time '
                       'and observed counts; maximum-score ties are random.')
        page.paragraph(f'Epsilon-greedy’s paired regret change is {float(delay["mean_difference"]):.2f} '
                       f'[95% CI {float(delay["ci_lower"]):.2f}, {float(delay["ci_upper"]):.2f}]. '
                       'Longer randomized initialization may reduce early commitment, but that mechanism is not '
                       'isolated. Uniform is unchanged; Thompson Sampling’s paired interval crosses zero.')
        page.heading('Close arms: identification and opportunity cost differ')
        page.paragraph('The comparison is [0.02, 0.02, 0.02, 0.03, 0.04] versus the same list with '
                       f'0.031 last. Thompson Sampling’s regret falls from {mean("wide",3):.2f} to '
                       f'{mean("close",3):.2f}, despite its lower best-banner share. Confusing the top '
                       'two arms costs only 0.001 instead of 0.01 per visit. Lower regret can therefore '
                       'reflect cheaper mistakes, rather than better identification.')
        page.heading('Limits and sources')
        page.paragraph('These simulations test decision rules, not real-world causal lift; user heterogeneity '
                       'and dependence are omitted. Chapelle and Li use a different Chernoff UCB index, '
                       'larger horizons and batched updates [1], so this is not a replication. '
                       'Task 6 is covered by the separate recommendation memo; optional LinUCB remains pending.',size=10)
        page.paragraph('[1] Chapelle & Li (2011). An Empirical Evaluation of Thompson Sampling. NeurIPS 24, '
                       'Section 2 / Algorithm 2; Section 3 / Figure 1. [2] Auer, Cesa-Bianchi & Fischer (2002). '
                       'Finite-time Analysis of the Multiarmed Bandit Problem. Machine Learning 47:235–256, '
                       'Theorem 1 and Hoeffding proof. DOI: 10.1023/A:1013689704352.',size=8.5,width=118)
        # Clickable public references; PDF generation does not fetch either source.
        page.fig.text(.075,.065,'[1] Official paper',fontsize=8,
                      url='https://proceedings.neurips.cc/paper/2011/file/e53a0a2978c28872a4505bdb51db06dc-Paper.pdf',color='#315c78')
        page.fig.text(.36,.065,'[2] Published article',fontsize=8,
                      url='https://doi.org/10.1023/A:1013689704352',color='#315c78')
        page.save(pdf)
        assert pdf.get_pagecount()==3
    inputs=['baseline_results/summary.csv','baseline_results/metadata.json','stress_results/summary.csv',
            'stress_results/paired_differences.csv','walkthrough.md']
    verification={'pdf_pages':3,'walkthrough_spoken_words':word_count,
                  'walkthrough_all_words':len(walkthrough.split()),
                  'word_count_rule':'whitespace-separated words; spoken count excludes headings and bracketed plot cues',
                  'numeric_checks':'baseline and stress values checked against raw archives; cited walkthrough values checked',
                  'inputs_sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in inputs}}
    (OUT/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    print(json.dumps(verification,indent=2))


if __name__=='__main__':
    main()
