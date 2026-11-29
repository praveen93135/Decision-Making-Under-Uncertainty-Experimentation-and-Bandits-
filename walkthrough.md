# Five-minute walkthrough

## 0:00–0:50 — One visitor

I built a simulation of a product team choosing among five homepage banners. The challenge is to learn which banner converts best while avoiding unnecessary lost conversions during learning. In my baseline, the true conversion rates range from two percent to five percent, but the policy never sees those rates.

For each visitor, I ask the policy to select one banner. The simulator draws a fresh binary outcome using that banner’s probability: one means a conversion, and zero means no conversion. I then reveal that outcome to the policy and let it update its knowledge. The next visitor starts another decision. Only the simulator and evaluation code know the hidden probabilities.

## 0:50–1:50 — Four policies

I compare four ways of choosing. Uniform A/B/n selects every banner with equal probability on every visit, so it keeps collecting balanced evidence without concentrating on a winner.

Epsilon-greedy first tries every banner once. Afterward, it chooses uniformly at random ten percent of the time and otherwise chooses the banner with the highest observed conversion rate. That simple rule can exploit a good estimate, but an early lucky conversion can also mislead it.

UCB1 also starts by trying every banner. It adds an uncertainty bonus to each observed mean. Banners with fewer observations receive larger bonuses, encouraging exploration even when their current averages look poor. The bonus comes from Hoeffding’s inequality: it grows with the logarithm of the visitor number and shrinks with the number of observed outcomes, balancing estimated reward against uncertainty.

Thompson Sampling maintains a Beta distribution for each banner’s unknown rate. I start with Beta one, one. A conversion increments the first parameter; a failure increments the second. At each decision, I draw one possible rate from each posterior and choose the largest sample.

## 1:50–2:40 — Measuring learning

I measure cumulative regret in expected conversions lost. For example, choosing a banner with a two percent conversion rate when the best rate is five percent adds 0.03 regret. That is an expected opportunity cost, not a claim that this particular visitor would have converted under the better banner.

For stationary rates with fixed positive gaps, UCB1 has logarithmic expected regret growth. Fixed epsilon-greedy cannot achieve that because it keeps exploring forever. In this baseline, its random exploration alone costs 0.0017 expected conversions per visitor after initialization. A guarantee describes growth over time; it does not guarantee the best performance at every finite horizon.

## 2:40–3:40 — Baseline results

[Show `submission/baseline_comparison.png`.]

I ran 200 independent simulations per policy, each lasting 10,000 visitors. The shaded bands show pointwise 95 percent confidence intervals for mean cumulative regret.

Uniform A/B/n finished at 170.02 expected conversions lost, Epsilon-greedy at 60.38, UCB1 at 144.75, and Thompson Sampling at 46.38. Thompson Sampling therefore had the lowest mean regret in this baseline. Uniform allocation was also close to its theoretical expectation of 170, providing a useful sanity check.

The logarithmic horizontal axis helps inspect growth, but our UCB1 curve does not yet resemble a sustained straight line. Ten thousand visitors is too short to clearly demonstrate the asymptotic distinction with these small conversion rates and gaps.

## 3:40–5:00 — Stress test and lesson

[Show `stress_results/changing_rates.png`.]

My most informative stress test swaps the first and last banners’ rates halfway through. The policies are not told. Thompson Sampling’s regret rises from 46.38 to 116.64. It chooses the new best banner only 3.87 percent of the time in the first thousand visits after the switch, increasing to 42.18 percent in the last thousand.

I learned that accumulated evidence can become a liability when the environment changes. My policies remember everything, so confidence built before the switch can slow adaptation afterward. One limitation is that independent simulated visitors omit real traffic effects; these results explain behavior under controlled assumptions, not guaranteed performance on a live website.
