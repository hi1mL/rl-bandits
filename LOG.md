# Research log

This is the record of my N-bandit Exploration-Exploitation project in the order it happened. These records are from November 10-29, and predate the updated pre-registration approach. For each experiment I wrote down what I initially expected and why **before** it ran, then added the results underneath. The results had no conflict with my predictions. For intuition, I used Richard S. Sutton's *Reinforcement Learning: An Introduction*.

**How to check the order:** from Entry 3 on, each prediction will be posted publicly (on X and on GitHub) before the experiment runs, and linked from its entry. Entries 0-2 will not be exclusively featured since they were recorded before this change of approach.

**Who did what:** I wrote the predictions, the interpretations and the decisions about what to test next. The code was written with AI assistance (Claude Opus 5), after I hand-built a first prototype (Entry 1).

| # | Entry | Prediction written | Result |
|---|---|---|---|
| 0 | [Question and hypotheses](#entry-0-the-question-and-hypotheses) | by Nov 15, 2026 | — |
| 1 | [Rebuilding the textbook results by hand](#entry-1-rebuilding-the-textbook-results-by-hand) | during, Nov 16–25 | Nov 16–25 |
| 2 | [Subset A: rewards that never change](#entry-2-subset-a-rewards-that-never-change) | by Nov 15 (H1, H2) | Nov 25 |
| 3 | [Subset B: the shuffle](#entry-3-subset-b-the-shuffle) | *[date]* | not run yet |

---

## Entry 0: The question and hypotheses

*Written by Nov 15, 2026 in my project outline ([docs/project_outline.pdf](docs/project_outline.pdf)).*

**Question:** How do different exploration strategies affect an agent's ability to learn efficiently and adapt to changing reward environments?

**Plan:** compare ε-greedy (fixed and decaying), UCB and softmax on multi-armed bandits, in two settings:
- **Subset A:** reward conditions never change.
- **Subset B:** the reward conditions change partway through.

**Hypotheses** (verbatim from the outline):

| | Prediction and rationale |
**H1**: UCB will perform well in stationary environments because it accounts for uncertainty. 
**H2**: Decreasing-epsilon exploration may improve long-term stationary performance as the agent gradually moves toward exploitation. 
**H3**: Fixed-epsilon exploration may adapt better after reward changes because it continues exploring instead of committing to old estimates, and having to constantly re-adjust for changing rewards.

---

## Entry 1: Rebuilding the textbook results by hand


**What I did:** worked through Sutton & Barto, *Reinforcement Learning: An Introduction*, chapter 2, and hand-coded the 10-armed testbed and ε-greedy in NumPy, one step at a time.

**Result:** I was able to reproduce the book's Figure 2.2 on Nov 16 ([figures/fig2_2.png](figures/fig2_2.png)). With 2,000 runs, greedy (ε = 0) leveled off at about 34% best-arm picks, ε = 0.01 at about 62% and still rising, and ε = 0.1 at about 80%, matching the book.

**Things that went wrong along the way:**
- **My first run used 200 bandits instead of 2,000.** The curves were noisy, and greedy came out at 27% instead of about 1/3. The ordering was right but the numbers weren't reliable at that sample size.
- **Five bugs in my first full version.** Only one crashed. The other four ran fine and would have produced wrong graphs: an explore condition that never fired (`==` instead of `<`), a reward taken from the best arm instead of the chosen arm, an update rule that doubled the estimate each step, and a plot drawn on the wrong axes.

**A prediction I got wrong (Nov 21):** before testing softmax, I predicted that a **lower** temperature τ would spread choices **more evenly** across arms. The opposite happened. On estimates Q = [2, 1, 0]:

| τ | Probability of each arm |
|---|---|
| 0.1 | [0.99995, 0.00005, 0.000000002] |
| 10 | [0.367, 0.332, 0.301] |

**What I learned:**
*I initially associated a lower temperature with a less-biased result, but that prediction was completely opposite of what the results showed. A higher temperature actually produced an even distribution. This happens because as T (temperature) increases, the gap between A and B (say on estimates of [1,0]) shrink, smoothing their probabilities to a near 50-50 distribution, for two items. Under this entry, that would be 33-33-33.*

---

## Entry 2: Subset A, rewards that never change

*Run Nov 25, 2026. The predictions being tested are H1 and H2 from Entry 0.*

**Setup:**
- 10-armed testbed with 2,000 bandits per run.
- Each strategy's setting was tuned on one set of bandits (seed 0), then tested on 2,000 different bandits (seed 1000), so no strategy was scored on the runs it was tuned on.
- Main run: 1,000 steps. Long run, for H2: 5,000 steps.

**Tuned settings:** ε = 1/16 · decaying ε starting at 1, halving by step 10 · UCB c = 1 · softmax τ = 1/4.

**Results (1,000 steps; ± = 95% confidence interval):**

| Strategy | Total regret ↓ | Best arm picked, at end | Steps to reach 75% best-arm picks |
|---|---|---|---|
| UCB | **59 ± 1** | **92%** | **80** |
| Decaying ε | 135 ± 6 | 81% | 258 |
| Softmax | 139 ± 7 | 74% | 485 |
| Fixed ε | 207 ± 7 | 80% | 506 |
| Greedy (baseline) | 512 ± 27 | 38% | never |

**Results (5,000 steps):** UCB 83 ± 3 · decaying ε 296 ± 24 · softmax 483 ± 18 · fixed ε 632 ± 13.

Figures: [final comparison](figures/subset_a_final.png) · [parameter sensitivity](figures/subset_a_sweep.png) · [5,000 steps](figures/subset_a_long.png)

**Other measurements:**
- **Sensitivity to the setting:** UCB stayed within about 5% of its best result for any c from 1/16 to 2. Fixed ε and softmax dropped sharply when their setting was off.
- **Late in the 5,000-step run (steps 4,000–5,000):**

| Strategy | Picks a non-best arm | Average cost of each such pick | Runs stuck on a wrong arm |
|---|---|---|---|
| Fixed ε | 12% of steps | 0.83 | 6.6% |
| Decaying ε | 16% of steps | 0.22 | 15.3% |
| Softmax | 25% of steps | 0.34 | 1.3% |
| UCB | 4% of steps | 0.10 | 1.2% |

**Methodology note:** in the first tuning pass, the best decaying-ε setting sat at the edge of the range tested. I widened the range and reran to confirm it was a real optimum.

**H1 against the result:**
Supported. UCB had the lowest regret by far (59, vs. 135 for the next best), and near the end of the long run it chose a non-best arm only 4% of the time. Its best-arm picks kept rising, from 92% at 1,000 steps to 97% at 5,000. I think that's because its uncertainty bonus shrinks as it learns each arm, so it explores less on its own as it becomes more certain, which is the reason I gave in H1.

**H2 against the result:**
Not supported, by the measure I had in mind: picking the best arm. Decaying ε ended at 85% best-arm picks vs. 88% for fixed ε, and 15% of its runs got stuck on a wrong arm. I think ε shrinks before some runs have found the true best arm, so they settle for a near-best arm and stop exploring enough to find a better one. But by total regret, decaying ε did better: it lost about half as much reward as fixed ε, because the arms it got stuck on were usually close to the best.

**What I learned / what's next:**
What surprised me most was how often decaying ε got stuck. I also learned why it matters to measure both regret and % best arm: for decaying ε they gave opposite answers, and with only one of them I would have reached the wrong conclusion about H2.

Next: Subset B tests what happens when the best arm suddenly moves partway through. My predictions are in Entry 3, posted before the experiment runs.

---

## Entry 3: Subset B, the shuffle

*Prediction written: [date] · Public post: [link to X post or GitHub Issue] · **Fill this in and post it before the experiment runs.***

**Setup:**
- Each run is 10,000 steps.
- At step 5,000, each bandit's arm values are shuffled among its arms. The values stay the same, so the task is exactly as hard as before, but the best arm is (usually) somewhere new.
- Strategies: the same four tuned strategies from Subset A, plus greedy as a baseline.
- Each strategy runs twice:
  - **sample average:** every past reward counts equally.
  - **constant step size α = 0.1:** recent rewards count more.
- Measured:
  - % best-arm picks around the shuffle
  - how many steps after the shuffle each strategy needs to get back to its old level of best-arm picks
  - regret after the shuffle

**Questions to predict:**
1. After the shuffle, which strategy recovers fastest, and which slowest? Give a ranking.
2. Does switching from sample averages to a constant α change that ranking? For which strategies does it matter most?
3. Will any strategy fail to recover at all within the remaining 5,000 steps?
4. Based on your answers, do you expect H3 to hold?

**My predictions and reasoning:**
*[Your words. For each answer, say why. Then add one line on what result would prove you wrong.]*

*--- results go below this line, after the experiment runs ---*
