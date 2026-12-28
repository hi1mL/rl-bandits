# Research log

This is the record of my N-bandit Exploration-Exploitation project in the order it happened. These records are from November 10-29, and predate the updated pre-registration approach. For each experiment I wrote down what I initially expected and why **before** it ran, then added the results underneath. The results had no conflict with my predictions. For intuition, I used Richard S. Sutton's *Reinforcement Learning: An Introduction*.

**How to check the order:** from Entry 3 on, each prediction will be posted publicly (on X and on GitHub) before the experiment runs, and linked from its entry. Entries 0-2 will not be exclusively featured since they were recorded before this change of approach.

**Who did what:** I wrote the predictions, the interpretations and the decisions about what to test next. The code was written with AI assistance (Claude Opus 5), after I hand-built a first prototype (Entry 1).

| # | Entry | Prediction written | Result |
|---|---|---|---|
| 0 | [Question and hypotheses](#entry-0-the-question-and-hypotheses) | by Nov 15, 2026 | — |
| 1 | [Rebuilding the textbook results by hand](#entry-1-rebuilding-the-textbook-results-by-hand) | during, Nov 16–25 | Nov 16–25 |
| 2 | [Subset A: rewards that never change](#entry-2-subset-a-rewards-that-never-change) | by Nov 15 (H1, H2) | Nov 25 |
| 3 | [Subset B: the shuffle](#entry-3-subset-b-the-shuffle) | by Dec 17 | Dec 17 |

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

*Prediction written: December 17, 2026* · *Public post: https://x.com/kevin0ay/status/2133426413453631679* · *(Date and link added Dec 19, after the  run and predictions. The X post's timestamp also differs, displaying Dec 16)*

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
*Reasoning: not written down before the results. The one piece I did record beforehand (Dec 14, in my notes) was w.r.t. decaying ε, saying: as decaying ε shrinks, the strategy starts sticking more with what it already, so it should probably adapt very very slowly.*

----------------SUBSET B RESULTS----------------------
**Run:** Dec 17, 2026, after the predictions above were posted. Setup as planned: 2,000 bandits per configuration, 10,000 steps, shuffle at step 5,000, held-out seed 1000, settings from Subset A (not re-tuned). Every configuration faced the same bandits and the same shuffle. The best arm actually moved in 90.5% of runs; in the rest, the shuffle happened to leave it in place.

Figures: [best-arm picks over time](figures/subset_b_shuffle.png) · [reward lost after the shuffle](figures/subset_b_regret.png) · raw numbers: [results/subset_b.json](results/subset_b.json)

**Reward lost after the shuffle** (total regret from step 5,000 to 10,000; lower is better; ± = 95% confidence interval):

| Strategy | Sample average | Constant α = 0.1 |
|---|---|---|
| UCB | **1,772 ± 106** | **223 ± 13** |
| Softmax | 4,099 ± 125 | 592 ± 21 |
| Fixed ε | 5,160 ± 168 | 886 ± 23 |
| Decaying ε | 5,766 ± 196 | 1,512 ± 93 |
| Greedy | 6,812 ± 207 | 1,513 ± 96 |

**Best-arm picks before and after the shuffle:**

| Strategy · rule | Before (steps 4,000–4,999) | End (steps 9,000–9,999) | Steps to get back to its before level | Late picks still on the OLD best arm | Runs stuck (<10% best-arm picks at end) |
|---|---|---|---|---|---|
| UCB · sample avg | 96.5% | 74.5% | never | 10.2% | 24.3% |
| Softmax · sample avg | 74.9% | 51.3% | never | 24.1% | 25.7% |
| Fixed ε · sample avg | 86.1% | 36.1% | never | 41.7% | 59.2% |
| Decaying ε · sample avg | 84.3% | 22.7% | never | 57.6% | 76.6% |
| Greedy · sample avg | 35.6% | 16.0% | never | 33.6% | 83.5% |
| UCB · constant α | 85.3% | 87.0% | 3,691 | 0.8% | 10.1% |
| Softmax · constant α | 74.1% | 74.5% | 1,954 | 3.6% | 2.4% |
| Fixed ε · constant α | 82.3% | 82.0% | 3,520 | 2.2% | 1.5% |
| Decaying ε · constant α | 84.2% | 55.3% | never | 10.1% | 43.6% |
| Greedy · constant α | 59.6% | 54.4% | never | 10.0% | 45.1% |

"Steps to get back" uses a 100-step moving average. "Never" means not within the remaining 5,000 steps. "Late picks still on the OLD best arm" counts only runs where the best arm actually moved, in the last 1,000 steps.

**Against my four questions:**
1. **Ranking:** by reward lost after the shuffle, the order was UCB, softmax, fixed ε, decaying ε, greedy, the same under both learning rules. With constant α, decaying ε and greedy were tied.
2. **Learning rule:** constant α didn't change the order, but it cut the reward lost after the shuffle for every strategy: about 8× for UCB, 7× for softmax, 5.8× for fixed ε, 4.5× for greedy and 3.8× for decaying ε.
3. **Never recovered:** with sample averages, no strategy got back to its pre-shuffle level within 5,000 steps. Decaying ε still sent 57.6% of its late picks to the old best arm. With constant α, greedy and decaying ε never got back; about 44% of their runs were stuck.
4. **H3:** fixed ε adapted better than decaying ε and greedy under both rules, but worse than UCB and softmax.

**Other observations:**
- Constant α changed behavior **before** the shuffle too: UCB's best-arm picks were 85.3% with constant α vs 96.5% with sample averages, and greedy's were 59.6% vs 35.6%.
- **Supplementary measure, added after the first run (not in my plan above):** the planned "back to its own before level" measure is harsh on strategies that started high, so I also measured steps until best-arm picks reached a common 50%. With constant α: UCB 104, softmax 156, fixed ε 439, greedy 1,439, decaying ε 1,671. With sample averages, only UCB (971) and softmax (4,143) reached 50% at all.

**Limitations:** the settings were tuned for Subset A, where nothing changes, and weren't re-tuned for a changing world. Only one α (0.1) was tested, with one abrupt shuffle at one point in time.

**Code changes for this run:** each bandit's shuffle is now chosen in advance, so every strategy faces the same change. The runner can also record which arm was chosen at each step. Neither change affects Subset A's results.

**Was I right?**
*My UCB prediction was correct, it did end up first. And my greedy prediction was also accurate; ending up last. However, decaying ε was not the second best again, and that position belongs to softmax instead. Decaying ε was the second first, being topped by fixed ε and leading greedy. 3 of my initial predictions were wrong.

**What I learned / what's next:**
*I severely underestimated softmax compared to decaying greedy. Additionally, despite UCB having the superior performance to all other 4 strategies, it takes nearly double the steps to get back to its before level comapred to Softmax.*


---

# Entry 4: Can You Beat UCB? (initial player predictions)

*Prediction written: December 21, 2026 · Public post: https://x.com/kevin0ay/status/2135089175661556122 ·*

**Setup:**
Players are given 10 slot machines to play and 100 pulls. Each machine shows the pull count and the average so far; the same information the algorithsm get.

Once all 100 pulls are used up, a final end screen shows each machine's true average. It compares the coins lost by the player with what was lost by UCB, Softmax, ε-greedy, decaying ε, and greedy, averaged over 1000 games.

The in-game algorithms are checked against the original study and match the Python numbers, within normal noise.

**My Predictions:**
1. More players than not will lose more coins over a 100-pull run than UCB, Softmax, and decaying ε, but potentially beat fixed ε and greedy, though this is a generalization of player decision-making.
 * Why? *UCB, Softmax, and decaying ε are most specially designed to catch the best machine the fastest, whereas human-decision making can likely differ far more and present its own biases that favor one machine over another, even if it isn't the best one.*
2. Players will most likely try all 10 machines, but try several of those 10 machines either too many or too few times to discover what the real highest average payout of a machine is, therefore losing out on lots of coins.
 * Why? *Having pre-conceived biases or biases that strengthen as they develop an initial idea of the reward of each machine. By this I mean: if a player feels that one machine tends to have a lower reward after two or three pulls than another machine, even if it happens to have a higher average payout, that player will likely not pull that same machine. This same effect might happen even after just one pull, or if one machine has a true lower average payout, even if their first initial pull on that machine was higher than a couple others, but decently lower after that first pull. A higher average first pull is convincing enough to influence a player to pull it more times after that than they should've. Thus, players will get stuck on certain machines that aren't the true best one, and waste pulls on others will low payouts, and ultimately a higher wasted coin count than UCB, Softmax, and decaying ε because human decision-making is not bias-free.*
3. Players will most likely either settle on a machine too early or too late compared to UCB.
 * Why? *Human decision-making is not bias-free, thus players are most likely to make a decision on the best machine before using enough pulls, or after wasting too many pulls on machcines that could've been deductively analyzed to have the unideal average payouts.*
4. Players will most likely behave like decaying ε; choosing between less and less machines as their pulls gradually run out, and eventually settling on one before then.
 * Why? *Settling on one machine after trying all machines and reasoning that it is probably the best one functions is a decision-making framework that operates very similarly to decaying ε. Neither process enters will any initial biases, and gradually as more pulls are used, both explore less and exploit the machine(s) believed to be the best.*

------------------------
**RESULTS**
*Recorded December 27, 2026.*

**Data:** 13 games played on dates Dec 22–27, 2026, through the "Can you beat UCB?" demo. One earlier game (Dec 21) was my own test and is left out. Games are anonymous, with 10 players total to play. Each game recorded the 10 machines' true averages and all 100 picks.

**Method:** each algorithm was replayed 2,000 times on each game's exact machines, so every comparison is on identical problems. Analysis: `analyze_humans.py`. Data, with dates and times removed: `results/human_games.csv`. Figure: [figures/humans.png](figures/humans.png).

**Results (median across the 13 games):**

| | People | UCB | Softmax | ε-greedy | Decaying ε | Greedy |
|---|---|---|---|---|---|---|
| Coins lost (lower is better) | **559** | 338 | 331 | 406 | 432 | 475 |
| Machines tried (of 10) | 10 | 10 | 6 | 6 | 9 | 3 |
| Pulls on the best machine | 34% | 55% | 51% | 41% | 48% | 35% |
| Settled on one machine from pull # | 65 | 85 | 85 | 86 | 92 | 8 |
| Times switching machines (of 99) | 26 | 37 | 22 | 13 | 36 | 2 |

Algorithm values are averages over their replays on each game's machines, then the median across games. "Settled from pull #" is the pull after which only the most-pulled machine was played.

**Main findings:**
- **Score:** people beat UCB in **1 of 13** games, and never beat every algorithm. In 9 of 13 games, the player lost more coins than all five algorithms. The median player lost **242 more coins than UCB** (95% confidence interval: 198 to 372).
- **Exploring:** people tried nearly every machine (median 10 of 10), and 5 of 13 began by trying all 10 in order, the way UCB does. But they switched machines less than UCB (26 vs. 37 times) and settled earlier (pull 65 vs. 85).
- **Two groups:** 6 of 13 players spent 60–72% of their pulls on the best machine, close to UCB. The other 7 spent only 4–34% there: they explored widely, then committed to a machine that wasn't the best.
- **Closest algorithm:** comparing each game's exploration stats (machines tried, pulls on the best, when they settled, switches, opening sweep) with each algorithm's, the closest match was decaying ε in 6 games, UCB in 5 and softmax in 2. This is a rough similarity measure, not a precise one.

**Limitations:** 13 games is a small sample, and with anonymous games I can't tell how many different people played. Four games were submitted within seven minutes of each other on Dec 27, possibly by one person. The game's text was in English, while some players were Spanish speakers who got instructions separately. Players were friends and family, not a random sample.


**Conclusions**
* *My predictions were somewhat accurate. (1) Players, on average, lost more coins than all algorithms, even greedy. However, on the games in which a player did outperform greedy or fixed ε, UCB and Softmax pretty much always outperformed the player. Only in one exceptional case did a player outperform UCB. (2 & 3) Players did indeed try all 10 machines, and tended to settle on a machine sooner than UCB. However, players also varied less across all 10 machine pulls. (4) Mostly supported. All 13 players narrowed over the 100-pull duration, and through the middle of the game, people tracked decaying ε almost exactly. 11 of 13 players settled on a single machine before their last pull, at a median of 65. 9 of 13 used just one machine in their final 20 pulls. However, players often started more like UCB (exploring more, 8.9 vs 7.1 machines, but committing harder, 1.6 machines vs 2.8). The main difference was the start and finishing aspect of prediction 4.*

**What I learned / what's next:**
* *Player behavior differs notably among players. Players often tried all 10 machines, and settled earlier (65 vs 85) and of 13, 7 attempts consisted of the player trying too many machines and settling on a machine that wasn't the best. Players are more likely to either settle too early or too late, and choose a machine they can't confidently say is the best, even after dozens of pulls. From here, I will wrap all the results from this investigation into one final X post and github wrap-up.*

