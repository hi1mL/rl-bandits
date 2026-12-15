# The Exploration–Exploitation Tradeoff

How do different exploration strategies affect an agent's ability to learn efficiently and adapt to changing reward environments?

This project compares four exploration strategies on multi-armed bandits:
- **ε-greedy** (fixed and decaying)
- **UCB**
- **softmax**

They're tested in two settings: one where rewards never change, and one where the best option suddenly moves.

## Progress

- [x] Hypotheses H1–H4 ([Entry 0](LOG.md#entry-0-the-question-and-hypotheses))
- [x] Rebuilt the textbook's results by hand ([Entry 1](LOG.md#entry-1-rebuilding-the-textbook-results-by-hand))
- [x] Subset A: rewards that never change ([Entry 2](LOG.md#entry-2-subset-a-rewards-that-never-change))
- [ ] Subset B: the shuffle ([Entry 3](LOG.md#entry-3-subset-b-the-shuffle))
- [ ] "Can you beat UCB?" interactive demo
- [ ] Project page

## Files

| File | What it does |
|---|---|
| `LOG.md` | The research log: predictions, results and what I learned |
| `bandits.py` | The 10-armed testbed, the four strategies, a seeded experiment runner, and metrics with 95% confidence intervals |
| `verify.py` | Unit checks, plus reproductions of Sutton & Barto Figures 2.2–2.4 to confirm the code is correct |
| `subset_a.py` | Subset A: tunes each strategy on one set of bandits, then compares them on a different set |
| `exploration_exploitation_walkthrough.ipynb` | Annotated walkthrough of the code (opens in Google Colab) |
| `docs/project_outline.pdf` | The original project outline, where H1–H4 come from |
| `figures/`, `results/` | Generated plots and raw numbers |

## Run it

```bash
pip install -r requirements.txt
python verify.py      # ~6 s: checks + textbook figures
python subset_a.py    # ~40 s: Subset A
```

## Method

- **Environment:** Sutton & Barto's 10-armed testbed. Each arm's true value is drawn from N(0, 1), and each reward from N(true value, 1). Every result is averaged over 2,000 independent bandits.
- **Metrics:**
  - **Regret:** the true value of the best arm minus the true value of the chosen one. It uses true values, so it measures decision quality without reward noise.
  - **% of steps choosing the best arm**
  - **Steps to reach a target accuracy**
- **Fair tuning:** each strategy's setting is tuned on one set of bandits and reported on a different set.
- **Changing rewards (Subset B):** at the change point, each bandit's arm values are shuffled among its arms. The task stays exactly as hard, and only *where* the best arm is changes.

## Who did what

I designed the study, wrote every hypothesis and prediction, interpreted the results and chose what to test next, all recorded in LOG.md. I hand-coded the first prototype while working through the textbook (Entry 1). Most of the code written post-Entry 1 was assisted by Claude Opus 5 and is checked against the textbook's published figures.

## Reference

Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.), ch. 2. MIT Press.
