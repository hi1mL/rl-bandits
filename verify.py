"""
verify.py: sanity checks + reproductions of Sutton & Barto Figures 2.2-2.4.

Run this before trusting any experiment: if these figures match the book,
the environment, agents and metrics are implemented correctly.

    python verify.py          # ~1 minute, saves figures to figures/
"""

import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from bandits import (EpsilonGreedy, UCB, Softmax, argmax_random_ties,
                     sample_from_probs, run, plot_curves)

os.makedirs("figures", exist_ok=True)
SEED = 0          # verification only; final results use seeds 1000+


def unit_checks():
    rng = np.random.default_rng(0)

    # Softmax on Q = [2, 1, 0], tau = 1 should give [0.665, 0.245, 0.090]
    agent = Softmax(tau=1.0)
    agent.reset(1, 3, rng)
    agent.Q[:] = [2.0, 1.0, 0.0]
    assert np.allclose(agent.probs(), [0.665, 0.245, 0.090], atol=1e-3)

    # Softmax must not overflow on huge values
    agent.Q[:] = [1000.0, 999.0, 0.0]
    assert np.allclose(agent.probs(), [0.731, 0.269, 0.0], atol=1e-3)

    # Sampling matches the probabilities
    probs = np.tile([0.665, 0.245, 0.090], (100_000, 1))
    freq = np.bincount(sample_from_probs(probs, rng), minlength=3) / 100_000
    assert np.allclose(freq, [0.665, 0.245, 0.090], atol=0.01)

    # Ties are broken uniformly, not always toward arm 0
    picks = argmax_random_ties(np.zeros((100_000, 4)), rng)
    assert np.allclose(np.bincount(picks) / 100_000, 0.25, atol=0.01)

    # UCB worked example from our chat: t = 100, c = 2 should pick arm 2
    ucb = UCB(c=2)
    ucb.reset(1, 3, rng)
    ucb.Q[:] = [1.0, 0.8, 0.2]
    ucb.N[:] = [80, 15, 5]
    assert ucb.select(t=99)[0] == 2          # t=99 -> step 100

    # UCB pulls every arm once first
    ucb.reset(1, 10, rng)
    seen = set()
    for t in range(10):
        a = ucb.select(t)
        ucb.update(a, np.array([0.0]))
        seen.add(int(a[0]))
    assert seen == set(range(10))

    print("Unit checks passed.")


def report(label, res):
    last = slice(-100, None)
    print(f"  {label:28s} final reward {res['reward'][:, last].mean():.2f}   "
          f"% optimal {100 * res['optimal'][:, last].mean():.0f}%")


def figure_2_2():
    print("Figure 2.2 (book: greedy ≈1.0 / ~33%, ε=0.1 ≈1.35 / ~80%)")
    results = {f"ε = {e}": run(EpsilonGreedy(e), seed=SEED) for e in (0.0, 0.01, 0.1)}
    for k, v in results.items():
        report(k, v)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
    plot_curves(ax1, results, "reward")
    plot_curves(ax2, results, "optimal", scale=100)
    ax1.set_ylabel("Average reward"); ax2.set_ylabel("% Optimal action")
    ax2.set_xlabel("Steps"); ax1.legend(); ax1.set_title("Figure 2.2 reproduction")
    fig.tight_layout(); fig.savefig("figures/fig2_2.png", dpi=150); plt.close(fig)


def figure_2_3():
    print("Figure 2.3 (book: optimistic greedy overtakes realistic ε-greedy)")
    results = {
        "optimistic, greedy (Q₁=5, α=0.1)": run(EpsilonGreedy(0.0, q0=5.0, alpha=0.1), seed=SEED),
        "realistic, ε=0.1 (Q₁=0, α=0.1)":   run(EpsilonGreedy(0.1, q0=0.0, alpha=0.1), seed=SEED),
    }
    for k, v in results.items():
        report(k, v)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    plot_curves(ax, results, "optimal", scale=100)
    ax.set_ylabel("% Optimal action"); ax.set_xlabel("Steps"); ax.legend()
    ax.set_title("Figure 2.3 reproduction")
    fig.tight_layout(); fig.savefig("figures/fig2_3.png", dpi=150); plt.close(fig)


def figure_2_4():
    print("Figure 2.4 (book: UCB c=2 beats ε-greedy ε=0.1; spike at step 11)")
    results = {
        "UCB, c = 2": run(UCB(2), seed=SEED),
        "ε-greedy, ε = 0.1": run(EpsilonGreedy(0.1), seed=SEED),
        "softmax, τ = 0.1 (not in book)": run(Softmax(0.1), seed=SEED),
    }
    for k, v in results.items():
        report(k, v)
    ucb_early = results["UCB, c = 2"]["reward"].mean(axis=0)[8:13]
    print("  UCB average reward, steps 9-13:", np.round(ucb_early, 2))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    plot_curves(ax, results, "reward")
    ax.set_ylabel("Average reward"); ax.set_xlabel("Steps"); ax.legend()
    ax.set_title("Figure 2.4 reproduction (+ softmax)")
    fig.tight_layout(); fig.savefig("figures/fig2_4.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    matplotlib.use("Agg")
    unit_checks()
    figure_2_2()
    figure_2_3()
    figure_2_4()
    print("Figures saved to figures/")
