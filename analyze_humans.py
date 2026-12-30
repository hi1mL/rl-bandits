"""
analyze_humans.py: how people played "Can you beat UCB?" (LOG.md Entry 4).

Input: results/human_games.csv (anonymous game records from the demo's form).
For each game we know the 10 machines' true averages and the player's 100 picks.
Each algorithm is replayed 2,000 times on that game's exact machines, so humans
and algorithms are compared on identical problems.

Per game, for the player and for each algorithm (averaged over its replays):
  coins_lost   expected coins lost vs always playing the best machine
  tried        distinct machines tried (out of 10)
  sweep        1 if the first 10 pulls covered all 10 machines
  on_best      share of pulls on the best machine
  settled      pull number after which only the most-pulled machine was played
  switches     times the pick changed from one pull to the next (out of 99)

    python analyze_humans.py      # writes results/humans_summary.json, figures/humans.png
"""

import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bandits import EpsilonGreedy, UCB, Softmax

K, PULLS, REPLAYS, SCALE, BASE = 10, 100, 2000, 10, 50
ALGOS = {
    "UCB": lambda: UCB(1),
    "Softmax": lambda: Softmax(0.25),
    "ε-greedy": lambda: EpsilonGreedy(1 / 16),
    "Decaying ε": lambda: EpsilonGreedy(1.0, decay=10),
    "Greedy": lambda: EpsilonGreedy(0.0),
}


def features(picks, q):
    """picks: (n, PULLS) array of machine indices 0-9; q: true averages."""
    picks = np.atleast_2d(picks)
    best = int(np.argmax(q))
    n = picks.shape[0]
    counts = np.stack([(picks == k).sum(1) for k in range(K)], 1)
    fav = counts.argmax(1)
    off_fav = picks != fav[:, None]
    last_off = np.where(off_fav.any(1), PULLS - np.argmax(off_fav[:, ::-1], 1), 0)
    regret = (q.max() - q[picks]).sum(1) * SCALE
    return {
        "coins_lost": regret,
        "tried": (counts > 0).sum(1),
        "sweep": np.array([len(set(p[:10])) == 10 for p in picks], float),
        "on_best": (picks == best).mean(1),
        "settled": np.minimum(last_off + 1, PULLS),
        "switches": (picks[:, 1:] != picks[:, :-1]).sum(1),
    }


def replay(make, q, seed):
    rng = np.random.default_rng(seed)
    agent = make()
    agent.reset(REPLAYS, K, rng)
    rows = np.arange(REPLAYS)
    picks = np.zeros((REPLAYS, PULLS), int)
    for t in range(PULLS):
        a = agent.select(t)
        agent.update(a, rng.normal(q[a], 1.0))
        picks[:, t] = a
    return picks


def main():
    games = list(csv.DictReader(open("results/human_games.csv")))
    names = ["People"] + list(ALGOS)
    per = {nm: {f: [] for f in ("coins_lost", "tried", "sweep", "on_best", "settled", "switches")} for nm in names}
    rank, closest = [], []

    for g, row in enumerate(games):
        q = (np.array([int(x) for x in row["machine_averages"].split(",")]) - BASE) / SCALE
        human = np.array([int(x) - 1 for x in row["picks"].split(",")])
        fh = features(human, q)
        for f, v in fh.items():
            per["People"][f].append(float(v[0]))
        algo_means = {}
        for i, (nm, make) in enumerate(ALGOS.items()):
            fa = features(replay(make, q, seed=1000 + 10 * g + i), q)
            algo_means[nm] = {f: float(v.mean()) for f, v in fa.items()}
            for f, v in algo_means[nm].items():
                per[nm][f].append(v)
        lost = {nm: per[nm]["coins_lost"][-1] for nm in names}
        rank.append(1 + sorted(lost, key=lost.get).index("People"))
        # closest algorithm by exploration style (scaled to 0-1 each)
        sc = lambda d: np.array([d["tried"] / K, d["on_best"], d["settled"] / PULLS, d["switches"] / (PULLS - 1), d["sweep"]])
        hv = sc({f: per["People"][f][-1] for f in per["People"]})
        closest.append(min(ALGOS, key=lambda nm: np.abs(sc(algo_means[nm]) - hv).mean()))

    you, ucb = np.array(per["People"]["coins_lost"]), np.array(per["UCB"]["coins_lost"])
    diff = you - ucb
    rng = np.random.default_rng(0)
    boot = np.median(rng.choice(diff, (10000, len(diff))), 1)
    summary = {
        "games": len(games),
        "beat_ucb": int((you < ucb).sum()),
        "beat_every_algorithm": int(sum(r == 1 for r in rank)),
        "rank_median": float(np.median(rank)),
        "ranks": rank,
        "median_extra_coins_vs_ucb": float(np.median(diff)),
        "median_extra_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "closest_style_counts": {nm: closest.count(nm) for nm in ALGOS},
        "table": {nm: {f: {"median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v))}
                       for f, v in per[nm].items()} for nm in names},
    }
    json.dump(summary, open("results/humans_summary.json", "w"), indent=2, ensure_ascii=False)

    print(f"{len(games)} games | beat UCB in {summary['beat_ucb']} | beat every algorithm in {summary['beat_every_algorithm']} | median rank {summary['rank_median']} of 6 | ranks {rank}")
    print(f"median extra coins lost vs UCB: {summary['median_extra_coins_vs_ucb']:.0f} (95% CI {summary['median_extra_ci95'][0]:.0f} to {summary['median_extra_ci95'][1]:.0f})")
    print("closest style:", summary["closest_style_counts"])
    print(f"{'':11s}" + "".join(f"{f:>16s}" for f in per["People"]))
    for nm in names:
        cells = []
        for f in per["People"]:
            t = summary["table"][nm][f]
            s = 100 if f in ("on_best", "sweep") else 1
            cells.append(f"{t['median']*s:7.0f} [{t['min']*s:.0f}-{t['max']*s:.0f}]")
        print(f"{nm:11s}" + "".join(f"{c:>16s}" for c in cells))

    # Figure: coins lost and share of pulls on the best machine, per game
    colors = {"People": "#E0A100", "UCB": "#C0392B", "Softmax": "#2E8B57", "ε-greedy": "#2B6CB0", "Decaying ε": "#DD8452", "Greedy": "#8A8F98"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, f, lab, s in [(axes[0], "coins_lost", "Coins lost (lower is better)", 1),
                          (axes[1], "on_best", "% of pulls on the best machine", 100)]:
        for i, nm in enumerate(names):
            v = np.array(per[nm][f]) * s
            x = i + rng.uniform(-0.15, 0.15, len(v))
            ax.scatter(x, v, s=36 if nm == "People" else 22, color=colors[nm], alpha=0.85, edgecolor="none")
            ax.hlines(np.median(v), i - 0.3, i + 0.3, color="black", linewidth=2)
        ax.set_xticks(range(len(names)), names)
        ax.set_ylabel(lab)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_title(f"Each dot is one game ({len(games)} games); black line = median")
    axes[1].set_title("Algorithms: average of 2,000 replays on each game's machines")
    fig.suptitle("Can you beat UCB? People vs. algorithms on the same machines")
    fig.tight_layout()
    fig.savefig("figures/humans.png", dpi=150)


if __name__ == "__main__":
    main()
