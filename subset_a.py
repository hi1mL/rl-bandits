"""
subset_a.py: Subset A, exploration in STATIONARY environments.

Question: when reward conditions stay fixed, which exploration strategy
learns the best actions most efficiently?

Three stages:
  1. TUNE   - sweep each method's parameter on the tuning seed (0) and pick
              the value with the lowest total regret over 1,000 steps.
              (Same idea as Sutton & Barto's parameter study, Figure 2.6.)
  2. FINAL  - rerun every method at its tuned value on a HELD-OUT seed (1000),
              i.e. 2,000 brand-new bandits the tuning never saw.
  3. H2     - fixed vs. decaying epsilon over a longer horizon (5,000 steps),
              because any benefit of decay should appear late.

    python subset_a.py        # ~1-2 minutes; writes figures/ and results/
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bandits import EpsilonGreedy, UCB, Softmax, run, mean_ci, plot_curves

TUNE_SEED, EVAL_SEED = 0, 1000
RUNS, STEPS, LONG_STEPS = 2000, 1000, 5000

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

# Parameter grids: powers of 2, like the book's Figure 2.6.
GRIDS = {
    "ε-greedy (fixed)": (lambda p: EpsilonGreedy(p), [1/128, 1/64, 1/32, 1/16, 1/8, 1/4, 1/2]),
    "UCB":              (lambda p: UCB(p),           [1/16, 1/8, 1/4, 1/2, 1, 2, 4]),
    "softmax":          (lambda p: Softmax(p),       [1/32, 1/16, 1/8, 1/4, 1/2, 1]),
}
# Decaying ε has two knobs: starting ε and half-life H (ε halves by step H).
DECAY_GRID = [(e0, h) for e0 in (0.25, 0.5, 1.0) for h in (3, 10, 30, 100, 1000)]
PARAM_NAME = {"ε-greedy (fixed)": "ε", "UCB": "c", "softmax": "τ"}


def total_regret(res):
    """Per-run total regret over the whole run, shape (RUNS,)."""
    return res["regret"].sum(axis=1)


def steps_to_reach(pct_curve, target):
    """First step (1-indexed) where mean % optimal reaches `target`, or None."""
    hits = np.flatnonzero(pct_curve >= target)
    return int(hits[0]) + 1 if len(hits) else None


# ---------------------------------------------------------------------------
# 1. Tuning sweep
# ---------------------------------------------------------------------------
def tune():
    print("Stage 1: tuning on seed", TUNE_SEED)
    sweep, best = {}, {}

    for name, (make, grid) in GRIDS.items():
        rows = []
        for p in grid:
            res = run(make(p), n_runs=RUNS, steps=STEPS, seed=TUNE_SEED)
            m, h = mean_ci(total_regret(res))
            avg_r = res["reward"].mean()
            rows.append({"param": p, "regret": float(m), "regret_ci": float(h), "avg_reward": float(avg_r)})
            print(f"  {name:18s} {PARAM_NAME[name]}={p:<8.4g} total regret {m:6.1f} ± {h:4.1f}   avg reward {avg_r:.3f}")
        sweep[name] = rows
        best[name] = min(rows, key=lambda r: r["regret"])["param"]

    rows = []
    for e0, hl in DECAY_GRID:
        res = run(EpsilonGreedy(e0, decay=hl), n_runs=RUNS, steps=STEPS, seed=TUNE_SEED)
        m, h = mean_ci(total_regret(res))
        rows.append({"param": [e0, hl], "regret": float(m), "regret_ci": float(h),
                     "avg_reward": float(res["reward"].mean())})
        print(f"  ε-greedy (decaying)  ε0={e0:<5} H={hl:<5} total regret {m:6.1f} ± {h:4.1f}")
    sweep["ε-greedy (decaying)"] = rows
    best["ε-greedy (decaying)"] = min(rows, key=lambda r: r["regret"])["param"]

    print("  Best parameters:", best)
    return sweep, best


def plot_sweep(sweep):
    """Parameter-study plot: average reward over 1,000 steps vs. parameter."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name in GRIDS:
        xs = [r["param"] for r in sweep[name]]
        ys = [r["avg_reward"] for r in sweep[name]]
        ax.plot(xs, ys, marker="o", label=f"{name} ({PARAM_NAME[name]})")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Parameter value (ε, c or τ), log scale")
    ax.set_ylabel(f"Average reward over first {STEPS} steps")
    ax.set_title("Subset A: parameter sensitivity (tuning seed)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("figures/subset_a_sweep.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Final comparison on held-out bandits
# ---------------------------------------------------------------------------
def make_final_agents(best):
    e0, hl = best["ε-greedy (decaying)"]
    return {
        "greedy (baseline)":                   EpsilonGreedy(0.0),
        f"ε-greedy, ε={best['ε-greedy (fixed)']:g}": EpsilonGreedy(best["ε-greedy (fixed)"]),
        f"ε-greedy decaying, ε₀={e0:g}, H={hl}":     EpsilonGreedy(e0, decay=hl),
        f"UCB, c={best['UCB']:g}":                   UCB(best["UCB"]),
        f"softmax, τ={best['softmax']:g}":           Softmax(best["softmax"]),
    }


def final(best, steps, tag):
    print(f"\nStage {'2' if tag == 'final' else '3'}: {tag} comparison on held-out seed {EVAL_SEED} ({steps} steps)")
    agents = make_final_agents(best)
    results = {label: run(ag, n_runs=RUNS, steps=steps, seed=EVAL_SEED) for label, ag in agents.items()}

    # Summary table. All methods face the SAME 2,000 bandits (same seed -> same q*),
    # so differences can be compared run-by-run (paired), which is more precise.
    table = []
    ref_label = min(results, key=lambda k: total_regret(results[k]).mean())
    ref = total_regret(results[ref_label])
    for label, res in results.items():
        tr = total_regret(res)
        m, h = mean_ci(tr)
        d_m, d_h = mean_ci(tr - ref)
        pct = 100 * res["optimal"].mean(axis=0)
        table.append({
            "method": label,
            "total_regret": round(float(m), 1), "total_regret_ci": round(float(h), 1),
            "diff_vs_best": round(float(d_m), 1), "diff_vs_best_ci": round(float(d_h), 1),
            "avg_reward": round(float(res["reward"].mean()), 3),
            "pct_optimal_last100": round(float(pct[-100:].mean()), 1),
            "steps_to_50pct_optimal": steps_to_reach(pct, 50),
            "steps_to_75pct_optimal": steps_to_reach(pct, 75),
        })
    table.sort(key=lambda r: r["total_regret"])

    print(f"  {'method':38s} {'total regret':>16s} {'vs best':>14s} {'% opt (end)':>12s} {'→50%':>6s} {'→75%':>6s}")
    for r in table:
        print(f"  {r['method']:38s} {r['total_regret']:8.1f} ± {r['total_regret_ci']:<5} "
              f"{r['diff_vs_best']:+7.1f} ± {r['diff_vs_best_ci']:<4} {r['pct_optimal_last100']:10.1f}% "
              f"{str(r['steps_to_50pct_optimal']):>6s} {str(r['steps_to_75pct_optimal']):>6s}")

    # Figures: % optimal and cumulative regret, mean ± 95% CI
    smooth = 1 if steps <= 1000 else 25
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 8), sharex=True)
    plot_curves(ax1, results, "optimal", scale=100, smooth=smooth)
    cum = {k: {"cum": v["regret"].cumsum(axis=1)} for k, v in results.items()}
    plot_curves(ax2, cum, "cum")
    ax1.set_ylabel("% Optimal action")
    ax2.set_ylabel("Cumulative regret")
    ax2.set_xlabel("Steps")
    ax1.set_title(f"Subset A: tuned strategies on held-out bandits ({steps} steps)"
                  + (f"\n% optimal smoothed over {smooth} steps" if smooth > 1 else ""))
    ax1.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"figures/subset_a_{tag}.png", dpi=150)
    plt.close(fig)
    return table


if __name__ == "__main__":
    sweep, best = tune()
    plot_sweep(sweep)
    table = final(best, STEPS, "final")
    table_long = final(best, LONG_STEPS, "long")
    with open("results/subset_a.json", "w") as f:
        json.dump({"tuning_seed": TUNE_SEED, "eval_seed": EVAL_SEED, "runs": RUNS,
                   "best_params": best, "sweep": sweep,
                   "final_1000": table, "long_5000": table_long}, f, indent=2, ensure_ascii=False)
    print("\nSaved figures/subset_a_*.png and results/subset_a.json")
