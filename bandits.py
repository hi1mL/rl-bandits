"""
bandits.py: environment, agents and experiment runner for the
exploration-exploitation study.

Design in one sentence: every array has one ROW PER RUN, so all
2,000 independent bandits are simulated at the same time with NumPy
instead of one at a time in a Python loop. Same math as the
loop-based version, roughly 50-100x faster, which matters once we
start sweeping parameters and running 10,000-step non-stationary
experiments.

Shapes used throughout:
    R = number of runs (independent bandits), e.g. 2000
    K = number of arms, e.g. 10
    q_star : (R, K)  true action values, hidden from the agent
    Q, N   : (R, K)  the agent's estimates and pull counts
    a      : (R,)    the arm each run chose this step
"""

import numpy as np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def argmax_random_ties(x, rng):
    """Row-wise argmax that breaks ties uniformly at random.

    np.argmax always returns the FIRST maximum, which biases agents toward
    low-numbered arms (quiz question 3). Trick: give every tied-for-max entry
    a random number, everything else -1, and take the argmax of that.
    """
    is_max = x == x.max(axis=1, keepdims=True)
    noise = rng.random(x.shape)
    return np.where(is_max, noise, -1.0).argmax(axis=1)


def sample_from_probs(probs, rng):
    """Sample one arm per row from a (R, K) matrix of probabilities.

    rng.choice(p=...) only handles one row at a time, so we use the
    inverse-CDF trick: draw u ~ Uniform(0,1) and count how many cumulative
    probabilities u exceeds. That count is the chosen arm.
    """
    cdf = probs.cumsum(axis=1)
    u = rng.random((probs.shape[0], 1))
    a = (u > cdf).sum(axis=1)
    return np.minimum(a, probs.shape[1] - 1)   # guard against float rounding


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class Testbed:
    """R independent K-armed Gaussian bandits (Sutton & Barto's 10-armed testbed).

    q*(a) ~ N(0, 1) per run; each pull returns reward ~ N(q*(a), 1).

    Non-stationary option (Subset B): at step `change_at`, each run's true
    values are randomly SHUFFLED among the arms. Why shuffle instead of
    redrawing? The set of values stays identical, so the task is exactly as
    hard after the change as before. Only WHICH arm is best moves, which
    isolates adaptation from changes in difficulty. (The old best arm stays
    best with probability 1/K.)
    """

    def __init__(self, n_runs, k=10, change_at=None, rng=None):
        self.rng = rng if rng is not None else np.random.default_rng()
        self.n_runs, self.k, self.change_at = n_runs, k, change_at
        self.q_star = self.rng.normal(0.0, 1.0, size=(n_runs, k))
        self._rows = np.arange(n_runs)
        # Pick each run's shuffle up front, so with the same seed every agent
        # faces exactly the same change (a fair, paired comparison). Only done
        # when a change is requested, so stationary runs are unaffected.
        if change_at is not None:
            self._q_after = self.rng.permuted(self.q_star, axis=1)

    def maybe_change(self, t):
        """Call at the start of step t (0-indexed). Applies the abrupt change once."""
        if self.change_at is not None and t == self.change_at:
            self.q_star = self._q_after

    def pull(self, a):
        """Reward for each run's chosen arm."""
        return self.rng.normal(self.q_star[self._rows, a], 1.0)

    def best_arm(self):
        return self.q_star.argmax(axis=1)

    def best_value(self):
        return self.q_star.max(axis=1)

    def value_of(self, a):
        return self.q_star[self._rows, a]


# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------

class Agent:
    """Shared machinery: value estimates, counts and the update rule.

    alpha=None -> sample average, step size 1/N (Sections 2.3-2.4).
    alpha=0.1  -> constant step size, which weights recent rewards more
                  heavily (Section 2.5). This is the key switch for Subset B.
    q0         -> initial estimate (q0=5 gives optimistic initial values, 2.6).
    """

    name = "agent"

    def __init__(self, alpha=None, q0=0.0):
        self.alpha, self.q0 = alpha, q0

    def reset(self, n_runs, k, rng):
        self.rng = rng
        self.Q = np.full((n_runs, k), self.q0, dtype=float)
        self.N = np.zeros((n_runs, k))
        self._rows = np.arange(n_runs)

    def select(self, t):
        raise NotImplementedError

    def update(self, a, r):
        rows = self._rows
        self.N[rows, a] += 1                       # count first (quiz question 2)
        step = 1.0 / self.N[rows, a] if self.alpha is None else self.alpha
        self.Q[rows, a] += step * (r - self.Q[rows, a])


class EpsilonGreedy(Agent):
    """With probability eps pick a random arm, otherwise the greedy arm.

    decay=None    -> fixed eps.
    decay=H (int) -> decaying eps: eps_t = eps * H / (H + t). It equals eps
                     at t=0, eps/2 at t=H, eps/3 at t=2H, ... so it explores
                     early and exploits late. (Hypothesis H2.)
    """

    def __init__(self, eps, decay=None, **kw):
        super().__init__(**kw)
        self.eps, self.decay = eps, decay
        self.name = f"ε-greedy ε={eps}" + (f", decay {decay}" if decay else "")

    def eps_at(self, t):
        return self.eps if self.decay is None else self.eps * self.decay / (self.decay + t)

    def select(self, t):
        n_runs, k = self.Q.shape
        greedy = argmax_random_ties(self.Q, self.rng)
        random_arm = self.rng.integers(k, size=n_runs)
        explore = self.rng.random(n_runs) < self.eps_at(t)
        return np.where(explore, random_arm, greedy)


class UCB(Agent):
    """Pick argmax of Q + c * sqrt(ln t / N)   (Section 2.7).

    Untried arms (N = 0) get a score of +infinity, so every arm is pulled
    once before the formula applies. That is the book's convention, and it
    avoids dividing by zero.
    """

    def __init__(self, c, **kw):
        super().__init__(**kw)
        self.c = c
        self.name = f"UCB c={c}"

    def select(self, t):
        step = t + 1                               # book counts steps from 1
        with np.errstate(divide="ignore", invalid="ignore"):
            bonus = self.c * np.sqrt(np.log(step) / self.N)
        scores = np.where(self.N == 0, np.inf, self.Q + bonus)
        return argmax_random_ties(scores, self.rng)


class Softmax(Agent):
    """Boltzmann exploration: P(a) proportional to exp(Q(a) / tau).

    Low tau -> nearly greedy; high tau -> nearly uniform. We subtract the
    row max before exp() so large Q/tau can't overflow to inf/inf = nan.
    """

    def __init__(self, tau, **kw):
        super().__init__(**kw)
        self.tau = tau
        self.name = f"softmax τ={tau}"

    def probs(self):
        x = self.Q / self.tau
        x = x - x.max(axis=1, keepdims=True)
        w = np.exp(x)
        return w / w.sum(axis=1, keepdims=True)

    def select(self, t):
        return sample_from_probs(self.probs(), self.rng)


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def run(agent, n_runs=2000, steps=1000, k=10, seed=0, change_at=None, record_actions=False):
    """Run `agent` on `n_runs` fresh bandits for `steps` steps.

    Returns a dict of (n_runs, steps) arrays:
        reward  : reward received
        optimal : 1 if the chosen arm was the true best arm at that step
        regret  : q*(best) - q*(chosen), the expected reward lost that step.
                  Uses TRUE values, not the noisy reward, so it's a much
                  cleaner signal. Cumulative regret = regret.cumsum(axis=1).

    Seeding: one seed controls everything (bandits, rewards, agent's
    random choices), so any result can be reproduced exactly. Convention
    for this project: tune on seeds 0-99, report final results on seeds
    1000+, so we never evaluate on the runs we tuned on.
    """
    rng = np.random.default_rng(seed)
    env = Testbed(n_runs, k, change_at=change_at, rng=rng)
    agent.reset(n_runs, k, rng)

    out = {m: np.zeros((n_runs, steps)) for m in ("reward", "optimal", "regret")}
    if record_actions:
        out["action"] = np.zeros((n_runs, steps), dtype=np.int8)
    out["best_start"] = env.best_arm()          # best arm before any change
    for t in range(steps):
        env.maybe_change(t)
        a = agent.select(t)
        r = env.pull(a)
        agent.update(a, r)
        out["reward"][:, t] = r
        out["optimal"][:, t] = a == env.best_arm()
        out["regret"][:, t] = env.best_value() - env.value_of(a)
        if record_actions:
            out["action"][:, t] = a
    out["best_end"] = env.best_arm()            # best arm after the change (if any)
    return out


def mean_ci(x, axis=0):
    """Mean and 95% confidence half-width across runs (normal approximation).

    Returns (mean, half_width); plot mean ± half_width as a shaded band.
    With 2,000 runs the normal approximation is very accurate.
    """
    n = x.shape[axis]
    return x.mean(axis=axis), 1.96 * x.std(axis=axis, ddof=1) / np.sqrt(n)


def plot_curves(ax, results, metric, scale=1.0, smooth=1):
    """Plot mean ± 95% CI of `metric` for each {label: result_dict}.

    smooth > 1 applies a moving average to make long, noisy curves readable.
    Use it for presentation only, and say so in the caption.
    """
    for label, res in results.items():
        m, h = mean_ci(res[metric] * scale)
        if smooth > 1:
            kernel = np.ones(smooth) / smooth
            m = np.convolve(m, kernel, mode="valid")
            h = np.convolve(h, kernel, mode="valid")
        x = np.arange(len(m)) + 1
        ax.plot(x, m, label=label, linewidth=1.2)
        ax.fill_between(x, m - h, m + h, alpha=0.2)
