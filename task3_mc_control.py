"""Task 3: first-visit Monte Carlo control (exploring starts and two epsilon-greedy runs).

Training only samples weekly returns Z; the known law is used only to evaluate
frozen checkpoint policies exactly (Figure 3) and for the benchmark v* (Task 2).

Run:  python task3_mc_control.py            (full budget, about 10 minutes)
      python task3_mc_control.py --quick    (small budget smoke test; writes *_quick files)
Out:  figures/exploration_sensitivity.pdf, results/task3.json
"""
import argparse
import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from market import (A_VEC, D, GAMMA, GRID, I0, M, NA, NAMES, P_UP, R_DN, R_UP,
                    build_mdp, deterministic, epsilon_greedy, evaluate_policy,
                    project, utility, LOW, HIGH)
from task2_policy_iteration import policy_iteration

EPSILONS = (0.1, 0.3)
SEEDS = {"ES": 11, 0.1: 12, 0.3: 13}
TEST_SEED = 2026
N_EPISODES = 100_000
CHECKPOINTS = (100, 1_000, 10_000, 30_000, 100_000)
N_TEST = 10_000


class ReturnSampler:
    """Draws weekly return vectors Z in blocks (independent Bernoulli up/down moves)."""

    def __init__(self, rng, block=200_000):
        self.rng, self.block, self.pos, self.Z = rng, block, block, None

    def __call__(self):
        if self.pos == self.block:
            up = self.rng.random((self.block, D)) < P_UP
            self.Z = np.where(up, R_UP, R_DN)
            self.pos = 0
        z = self.Z[self.pos]
        self.pos += 1
        return z


def run_episode(i, a, policy_fn, sample_z):
    """Simulate from grid index i with first action a until exit.
    Returns lists of (state, action, reward), the final Y and the exit state."""
    states, actions, rewards = [], [], []
    while True:
        y = GRID[i] + A_VEC[a] @ sample_z()
        states.append(i)
        actions.append(a)
        rewards.append(float(utility(y)))
        j = project(y)
        if j >= M:  # LOW or HIGH: absorbing
            return states, actions, rewards, y, j
        i = j
        a = policy_fn(i)


def mc_control(mode, eps, seed, mdp, n_episodes, checkpoints):
    """First-visit MC control. mode = 'ES' (exploring starts) or 'eps' (on-policy eps-greedy)."""
    rng = np.random.default_rng(seed)
    sample_z = ReturnSampler(rng)
    feas_lists = [np.flatnonzero(mdp.FEAS[i]) for i in range(M)]
    pairs = [(i, a) for i in range(M) for a in feas_lists[i]]  # ES: uniform over feasible pairs
    q_hat = np.zeros((M, NA))
    counts = np.zeros((M, NA))
    # Initial policy pi_0: argmax of q_hat_0 = 0 with the tie rule (lowest menu index),
    # i.e. 'Defensive' at every wealth level.
    g = np.zeros(M, dtype=int)

    if mode == "ES":
        def policy_fn(i):
            return g[i]
    else:
        def policy_fn(i):
            if rng.random() < eps:
                return feas_lists[i][rng.integers(len(feas_lists[i]))]
            return g[i]

    snapshots, lengths = {}, []
    for n in range(1, n_episodes + 1):
        if mode == "ES":
            i0, a0 = pairs[rng.integers(len(pairs))]
        else:
            i0, a0 = I0, policy_fn(I0)
        S, A, R, _, _ = run_episode(i0, a0, policy_fn, sample_z)
        lengths.append(len(S))
        # discounted returns G_t, computed backwards
        G = np.empty(len(R))
        acc = 0.0
        for t in range(len(R) - 1, -1, -1):
            acc = R[t] + GAMMA * acc
            G[t] = acc
        seen = set()
        visited_states = set()
        for t, (s, a) in enumerate(zip(S, A)):
            visited_states.add(s)
            if (s, a) in seen:
                continue
            seen.add((s, a))
            counts[s, a] += 1
            q_hat[s, a] += (G[t] - q_hat[s, a]) / counts[s, a]  # running sample mean
        # policy improvement at visited states; tie rule: lowest menu index among maxima
        for s in visited_states:
            fl = feas_lists[s]
            g[s] = fl[np.argmax(q_hat[s, fl])]
        if n in checkpoints:
            snapshots[n] = g.copy()
    return snapshots, np.array(lengths), q_hat, counts


def frozen_policy(mdp, g, mode, eps):
    return deterministic(g) if mode == "ES" else epsilon_greedy(mdp, g, eps)


def test_policy(mdp, pi, n, seed):
    """Fresh episodes from x0 under a frozen (possibly stochastic) policy."""
    rng = np.random.default_rng(seed)
    sample_z = ReturnSampler(rng)

    def policy_fn(i):
        return rng.choice(NA, p=pi[i])

    low = high = 0
    taus = []
    for _ in range(n):
        S, _, _, _, exit_state = run_episode(I0, policy_fn(I0), policy_fn, sample_z)
        taus.append(len(S))
        low += exit_state == LOW
        high += exit_state == HIGH
    return low / n, high / n, float(np.mean(taus)), float(np.std(taus) / np.sqrt(n))


def exit_law(mdp, pi):
    """Exact P(Low), P(High), E[tau] from x0 via the absorbing-chain fundamental matrix."""
    P = np.einsum("ik,ikj->ij", pi, mdp.P)
    N = np.linalg.inv(np.eye(M) - P[:, :M])
    return (N @ P[:, LOW])[I0], (N @ P[:, HIGH])[I0], N.sum(axis=1)[I0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small budget smoke test")
    args = ap.parse_args()
    n_ep, cps, n_test = N_EPISODES, CHECKPOINTS, N_TEST
    fig_path, json_path = "figures/exploration_sensitivity.pdf", "results/task3.json"
    if args.quick:  # smoke test: separate files, so the reported outputs are never overwritten
        n_ep, cps, n_test = 2_000, (100, 500, 2_000), 1_000
        fig_path, json_path = "figures/exploration_sensitivity_quick.pdf", "results/task3_quick.json"
    os.makedirs("figures", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    mdp = build_mdp()
    policies, values = policy_iteration(mdp)
    v_star = values[-1]
    print(f"Benchmark v*(x0) from policy iteration: {v_star[I0]:.6f}")

    # Pilot of episode lengths (exact, from x0)
    for name, pi in [("initial pi_0 (Defensive)", deterministic(np.zeros(M, dtype=int))),
                     ("uniform random", mdp.FEAS / mdp.FEAS.sum(1, keepdims=True))]:
        pl, ph, et = exit_law(mdp, pi)
        print(f"Pilot {name}: P(Low)={pl:.3f} P(High)={ph:.3f} E[tau]={et:.1f} weeks")

    runs = [("ES", None, "Exploring starts (greedy)")] + \
           [("eps", e, f"$\\varepsilon$-greedy, $\\varepsilon$={e}") for e in EPSILONS]
    out = {"v_star_x0": v_star[I0], "checkpoints": list(cps), "n_episodes": n_ep, "runs": {}}
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    colors = ["#1f5f9e", "#d9822b", "#3a9d5d"]
    final = {}
    for (mode, eps, label), col in zip(runs, colors):
        key = "ES" if mode == "ES" else eps
        t0 = time.time()
        snaps, lengths, q_hat, counts = mc_control(mode, eps, SEEDS[key], mdp, n_ep, set(cps))
        gaps, g0 = [], []
        for n in cps:
            v_pi = evaluate_policy(mdp, frozen_policy(mdp, snaps[n], mode, eps))
            gaps.append(v_star[I0] - v_pi[I0])
            g0.append(NAMES[snaps[n][I0]])
        final[key] = snaps[cps[-1]]
        print(f"\n{label}: seed {SEEDS[key]}, {n_ep} episodes in {time.time() - t0:.0f}s, "
              f"mean episode length {lengths.mean():.1f} (max {lengths.max()})")
        for n, gap, a in zip(cps, gaps, g0):
            print(f"  n={n:>7}: gap = {gap:.5f}, g_n(x0) = {a}")
        out["runs"][str(key)] = {"seed": SEEDS[key], "gaps": gaps, "g_x0": g0,
                                 "mean_len": lengths.mean(), "max_len": int(lengths.max()),
                                 "final_policy": [NAMES[a] for a in snaps[cps[-1]]],
                                 "min_visits_x0": int(counts[I0][mdp.FEAS[I0]].min())}
        ax.plot(cps, gaps, "o-", color=col, lw=1.5, label=label)
        if mode == "eps":  # reference: pi* with eps-exploration added (not the best eps-soft policy)
            ref = v_star[I0] - evaluate_policy(mdp, epsilon_greedy(mdp, policies[-1], eps))[I0]
            out["runs"][str(key)]["gap_eps_greedy_around_pi_star"] = ref
            print(f"  reference gap of eps-greedy around pi*: {ref:.5f}")
            ax.axhline(ref, color=col, ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"training episodes $n$ (dotted: $\varepsilon$-greedy around $\pi^*$)")
    ax.set_ylabel(r"$v^*(x_0)-v_{\pi_n}(x_0)$")
    ax.grid(alpha=0.3, which="both")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_path)

    # Table 2: fresh test episodes from x0
    print(f"\nTable 2: {n_test} fresh episodes from x0 per policy (seed {TEST_SEED})")
    table = []
    for name, pi in [("Greedy after exploring starts", deterministic(final["ES"])),
                     (f"eps-greedy (eps={EPSILONS[0]})", epsilon_greedy(mdp, final[EPSILONS[0]], EPSILONS[0]))]:
        fl, fh, mt, se = test_policy(mdp, pi, n_test, TEST_SEED)
        el, eh, et = exit_law(mdp, pi)
        table.append({"policy": name, "frac_low": fl, "frac_high": fh, "mean_tau": mt, "se_tau": se,
                      "exact_low": el, "exact_high": eh, "exact_tau": et})
        print(f"  {name}: Low {fl:.4f}, High {fh:.4f}, mean tau {mt:.1f} (se {se:.1f}); "
              f"exact: {el:.4f}, {eh:.4f}, {et:.1f}")
    out["table2"] = table
    out["n_test"] = n_test
    with open(json_path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"Saved {fig_path} and {json_path}")


if __name__ == "__main__":
    main()
