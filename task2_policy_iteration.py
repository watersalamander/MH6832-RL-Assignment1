"""Task 2: policy iteration with exact policy evaluation under the known law.

Run:  python task2_policy_iteration.py
Out:  figures/policy_iteration.pdf, results/task2.json
      (also re-runs Task 1 value iteration to check agreement)
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from market import (GRID, I0, M, NAMES, X0, build_mdp, deterministic,
                    evaluate_policy, q_from_v)
from task1_value_iteration import value_iteration

INITIAL = 0       # initial deterministic policy: "Defensive" (b = 20 <= L) at every x
TIE_TOL = 1e-10   # a challenger must beat the current portfolio by more than this
TABLE_WEALTH = [36, 45, 50, 54, 63]


def policy_iteration(mdp, initial_action=INITIAL, tie_tol=TIE_TOL, max_rounds=1000):
    pi = np.full(M, initial_action)
    policies, values = [], []
    for _ in range(max_rounds):
        v = evaluate_policy(mdp, deterministic(pi))  # exact: solve (I - gamma P_pi) v = r_pi
        policies.append(pi.copy())
        values.append(v)
        q = q_from_v(mdp, v)
        best = q.argmax(axis=1)
        current = q[np.arange(M), pi]
        # keep the current portfolio in a tie
        new_pi = np.where(q[np.arange(M), best] > current + tie_tol, best, pi)
        if np.array_equal(new_pi, pi):
            break
        pi = new_pi
    return policies, values


def main():
    os.makedirs("figures", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    mdp = build_mdp()
    policies, values = policy_iteration(mdp)
    J = len(policies) - 1
    v_star, pi_star = values[-1], policies[-1]
    print(f"Policy iteration: initial policy = '{NAMES[INITIAL]}' everywhere; "
          f"converged after {J} improvements (policy unchanged in round {J}).")
    for j, v in enumerate(values):
        print(f"  round {j}: v_pi(x0) = {v[I0]:.10f}")

    # Table 1
    idx = [int(np.searchsorted(GRID, w)) for w in TABLE_WEALTH]
    table = []
    print("\nTable 1: wealth | initial | after first improvement | final")
    for w, i in zip(TABLE_WEALTH, idx):
        row = [w, NAMES[policies[0][i]], NAMES[policies[1][i]], NAMES[pi_star[i]]]
        table.append(row)
        print("  ", " | ".join(map(str, row)))
    print("Policy at every round for these wealth levels:")
    for j, p in enumerate(policies):
        print(f"  round {j}: " + ", ".join(f"{w}:{NAMES[p[i]]}" for w, i in zip(TABLE_WEALTH, idx)))

    # Agreement with Task 1
    v_vi, g_vi, _, _ = value_iteration(mdp)
    err = np.abs(v_vi - v_star).max()
    q_star = q_from_v(mdp, v_star)
    diff = np.flatnonzero(g_vi != pi_star)
    print(f"\nmax_x |v_VI(x) - v_PI(x)| = {err:.2e}  (VI bound eta*gamma/(1-gamma) = {1e-8 * 0.9 / 0.1:.1e})")
    print(f"Greedy portfolios differ at {len(diff)} wealth levels")
    ties = []
    for i in diff:
        gap = q_star[i, pi_star[i]] - q_star[i, g_vi[i]]
        ties.append({"x": GRID[i], "PI": NAMES[pi_star[i]], "VI": NAMES[g_vi[i]], "q_gap": gap})
        print(f"  x={GRID[i]:.0f}: PI {NAMES[pi_star[i]]}, VI {NAMES[g_vi[i]]}, q* gap {gap:.2e}")
    second = np.sort(q_star, axis=1)[:, -2]
    margin = q_star.max(axis=1) - second
    print(f"Smallest q* margin between best and second-best portfolio: {margin.min():.2e} "
          f"at x={GRID[margin.argmin()]:.0f}")

    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.plot(range(J + 1), [v[I0] for v in values], "o-", color="#1f5f9e", lw=1.6)
    ax.axhline(v_vi[I0], color="0.5", ls="--", lw=0.8, label=f"value iteration {v_vi[I0]:.4f}")
    ax.set_xlabel("policy round $j$")
    ax.set_ylabel(r"$v_{\pi_j}(x_0)$")
    ax.set_xticks(range(J + 1))
    ax.set_title(f"Policy iteration at $x_0={X0}$ from '{NAMES[INITIAL]}' everywhere; "
                 f"final {v_star[I0]:.4f} ({NAMES[pi_star[I0]]})", fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("figures/policy_iteration.pdf")

    with open("results/task2.json", "w") as f:
        json.dump({"initial": NAMES[INITIAL], "rounds": J,
                   "v_rounds_x0": [v[I0] for v in values],
                   "v_star": v_star.tolist(), "pi_star": [NAMES[a] for a in pi_star],
                   "table1": table, "max_abs_diff_vs_VI": err, "differences": ties,
                   "min_margin": margin.min()}, f, indent=1)
    print("Saved figures/policy_iteration.pdf and results/task2.json")


if __name__ == "__main__":
    main()
