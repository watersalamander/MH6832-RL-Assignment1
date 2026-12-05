"""Task 1: value iteration with exact expectations under the known market law.

Run:  python task1_value_iteration.py
Out:  figures/value_iteration.pdf, results/task1.json
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from market import GRID, I0, M, NAMES, X0, build_mdp, describe_market, q_from_v

ETA = 1e-8  # stopping tolerance on max_x |v_{k+1}(x) - v_k(x)|


def value_iteration(mdp, eta=ETA, max_sweeps=100_000):
    v = np.zeros(M)  # v_0 = 0; terminal values stay 0 inside q_from_v
    history = [v[I0]]
    for _ in range(max_sweeps):
        v_new = q_from_v(mdp, v).max(axis=1)  # Bellman optimality update, every x in G
        delta = np.abs(v_new - v).max()
        v = v_new
        history.append(v[I0])
        if delta <= eta:
            break
    greedy = q_from_v(mdp, v).argmax(axis=1)  # ties -> lowest menu index
    return v, greedy, np.array(history), delta


def main():
    os.makedirs("figures", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    print(describe_market())
    mdp = build_mdp()
    v, greedy, hist, delta = value_iteration(mdp)
    K = len(hist) - 1
    print(f"\nValue iteration: {K} sweeps, final delta = {delta:.2e} <= eta = {ETA:g}")
    print(f"v_K(x0 = {X0}) = {v[I0]:.6f}; greedy portfolio at x0: {NAMES[greedy[I0]]}")
    print("Greedy policy by wealth:")
    for i in range(M):
        print(f"  x={GRID[i]:.0f}: {NAMES[greedy[i]]}  v={v[i]:.6f}")

    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.plot(np.arange(K + 1), hist, color="#1f5f9e", lw=1.6)
    ax.axhline(v[I0], color="0.5", ls="--", lw=0.8, label=f"final $v_K(x_0)$ = {v[I0]:.4f}")
    ax.set_xlabel("sweep $k$")
    ax.set_ylabel(r"$v_k(x_0)$")
    ax.set_title(f"Value iteration at $x_0={X0}$ ($\\eta$={ETA:g}, {K} sweeps); greedy: {NAMES[greedy[I0]]}",
                 fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("figures/value_iteration.pdf")

    with open("results/task1.json", "w") as f:
        json.dump({"eta": ETA, "sweeps": K, "v_x0": v[I0], "greedy_x0": NAMES[greedy[I0]],
                   "v": v.tolist(), "greedy": [NAMES[g] for g in greedy]}, f, indent=1)
    print("Saved figures/value_iteration.pdf and results/task1.json")


if __name__ == "__main__":
    main()
