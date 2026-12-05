# MH6832 Assignment 1 — Portfolio optimization in a binomial market

This repository solves one finite, time-homogeneous MDP (a weekly portfolio choice on a
whole-dollar wealth grid with two absorbing exits) with three methods:

| Task | File | Method | Output |
|---|---|---|---|
| — | `market.py` | Shared market, grid, portfolio menu, projection Φ_G and exact transition model | – |
| 1 | `task1_value_iteration.py` | Value iteration with exact expectations | `figures/value_iteration.pdf` (Figure 1), `results/task1.json` |
| 2 | `task2_policy_iteration.py` | Policy iteration (exact linear-solve evaluation, greedy improvement, keep current portfolio on ties) | `figures/policy_iteration.pdf` (Figure 2), Table 1 printed, `results/task2.json` |
| 3 | `task3_mc_control.py` | First-visit Monte Carlo control: exploring starts, ε = 0.1 and ε = 0.3 | `figures/exploration_sensitivity.pdf` (Figure 3), Table 2 printed, `results/task3.json` |

The figures used in the report (submitted separately as a PDF) are committed in `figures/`, and
the numerical results behind them in `results/`; running the scripts regenerates both.

## Setup

Requires Python ≥ 3.10 (tested with Python 3.13.1 on Windows 11).

```bash
git clone <this repository URL>
cd <repository folder>
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

All commands below are run from the repository root. Each task script is self-contained (Task 2
re-runs Task 1 for the agreement check, Task 3 re-runs Task 2 for the benchmark v*), so any task
can be reproduced on its own, in any order.

## Model (common to all tasks, defined in `market.py`)

- d = 10 independent binomial stocks; up/down returns r⁺ ∈ [2%, 15%], r⁻ ∈ [−11%, −1.5%],
  pairwise distinct up-probabilities p ∈ {0.47, …, 0.56}. Print the full table with
  `python market.py`.
- Wealth grid G = {35, 36, …, 64} (L = 35, x0 = 50, H = 65, m = 30), states G ∪ {Low, High}.
- Menu D of 8 portfolios (Defensive, Blue-chip, Balanced, Mid-cap, Index, Growth, Aggressive,
  High-beta), costs b(a) ∈ {20, 30, 40, 50}; min b(a) = 20 ≤ L. Uninvested cash earns 0.
- CARA utility U(y) = 1 − exp(−0.02 y), weekly discount γ = 0.90.
- Expectations in Tasks 1–2 are exact: the law of a·Z is enumerated over the 2^k up/down outcomes
  of the k stocks held by portfolio a (k ≤ 10, so at most 1024 outcomes).

## Task 1 — value iteration

```bash
python task1_value_iteration.py
```

Starts at v0 = 0, sweeps all x ∈ G with the Bellman optimality operator, terminal values 0, stops
when max |v_{k+1} − v_k| ≤ η = 1e-8. Runs in about a second.

Expected output: **167 sweeps, v_K(x0) = 6.249480, greedy portfolio at x0 = Index**, and the
file `figures/value_iteration.pdf` (Figure 1).

## Task 2 — policy iteration

```bash
python task2_policy_iteration.py
```

Initial policy: *Defensive* at every wealth level. Each round evaluates the policy exactly by
solving (I − γP_π)v = r_π, then improves greedily; a challenger replaces the current portfolio
only if it is better by more than 1e-10 (ties keep the current portfolio). Runs in about a second.

Expected output: **v_{π_j}(x0) = 5.868583, 6.233917, 6.239464, 6.248726, 6.249480 for rounds
j = 0,…,4** (policy unchanged after round 4), Table 1 printed to the console,
`max_x |v_VI − v_PI| = 7.6e-08` with identical greedy portfolios at all 30 wealth levels, and
`figures/policy_iteration.pdf` (Figure 2).

## Task 3 — first-visit Monte Carlo control

```bash
python task3_mc_control.py
```

Trains three runs of 100,000 episodes each (seeds 11 for exploring starts, 12 for ε = 0.1,
13 for ε = 0.3), using only sampled weekly return vectors Z. q̂0 = 0, tie rule = lowest menu index,
so π0 = Defensive everywhere. Exploring starts draw (X0, A0) uniformly over all feasible
(x, a) pairs; ε-greedy runs start at x0. Each frozen checkpoint policy (n = 100, 1k, 10k, 30k,
100k) is evaluated exactly from x0 under the known law (greedy for exploring starts, ε-greedy for
the ε runs) and compared with v*(x0) from Task 2. Table 2 uses 10,000 fresh test episodes per
policy from x0 (seed 2026). **Runtime: about 10 minutes** on a laptop (progress is printed after each run).

Expected output: the console results in the tables below, `figures/exploration_sensitivity.pdf`
(Figure 3) and `results/task3.json`.

A quick smoke test (2,000 episodes, ~15 seconds; *not* the reported results). It writes to
`figures/exploration_sensitivity_quick.pdf` and `results/task3_quick.json`, so the reported
Figure 3 and `results/task3.json` are left untouched:

```bash
python task3_mc_control.py --quick
```

Expected console output (full budget):

| Run (seed) | gap at n = 100 | 1,000 | 10,000 | 30,000 | 100,000 | g_n(x0) first → last |
|---|---|---|---|---|---|---|
| Exploring starts, greedy (11) | 0.17454 | 0.03863 | 0.03040 | 0.02028 | 0.01459 | High-beta → Growth |
| ε = 0.1, ε-greedy (12) | 0.30110 | 0.09761 | 0.07795 | 0.05505 | 0.04858 | Balanced → Index |
| ε = 0.3, ε-greedy (13) | 0.27927 | 0.17763 | 0.15712 | 0.15413 | 0.14221 | Growth → Index |

Table 2 (10,000 fresh episodes from x0, seed 2026):

| Policy | fraction Y_τ < L | fraction Y_τ ≥ H | mean τ (weeks) |
|---|---|---|---|
| Greedy after exploring starts | 1.0000 | 0.0000 | 127.1 |
| ε-greedy (ε = 0.1) | 0.9764 | 0.0236 | 91.4 |

The full console log of the reported run is saved in `results/task3_log.txt`.

## Determinism

Tasks 1–2 are deterministic. Task 3 uses `numpy.random.default_rng` with the fixed seeds above, so
re-running it reproduces the reported numbers exactly with the same NumPy version (NumPy's
`Generator` streams are stable across platforms).
