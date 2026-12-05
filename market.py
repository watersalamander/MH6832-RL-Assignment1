"""Shared binomial market, wealth grid, portfolio menu and exact MDP model.

Every task imports this module, so Tasks 1-3 use the same market, grid and
portfolios. The MDP is built exactly from the known return law by
enumerating all up/down outcomes of the stocks held by each portfolio.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

# --------------------------------------------------------------------------
# Market: d = 10 independent binomial stocks (weekly returns)
# --------------------------------------------------------------------------
R_UP = np.array([0.020, 0.030, 0.035, 0.045, 0.050, 0.060, 0.080, 0.100, 0.120, 0.150])
R_DN = np.array([-0.015, -0.020, -0.030, -0.035, -0.040, -0.050, -0.060, -0.080, -0.090, -0.110])
P_UP = np.array([0.55, 0.52, 0.56, 0.53, 0.54, 0.51, 0.50, 0.49, 0.48, 0.47])
D = len(P_UP)

# --------------------------------------------------------------------------
# Wealth grid and preferences
# --------------------------------------------------------------------------
L, X0, H = 35, 50, 65
GRID = np.arange(L, H, 1, dtype=float)  # {35, 36, ..., 64}, whole-dollar grid
M = len(GRID)
LOW, HIGH = M, M + 1  # indices of the two absorbing terminal states
ALPHA = 0.02  # CARA risk aversion
GAMMA = 0.90  # weekly discount factor
I0 = int(np.searchsorted(GRID, X0))  # index of x0 in the grid

# --------------------------------------------------------------------------
# Portfolio menu D: dollar amount invested in each stock
# --------------------------------------------------------------------------
def _port(**holdings: float) -> np.ndarray:
    a = np.zeros(D)
    for k, v in holdings.items():
        a[int(k[1:])] = v
    return a


MENU = [
    ("Defensive",   _port(s0=20)),                              # b = 20 <= L
    ("Blue-chip",   _port(s1=15, s2=15)),                       # b = 30
    ("Balanced",    _port(s0=10, s1=10, s2=10, s3=10)),         # b = 40
    ("Mid-cap",     _port(s4=30)),                              # b = 30
    ("Index",       np.full(D, 5.0)),                           # b = 50
    ("Growth",      _port(s6=20, s7=20)),                       # b = 40
    ("Aggressive",  _port(s9=40)),                              # b = 40
    ("High-beta",   _port(s8=25, s9=25)),                       # b = 50
]
NAMES = [n for n, _ in MENU]
A_VEC = np.array([a for _, a in MENU])
COST = A_VEC.sum(axis=1)  # b(a)
NA = len(MENU)
assert COST.min() <= L


def utility(y):
    return 1.0 - np.exp(-ALPHA * np.asarray(y, dtype=float))


def project(y: float) -> int:
    """Phi_G: index of the next state (grid index, LOW or HIGH)."""
    if y < L:
        return LOW
    if y >= H:
        return HIGH
    return int(np.searchsorted(GRID, y, side="right") - 1)


def feasible(i: int) -> np.ndarray:
    """Indices of feasible portfolios A(x) at grid index i."""
    return np.flatnonzero(COST <= GRID[i] + 1e-12)


def pnl_distribution(a: np.ndarray):
    """Exact law of a . Z: enumerate the 2^k outcomes of the k held stocks."""
    held = np.flatnonzero(a)
    vals, probs = [], []
    for ups in itertools.product([1, 0], repeat=len(held)):
        ups = np.array(ups)
        z = np.where(ups == 1, R_UP[held], R_DN[held])
        pr = np.prod(np.where(ups == 1, P_UP[held], 1 - P_UP[held]))
        vals.append(float(a[held] @ z))
        probs.append(float(pr))
    vals, probs = np.round(np.array(vals), 12), np.array(probs)
    uniq, inv = np.unique(vals, return_inverse=True)  # merge equal P&L values
    p = np.zeros(len(uniq))
    np.add.at(p, inv, probs)
    return uniq, p


PNL = [pnl_distribution(a) for a in A_VEC]


def portfolio_moments(k: int):
    v, p = PNL[k]
    mean = float(p @ v)
    return mean, float(p @ (v - mean) ** 2)


@dataclass
class MDP:
    """Exact finite MDP. P[i, k] is a length-(M+2) next-state law, R[i, k] the
    expected reward E[U(Y)], FEAS[i, k] marks feasible pairs."""
    P: np.ndarray = field(default=None)
    R: np.ndarray = field(default=None)
    FEAS: np.ndarray = field(default=None)


def build_mdp() -> MDP:
    P = np.zeros((M, NA, M + 2))
    R = np.zeros((M, NA))
    FEAS = np.zeros((M, NA), dtype=bool)
    for i, x in enumerate(GRID):
        for k in feasible(i):
            FEAS[i, k] = True
            vals, probs = PNL[k]
            for v, pr in zip(vals, probs):
                y = x + v
                P[i, k, project(y)] += pr
                R[i, k] += pr * utility(y)
    return MDP(P, R, FEAS)


def q_from_v(mdp: MDP, v: np.ndarray) -> np.ndarray:
    """Q(x, a) = E[U(Y) + gamma v(Phi(Y))], terminal values zero; -inf if infeasible."""
    v_full = np.concatenate([v, [0.0, 0.0]])
    q = mdp.R + GAMMA * mdp.P @ v_full
    return np.where(mdp.FEAS, q, -np.inf)


def evaluate_policy(mdp: MDP, pi: np.ndarray) -> np.ndarray:
    """Exact v_pi for a stochastic policy pi[i, k] by solving (I - gamma P_pi) v = r_pi."""
    P_pi = np.einsum("ik,ikj->ij", pi, mdp.P)[:, :M]
    r_pi = (pi * mdp.R).sum(axis=1)
    return np.linalg.solve(np.eye(M) - GAMMA * P_pi, r_pi)


def deterministic(actions: np.ndarray) -> np.ndarray:
    pi = np.zeros((M, NA))
    pi[np.arange(M), actions] = 1.0
    return pi


def epsilon_greedy(mdp: MDP, greedy: np.ndarray, eps: float) -> np.ndarray:
    pi = mdp.FEAS / mdp.FEAS.sum(axis=1, keepdims=True) * eps
    pi[np.arange(M), greedy] += 1 - eps
    return pi


def describe_market() -> str:
    lines = ["Stocks (r_up, r_down, p_up, E[Z], sd[Z]):"]
    for i in range(D):
        mu = P_UP[i] * R_UP[i] + (1 - P_UP[i]) * R_DN[i]
        sd = np.sqrt(P_UP[i] * (1 - P_UP[i])) * (R_UP[i] - R_DN[i])
        lines.append(f"  S{i}: {R_UP[i]:+.3f} {R_DN[i]:+.3f} {P_UP[i]:.2f}  {mu:+.4f} {sd:.4f}")
    lines.append(f"Grid L={L}, x0={X0}, H={H}, step 1 (m={M}); alpha={ALPHA}, gamma={GAMMA}")
    lines.append("Portfolios (b(a), E[a.Z], sd[a.Z]):")
    for k in range(NA):
        mu, var = portfolio_moments(k)
        lines.append(f"  {k} {NAMES[k]:<11} b={COST[k]:4.0f}  mean={mu:+.3f}  sd={np.sqrt(var):.3f}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe_market())
