"""Bootstrap confidence intervals for the main cost figures.

Uses the stored evaluation design (3,000 simulated years, seed 987654321) and
the calibrated baseline instance.  For each portfolio archetype the first-stage
decision is re-solved on the 40-scenario optimisation sample (seed 20261206)
and evaluated on the 3,000-year sample, giving a per-year cost vector of
length 3,000.  A fixed-seed bootstrap (B resamples, with replacement) over
those 3,000 years gives percentile confidence intervals for the expected cost
and for the 95% CVaR.  No new simulation design is introduced.

Also bootstraps the break-even premium of Proposition 4 over its 200,000
Monte-Carlo episodes.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from src.config import Params, baseline_suppliers
from src.disruption import generate
from src.evaluate import evaluate
from src.experiments import ARCH
from src.model import solve

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

B = 5000
SEED = 20261223
N_EVAL = 3000
EVAL_SEED = 987654321
S_OPT = 40
OPT_SEED = 20261206


def arch_costs():
    sup = baseline_suppliers()
    P = Params(S=S_OPT, seed=OPT_SEED)
    sc = generate(sup, P, S=S_OPT, seed=OPT_SEED)
    Pev = Params(S=N_EVAL, seed=EVAL_SEED)
    esc = generate(sup, Pev, S=N_EVAL, seed=EVAL_SEED)
    out = {}
    order = ["CN1", "CN2", "KR", "TW", "DE", "US", "CN1+CN2", "CN1+KR",
             "CN1+TW", "CN1+DE", "CN1+US", "KR+TW", "CN1+KR+TW",
             "CN1+KR+US", "CN1+KR+TW+US", "ALL", "FREE"]
    for name in order:
        if name == "FREE":
            sol = solve(sup, P, sc, time_limit=170)
        else:
            sol = solve(sup, P, sc, fix_support=ARCH[name], time_limit=170)
        if sol.status != "optimal":
            print("SKIP", name, sol.status)
            continue
        m = evaluate(sup, Pev, esc, sol.w, sol.B, sol.R, sol.alpha)
        out[name] = (sol, m.cost.copy())
        print(f"{name:18s} mean={m.mean_cost/1e6:.3f} cvar={m.cvar/1e6:.3f}")
    return out


def bootstrap_costs(costs, B, seed):
    rng = np.random.default_rng(seed)
    n = len(costs)
    k = max(1, int(np.ceil(0.05 * n)))
    means = np.empty(B)
    cvars = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        s = costs[idx]
        means[b] = s.mean()
        cvars[b] = np.sort(s)[-k:].mean()
    return means, cvars


def main():
    os.makedirs(RES, exist_ok=True)
    results = arch_costs()
    np.savez(os.path.join(RES, "bootstrap_costs.npz"),
             **{k: v[1] for k, v in results.items()})

    rows = []
    for name, (sol, c) in results.items():
        means, cvars = bootstrap_costs(c, B, SEED)
        k = max(1, int(np.ceil(0.05 * len(c))))
        tail = np.sort(c)[-k:].mean()
        rows.append(dict(
            portfolio=name, n_active=int((sol.w > 1e-6).sum()),
            mean_cost=round(float(c.mean()) / 1e6, 3),
            mean_ci_lo=round(float(np.percentile(means, 2.5)) / 1e6, 3),
            mean_ci_hi=round(float(np.percentile(means, 97.5)) / 1e6, 3),
            cvar95=round(float(tail) / 1e6, 3),
            cvar_ci_lo=round(float(np.percentile(cvars, 2.5)) / 1e6, 3),
            cvar_ci_hi=round(float(np.percentile(cvars, 97.5)) / 1e6, 3),
        ))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "bootstrap_ci.csv"), index=False)
    print(df.to_string(index=False))

    # Break-even premium bootstrap over 200,000 episodes.
    D = 100_000.0
    T = 26
    b = 60.0
    kcost = 11.16
    F = 6_000.0
    L_VALUES = np.arange(4, 13, dtype=float)
    u = 1.0 - (1.0 - 0.004) ** T
    w_use = 0.23
    p = u + (1.0 - u) * w_use

    def W_and_q(r):
        if r <= 0 or b * r <= kcost:
            return 0.0, 0.0
        br = b * r
        if br <= 9.0 * kcost / 8.0:
            q = 4.0
            return (br - kcost) * q * D, q
        target = kcost / br
        q = 12.0 - 9.0 * target
        Emin = float(np.mean(np.minimum(L_VALUES, q)))
        return br * D * Emin - kcost * q * D, q

    Wp, qp = W_and_q(p)
    Wu, qu = W_and_q(u)

    rng = np.random.default_rng(7)
    N = 200_000
    L = rng.choice(L_VALUES, size=N)
    event_p = rng.random(N) < p
    event_u = rng.random(N) < u
    saved_p = np.where(event_p, D * np.minimum(L, qp), 0.0)
    saved_u = np.where(event_u, D * np.minimum(L, qu), 0.0)
    contrib_p = b * saved_p - kcost * qp * D
    contrib_u = b * saved_u - kcost * qu * D

    rng2 = np.random.default_rng(SEED + 1)
    vals = np.empty(B)
    deltas = np.empty(B)
    Wp_bs = np.empty(B)
    Wu_bs = np.empty(B)
    for bb in range(B):
        idx = rng2.integers(0, N, size=N)
        Wp_b = float(contrib_p[idx].mean())
        Wu_b = float(contrib_u[idx].mean())
        value_b = Wp_b - Wu_b
        vals[bb] = value_b / 1e6
        deltas[bb] = max(0.0, (value_b - F) / (D * T))
        Wp_bs[bb] = Wp_b / 1e6
        Wu_bs[bb] = Wu_b / 1e6

    be = pd.DataFrame([dict(
        w=w_use, p=round(p, 3),
        delta_star_point=round(max(0.0, (Wp - Wu - F) / (D * T)), 3),
        delta_star_ci_lo=round(float(np.percentile(deltas, 2.5)), 3),
        delta_star_ci_hi=round(float(np.percentile(deltas, 97.5)), 3),
        value_musd=round((Wp - Wu) / 1e6, 3),
        value_ci_lo=round(float(np.percentile(vals, 2.5)), 3),
        value_ci_hi=round(float(np.percentile(vals, 97.5)), 3),
        Wp_point_musd=round(Wp / 1e6, 3),
        Wp_ci_lo=round(float(np.percentile(Wp_bs, 2.5)), 3),
        Wp_ci_hi=round(float(np.percentile(Wp_bs, 97.5)), 3),
        Wu_point_musd=round(Wu / 1e6, 3),
        Wu_ci_lo=round(float(np.percentile(Wu_bs, 2.5)), 3),
        Wu_ci_hi=round(float(np.percentile(Wu_bs, 97.5)), 3),
    )])
    be.to_csv(os.path.join(RES, "bootstrap_breakeven.csv"), index=False)
    print(be.to_string(index=False))

    meta = dict(B=B, seed=SEED, n_eval=N_EVAL, eval_seed=EVAL_SEED,
                opt_seed=OPT_SEED, s_opt=S_OPT)
    with open(os.path.join(RES, "bootstrap_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
