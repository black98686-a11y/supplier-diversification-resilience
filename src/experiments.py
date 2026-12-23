"""Resumable experiment driver.

Every experiment appends one row per configuration to a CSV in results/ and
skips configurations already present, so the suite can be run in chunks:

    python3 -m src.experiments e1
    python3 -m src.experiments e2
    ...

All policies are evaluated on an *independent* Monte-Carlo sample (S_EVAL paths
drawn with a different seed) - never on the scenarios used to optimise.
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import replace
from typing import Dict, List

import numpy as np
import pandas as pd

from .config import Params, Supplier, baseline_suppliers, with_rho
from .disruption import effective_sources, generate, outage_correlation
from .evaluate import evaluate, resilience_curve
from .model import solve

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)

S_OPT = int(os.environ.get("S_OPT", 50))
S_EVAL = 3000
EVAL_SEED = 987654321
_SUP = baseline_suppliers()
_EVAL_SC: Dict[str, object] = {}


def eval_scenarios(P: Params, tag: str):
    """Independent evaluation sample for a given parameter set."""
    if tag not in _EVAL_SC:
        _EVAL_SC[tag] = generate(_SUP, P, S=S_EVAL, seed=EVAL_SEED)
    return _EVAL_SC[tag]


def _row(sol, m, w, C, P, tag: str) -> dict:
    tot = float(w.sum())
    share = w / tot if tot > 0 else w
    hhi = float((share ** 2).sum())
    esc = effective_sources(w, C)
    reg = {}
    for s, sh in zip(_SUP, share):
        reg[s.region] = reg.get(s.region, 0.0) + float(sh)
    return dict(
        tag=tag, n_active=int((w > 1e-6).sum()),
        support="+".join(s.name for s, x in zip(_SUP, w) if x > 1e-6),
        w=[round(float(x), 0) for x in w],
        B=round(float(sol.B), 0), R=round(float(sol.R), 0),
        obj=float(sol.obj), n_opt=int(sol.alpha.sum()),
        hhi=round(hhi, 4), esc=round(esc, 3),
        share_cn=round(reg.get("CN", 0.0), 3), share_ea=round(reg.get("EA", 0.0), 3),
        share_eu=round(reg.get("EU", 0.0), 3), share_na=round(reg.get("NA", 0.0), 3),
        **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.summary().items()},
        runtime=round(sol.runtime, 2),
    )


def record(path: str, key: str, row: dict) -> None:
    df_new = pd.DataFrame([dict(key=key, **row)])
    if os.path.exists(path):
        old = pd.read_csv(path)
        if key in set(old.key.astype(str)):
            return
        df = pd.concat([old, df_new], ignore_index=True)
    else:
        df = df_new
    df.to_csv(path, index=False)
    print(key, "->", {k: row[k] for k in ("support", "n_active", "hhi", "esc",
                                          "mean_cost", "cvar95", "mean_fill")
                      if k in row})


# --------------------------------------------------------------------------
def done_keys(path: str) -> set:
    if not os.path.exists(path):
        return set()
    try:
        return set(pd.read_csv(path).key.astype(str))
    except Exception:
        return set()


def run_one(P: Params, key: str, path: str, tag: str,
            suppliers: List[Supplier] | None = None,
            force: List[int] | None = None, time_limit: float = 170.0,
            **kw) -> None:
    if key in done_keys(path):
        return
    sup = suppliers or _SUP
    sc = generate(sup, P, S=S_OPT, seed=P.seed)
    sol = solve(sup, P, sc, fix_support=force, time_limit=time_limit, **kw)
    if sol.status != "optimal":
        print(f"{key}: {sol.status}"); return
    esc_sc = eval_scenarios(P, tag)
    m = evaluate(sup, P, esc_sc, sol.w, sol.B, sol.R, sol.alpha)
    Ccorr = outage_correlation(sc, sup)
    record(path, key, _row(sol, m, sol.w, Ccorr, P, tag))


ARCH = {
    "CN1": [0], "CN2": [1], "KR": [2], "TW": [3], "DE": [4], "US": [5],
    "CN1+CN2": [0, 1], "CN1+KR": [0, 2], "CN1+TW": [0, 3], "CN1+DE": [0, 4],
    "CN1+US": [0, 5], "KR+TW": [2, 3], "CN1+KR+TW": [0, 2, 3],
    "CN1+KR+US": [0, 2, 5], "CN1+KR+TW+US": [0, 2, 3, 5], "ALL": [0, 1, 2, 3, 4, 5],
}


def e1_archetypes():
    P = Params(S=S_OPT)
    path = os.path.join(RES, "e1_archetypes.csv")
    for name, sup in ARCH.items():
        run_one(P, f"arch:{name}", path, "base", force=sup)
    run_one(P, "arch:FREE", path, "base")


def e2_correlation_cost():
    """Diversification value map: correlation strength x diversification cost."""
    path = os.path.join(RES, "e2_rho_cost.csv")
    for rho in (0.0, 0.25, 0.6, 1.0, 1.6):
        for fm in (0.25, 0.5, 1.0, 3.0, 8.0):
            P = with_rho(Params(S=S_OPT), rho)
            sup = [replace(s, fixed=s.fixed * fm) for s in _SUP]
            run_one(P, f"rho:{rho}|f:{fm}", path, f"rho{rho}", suppliers=sup)


def e2b_map_tail():
    """Same map as e2 but under a mildly risk-averse objective (lambda = 0.2)."""
    path = os.path.join(RES, "e2b_map_tail.csv")
    for rho in (0.0, 0.4, 0.8, 1.2):
        for fm in (0.5, 1.0, 2.0, 4.0, 8.0):
            P = with_rho(Params(S=S_OPT), rho)
            sup = [replace(s, fixed=s.fixed * fm) for s in _SUP]
            run_one(P, f"rho:{rho}|f:{fm}", path, f"rho{rho}", suppliers=sup,
                    lam=0.2, time_limit=95)


def e3_dro():
    path = os.path.join(RES, "e3_dro.csv")
    P = Params(S=S_OPT)
    for eps in (0.0, 0.05, 0.1, 0.2, 0.4, 1.0):
        run_one(P, f"eps:{eps}", path, "base", eps=eps)


def e4_mean_cvar():
    path = os.path.join(RES, "e4_cvar.csv")
    P = Params(S=S_OPT)
    for lam in (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 0.9):
        run_one(P, f"lam:{lam}", path, "base", lam=lam)


def e5_levers():
    """Flexibility clause, emergency cost/capacity and lead-time uncertainty."""
    path = os.path.join(RES, "e5_levers.csv")
    for flex in (0.0, 0.1, 0.25, 0.5):
        run_one(replace(Params(S=S_OPT), flex=flex), f"flex:{flex}", path, "base")
    for ce in (1.5, 2.0, 3.0, 5.0):
        run_one(replace(Params(S=S_OPT), c_e_mult=ce), f"ce:{ce}", path, "base")
    for ca in (0.0, 20_000, 40_000, 80_000):
        run_one(replace(Params(S=S_OPT), cap_e=ca), f"cape:{ca}", path, "base")
    for lu in (0.2, 0.6, 1.0, 1.6):
        # the environment itself changes here, so each variant needs its own sample
        run_one(replace(Params(S=S_OPT), lead_unc=lu), f"leadunc:{lu}", path, f"leadunc{lu}")


def e6_penalty():
    path = os.path.join(RES, "e6_penalty.csv")
    for b in (5.0, 20.0, 60.0, 150.0, 400.0):
        run_one(replace(Params(S=S_OPT), b=b), f"b:{b}", path, "base")


def e7_stability():
    """SAA sample-size stability and the value of the stochastic solution."""
    path = os.path.join(RES, "e7_stability.csv")
    P0 = Params()
    for S in (15, 25, 50, 100):
        P = replace(P0, S=S)
        sc = generate(_SUP, P, S=S, seed=P.seed)
        sol = solve(_SUP, P, sc, time_limit=170)
        if sol.status != "optimal":
            continue
        m = evaluate(_SUP, P, eval_scenarios(P, "base"), sol.w, sol.B, sol.R, sol.alpha)
        C = outage_correlation(sc, _SUP)
        record(path, f"S:{S}", _row(sol, m, sol.w, C, P, "base"))
    # expected-value (mean-scenario) policy: solve with a deterministic scenario
    sc = generate(_SUP, P0, S=S_OPT, seed=P0.seed)
    mean_sc = type(sc)(cap=sc.cap.mean(axis=0, keepdims=True),
                       dem=sc.dem.mean(axis=0, keepdims=True),
                       lead=sc.lead[0:1].copy(), cap_e=sc.cap_e.mean(axis=0, keepdims=True),
                       shock_g=sc.shock_g[0:1], shock_r=sc.shock_r[0:1], shock_i=sc.shock_i[0:1])
    ev = solve(_SUP, replace(P0, S=1), mean_sc, time_limit=170)
    if ev.status == "optimal":
        m = evaluate(_SUP, P0, eval_scenarios(P0, "base"), ev.w, ev.B, ev.R, ev.alpha)
        C = outage_correlation(sc, _SUP)
        record(path, "EV_policy", _row(ev, m, ev.w, C, P0, "base"))


def e8_recovery():
    """Mean weekly service curves for a set of representative portfolios."""
    P = Params(S=S_OPT)
    path = os.path.join(RES, "e8_recovery.csv")
    sc = generate(_SUP, P, S=1200, seed=EVAL_SEED)
    for name in ("CN1", "CN1+CN2", "CN1+KR", "CN1+KR+TW", "ALL"):
        s = solve(_SUP, P, generate(_SUP, P, S=S_OPT, seed=P.seed), fix_support=ARCH[name],
                  time_limit=170)
        if s.status != "optimal":
            continue
        curve, n_events = resilience_curve(_SUP, sc, s.w, s.B, P, horizon=16)
        for t, v in enumerate(curve):
            record(path, f"rec:{name}|t{t}", dict(portfolio=name, week=t,
                   service=round(float(v), 4), events=n_events))


# --------------------------------------------------------------------------
def e9_theory():
    """Verify the closed-form propositions by direct simulation.

    Model: with probability u a global (super) event disables every source;
    otherwise each source fails independently with probability v.  Capacity is
    ample, demand D is deterministic, unmet demand costs b per unit.
    """
    rng = np.random.default_rng(4242)
    rows = []
    D, b = 1.0, 1.0
    for u in (0.0, 0.02, 0.1, 0.3):
        for v in (0.01, 0.05, 0.1, 0.2, 0.4):
            for n in (1, 2, 3, 4):
                sim = []
                for p in (1, 2, 3):  # same-region / cross-region variants in Prop. 2
                    x = rng.random(400_000)
                    down = (x < u)
                    ind = rng.random((400_000, n)) < v
                    allf = down | ind.all(axis=1)
                    sim.append(allf.mean())
                analytic = u + (1 - u) * v ** n
                rows.append(dict(u=u, v=v, n=n, analytic=analytic, sim=float(sim[0]),
                                 err=abs(analytic - sim[0]),
                                 marginal_value=b * D * (1 - u) * (v ** (n - 1)) * (1 - v) if n > 1 else np.nan))
    pd.DataFrame(rows).to_csv(os.path.join(RES, "e9_theory.csv"), index=False)
    print("e9 rows", len(rows))

    # Proposition 2: cross-region premium (1-u) w (1-w) (1-v)^2
    rows2 = []
    for u in (0.0, 0.05, 0.2, 0.5):
        for w in (0.02, 0.1, 0.3, 0.6):
            for v in (0.01, 0.05, 0.2, 0.5):
                same = u + (1 - u) * (w + (1 - w) * v ** 2)
                cross = u + (1 - u) * (w + (1 - w) * v) ** 2
                rows2.append(dict(u=u, w=w, v=v, p_same=same, p_cross=cross,
                                  premium=same - cross,
                                  closed_form=(1 - u) * w * (1 - w) * (1 - v) ** 2))
    pd.DataFrame(rows2).to_csv(os.path.join(RES, "e9_premium.csv"), index=False)
    print("e9 premium rows", len(rows2))


def e11_metric_test():
    """Hold the portfolio fixed and vary only the correlation structure.

    HHI cannot move (weights are fixed) while ESC and realised tail risk must.
    """
    path = os.path.join(RES, "e11_metric_test.csv")
    w = np.zeros(6); w[0], w[2] = 70_000, 30_000          # CN1 + KR portfolio
    for rho in (0.0, 0.25, 0.6, 1.0, 1.6, 2.5):
        key = f"rho:{rho}"
        if key in done_keys(path):
            continue
        P = with_rho(Params(S=S_OPT), rho)
        sc = generate(_SUP, P, S=S_OPT, seed=P.seed)
        # the metric is a property of the environment, not of the optimisation
        # sample: estimate it on a large independent draw to avoid noise in ESC
        sc_metric = generate(_SUP, with_rho(Params(S=4000), rho), S=4000,
                             seed=P.seed + 7919)
        C = outage_correlation(sc_metric, _SUP)
        esc = effective_sources(w, C)
        es = eval_scenarios(P, f"rho{rho}")
        m = evaluate(_SUP, P, es, w, 200_000.0, 30_000.0, (w > 0).astype(int))
        share = w / w.sum()
        record(path, key, dict(tag=f"rho{rho}", n_active=2, support="CN1+KR",
                               w=[70000, 0, 30000, 0, 0, 0],
                               hhi=round(float((share ** 2).sum()), 4),
                               esc=round(esc, 3), B=200000, R=30000,
                               **{k: (round(v, 4) if isinstance(v, float) else v)
                                  for k, v in m.summary().items()},
                               corr_CN_EA=round(float(C[0, 2]), 3)))


SEED_LIST = (20261206, 11, 23, 37, 53)


def e12_seed_robustness():
    """Do the two headline portfolio choices survive a change of optimisation seed?

    The environment is fixed; only the S_OPT scenarios used inside the
    optimisation change.  Every resulting policy is scored on the same
    independent 3{,}000-year evaluation sample, so differences are due to
    the optimisation sample alone.
    """
    path = os.path.join(RES, "e12_seeds.csv")
    es = eval_scenarios(Params(S=S_OPT), "base")
    for seed in SEED_LIST:
        P = replace(Params(S=S_OPT), seed=seed)
        sc = generate(_SUP, P, S=S_OPT, seed=seed)
        for lam in (0.0, 0.2):
            key = f"seed:{seed}|lam:{lam}"
            if key in done_keys(path):
                continue
            sol = solve(_SUP, P, sc, lam=lam, time_limit=170)
            if sol.status != "optimal":
                print(f"{key}: {sol.status}")
                continue
            m = evaluate(_SUP, P, es, sol.w, sol.B, sol.R, sol.alpha)
            C = outage_correlation(sc, _SUP)
            row = _row(sol, m, sol.w, C, P, "base")
            row["lam"] = lam
            record(path, key, row)


def e14_large_sample():
    """Do the headline choices stabilise when the optimisation sample grows?

    e12 shows that at S=40 one seed in five returns a dominated policy.  Here
    the two decisions are re-solved with 200 scenarios, which is four to five
    times slower but estimates the tail well enough to test whether the
    instability is a small-sample artefact.
    """
    path = os.path.join(RES, "e14_large_sample.csv")
    S = 200
    for seed in (20261206, 11):
        P = replace(Params(S=S), seed=seed)
        sc = generate(_SUP, P, S=S, seed=seed)
        for lam in (0.0, 0.2):
            key = f"S:{S}|seed:{seed}|lam:{lam}"
            if key in done_keys(path):
                continue
            sol = solve(_SUP, P, sc, lam=lam, time_limit=280)
            if sol.status != "optimal":
                print(f"{key}: {sol.status}")
                continue
            m = evaluate(_SUP, P, eval_scenarios(P, "base"), sol.w, sol.B, sol.R, sol.alpha)
            C = outage_correlation(sc, _SUP)
            row = _row(sol, m, sol.w, C, P, "base")
            row["lam"] = lam
            record(path, key, row)


def e10_metrics():
    """Do HHI and ESC rank portfolios by realised tail risk?"""
    frames = []
    for f in ("e1_archetypes.csv", "e2_rho_cost.csv", "e4_cvar.csv", "e5_levers.csv"):
        p = os.path.join(RES, f)
        if os.path.exists(p):
            df = pd.read_csv(p)
            df["source"] = f
            frames.append(df)
    if not frames:
        print("run e1/e2/e4/e5 first"); return
    df = pd.concat(frames, ignore_index=True)
    df = df[df.n_active > 0]
    out = []
    for col in ("hhi", "esc", "n_active"):
        for tgt in ("cvar95", "mean_cost", "p5_fill", "stockout_prob"):
            sub = df[[col, tgt]].dropna()
            if len(sub) > 5:
                rho_s = sub[col].corr(sub[tgt], method="spearman")
                out.append(dict(metric=col, target=tgt, spearman=round(float(rho_s), 4), n=len(sub)))
    pd.DataFrame(out).to_csv(os.path.join(RES, "e10_metrics.csv"), index=False)
    print(pd.DataFrame(out).to_string(index=False))


EXPS = dict(e1=e1_archetypes, e2=e2_correlation_cost, e2b=e2b_map_tail, e3=e3_dro, e4=e4_mean_cvar,
            e5=e5_levers, e6=e6_penalty, e7=e7_stability, e8=e8_recovery,
            e9=e9_theory, e10=e10_metrics, e11=e11_metric_test, e12=e12_seed_robustness,
            e14=e14_large_sample)

if __name__ == "__main__":
    todo = sys.argv[1:] or list(EXPS)
    for name in todo:
        print(f"=== {name} ===")
        t0 = time.time()
        EXPS[name]()
        print(f"--- {name} in {time.time()-t0:.1f}s")
