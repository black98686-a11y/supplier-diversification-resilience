"""Two-stage mixed-integer stochastic program for supplier-portfolio design.

First stage (here-and-now, before any shock is observed)
    alpha_i in {0,1}   engage supplier i            (fixed cost f_i, charged once)
    w1_i, w2_i         contracted weekly volume in the list-price block
                       (0 <= w1 <= qb) and in the discounted incremental block
                       (0 <= w2 <= kmax - qb, only if beta_i = 1)
    B                  inventory buffer held at t = 0
    R                  emergency-capacity option reserved per week

Second stage (recourse, scenario s, week t)
    y_{s,t,i}          units drawn against the committed volume (already paid)
    e_{s,t,i}          in-season top-up bought at the spot premium
    z_{s,t}            emergency-source purchases (capped by R and by cap_e)
    u_{s,t}            unmet demand (lost sales, penalty b)
    I_{s,t}            ending inventory

Objective (mean-CVaR with an optional distributionally robust layer)
    min  first-stage cost
       + (1-lam) * W + lam * CVaR_alpha
    where W = (1-eps) * E_hat[C_s] + eps * max_s C_s.

W is the worst-case expectation over the eps-contamination ambiguity set
{(1-eps) P_hat + eps Q : Q any distribution on the scenario set}; it nests
sample-average approximation (eps = 0) and a minimax/worst-case model (eps = 1).
Everything is linear, so the whole model is a MILP with 2N binary variables.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional
import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

from .config import Params, Supplier
from .disruption import Scenarios


@dataclass
class Solution:
    status: str
    obj: float
    alpha: np.ndarray
    w: np.ndarray
    B: float
    R: float
    C: np.ndarray            # scenario costs C_s
    first_stage: float
    mean_cost: float
    cvar: float
    worst: float
    runtime: float
    support: List[int]

    def summary(self) -> Dict[str, float]:
        return dict(obj=self.obj, first_stage=self.first_stage,
                    mean_cost=self.mean_cost, cvar=self.cvar,
                    worst=self.worst, n_active=int(self.alpha.sum()),
                    B=self.B, R=self.R)


def _cvar(c: np.ndarray, alpha: float) -> float:
    c = np.sort(c)
    k = max(1, int(np.ceil((1 - alpha) * len(c))))
    return float(c[-k:].mean())


def solve(suppliers: List[Supplier], P: Params, sc: Scenarios,
          lam: Optional[float] = None, eps: Optional[float] = None,
          time_limit: float = 180.0, gap: float = 1e-4,
          fix_support: Optional[List[int]] = None) -> Solution:
    lam = P.lam if lam is None else lam
    eps = P.eps if eps is None else eps
    N, S, T = len(suppliers), sc.cap.shape[0], P.T
    price = np.array([s.price for s in suppliers])
    kmax = np.array([s.kmax for s in suppliers])
    qb = np.array([s.qb for s in suppliers])
    fixed = np.array([s.fixed for s in suppliers])
    c_lo = price * (1 - np.array([s.discount for s in suppliers]))
    cbar = float(price.mean())
    c_spot = price * P.spot_premium
    c_e = P.c_e_mult * cbar
    cB = P.cB_mult * cbar * T / 52.0

    # ---------------- variable layout ----------------
    nv = 0
    ix = {}
    ix["alpha"] = np.arange(nv, nv + N); nv += N
    ix["beta"] = np.arange(nv, nv + N); nv += N
    ix["w1"] = np.arange(nv, nv + N); nv += N
    ix["w2"] = np.arange(nv, nv + N); nv += N
    ix["B"] = nv; nv += 1
    ix["R"] = nv; nv += 1
    ix["eta"] = nv; nv += 1
    ix["v"] = np.arange(nv, nv + S); nv += S
    ix["cmax"] = nv; nv += 1
    ix["y"] = np.arange(nv, nv + S * T * N).reshape(S, T, N); nv += S * T * N
    ix["e"] = np.arange(nv, nv + S * T * N).reshape(S, T, N); nv += S * T * N
    ix["z"] = np.arange(nv, nv + S * T).reshape(S, T); nv += S * T
    ix["u"] = np.arange(nv, nv + S * T).reshape(S, T); nv += S * T
    ix["I"] = np.arange(nv, nv + S * T).reshape(S, T); nv += S * T

    c = np.zeros(nv)
    lb = np.zeros(nv)
    ub = np.full(nv, np.inf)
    integ = np.zeros(nv, dtype=int)

    # first-stage objective
    c[ix["w1"]] = price * T
    c[ix["w2"]] = c_lo * T
    c[ix["alpha"]] = fixed
    c[ix["B"]] = cbar + cB          # buffer units must be bought, plus carrying
    c[ix["R"]] = P.cR
    c[ix["eta"]] = lam
    c[ix["v"]] = lam / ((1 - P.alpha_cvar) * S)
    c[ix["cmax"]] = (1 - lam) * eps

    # binaries
    integ[ix["alpha"]] = 1
    integ[ix["beta"]] = 1
    ub[ix["alpha"]] = 1
    ub[ix["beta"]] = 1
    if fix_support is not None:
        keep = set(fix_support)
        for i in range(N):
            if i not in keep:
                ub[ix["alpha"][i]] = 0
                ub[ix["beta"][i]] = 0
            else:
                # an engaged source must carry at least its minimum viable volume
                lb[ix["w1"][i]] = qb[i]
                ub[ix["alpha"][i]] = 1

    # ---------------- sparse row accumulator ----------------
    rows_r, cols_r, vals_r, rhs_r = [], [], [], []
    rows_e, cols_e, vals_e, rhs_e = [], [], [], []
    nrow_u = 0
    nrow_e = 0

    def add_ub(entries, rhs):
        nonlocal nrow_u
        for col, val in entries:
            rows_r.append(nrow_u); cols_r.append(col); vals_r.append(val)
        rhs_r.append(rhs); nrow_u += 1

    def add_eq(entries, rhs):
        nonlocal nrow_e
        for col, val in entries:
            rows_e.append(nrow_e); cols_e.append(col); vals_e.append(val)
        rhs_e.append(rhs); nrow_e += 1

    # ---------------- first-stage linking constraints ----------------
    for i in range(N):
        add_ub([(ix["w1"][i], 1.0), (ix["alpha"][i], -qb[i])], 0.0)          # w1 <= qb*alpha
        add_ub([(ix["w2"][i], 1.0), (ix["beta"][i], -(kmax[i] - qb[i]))], 0.0)  # w2 <= cap*beta
        add_ub([(ix["beta"][i], qb[i]), (ix["w1"][i], -1.0)], 0.0)          # w1 >= qb*beta
        add_ub([(ix["beta"][i], 1.0), (ix["alpha"][i], -1.0)], 0.0)          # beta <= alpha
    ub[ix["w1"]] = qb
    ub[ix["w2"]] = kmax - qb
    ub[ix["R"]] = P.cap_e

    # ---------------- scenario cost C_s (linear expression) ----------------
    # C_s = sum_t [ sum_i c_spot_i e + c_e z + h I + b u ]
    cs: List[Dict[int, float]] = []
    for s in range(S):
        d: Dict[int, float] = {}
        for t in range(T):
            for i in range(N):
                d[int(ix["e"][s, t, i])] = c_spot[i]
            d[int(ix["z"][s, t])] = c_e
            d[int(ix["I"][s, t])] = P.h
            d[int(ix["u"][s, t])] = P.b
        cs.append(d)

    # mean part of W
    for s in range(S):
        for col, val in cs[s].items():
            c[col] += (1 - lam) * (1 - eps) / S * val

    # ---------------- second-stage constraints ----------------
    for s in range(S):
        # arrival map: for each supplier, list of (arrival_week, order_week)
        arr: List[List[List[int]]] = [[[] for _ in range(T)] for _ in range(N)]
        for i in range(N):
            for t in range(T):
                a = t + int(sc.lead[s, t, i])
                if a < T:
                    arr[i][a].append(t)
        for t in range(T):
            bal = []
            # inventory recursion
            bal.append((int(ix["I"][s, t]), 1.0))
            if t == 0:
                bal.append((int(ix["B"]), -1.0))
            else:
                bal.append((int(ix["I"][s, t - 1]), -1.0))
            # arrivals from orders placed inside the horizon
            for i in range(N):
                for tau in arr[i][t]:
                    bal.append((int(ix["y"][s, tau, i]), -1.0))
                    bal.append((int(ix["e"][s, tau, i]), -1.0))
                # pre-horizon pipeline of the committed volume
                if t < suppliers[i].lead:
                    bal.append((int(ix["w1"][i]), -1.0))
                    bal.append((int(ix["w2"][i]), -1.0))
            bal.append((int(ix["z"][s, t]), -1.0))
            bal.append((int(ix["u"][s, t]), -1.0))
            add_eq(bal, -float(sc.dem[s, t]))

            for i in range(N):
                # committed draw <= contracted volume
                add_ub([(int(ix["y"][s, t, i]), 1.0), (int(ix["w1"][i]), -1.0),
                        (int(ix["w2"][i]), -1.0)], 0.0)
                # delivered <= available capacity
                add_ub([(int(ix["y"][s, t, i]), 1.0), (int(ix["e"][s, t, i]), 1.0)],
                       float(sc.cap[s, t, i]))
                # flexibility clause: in-season top-up <= flex * committed volume
                add_ub([(int(ix["e"][s, t, i]), 1.0), (int(ix["w1"][i]), -P.flex),
                        (int(ix["w2"][i]), -P.flex)], 0.0)
            # emergency source limited by the option and by its own capacity
            add_ub([(int(ix["z"][s, t]), 1.0), (int(ix["R"]), -1.0)], 0.0)
            add_ub([(int(ix["z"][s, t]), 1.0)], float(sc.cap_e[s, t]))
            # lost sales cannot exceed demand
            add_ub([(int(ix["u"][s, t]), 1.0)], float(sc.dem[s, t]))
            # inventory cap (avoid unbounded hoarding)
            ub[ix["I"][s, t]] = 6.0 * P.mu
        # CVaR and worst-case linking
        # v_s >= C_s - eta   (CVaR linearisation)
        add_ub([(int(ix["v"][s]), -1.0), (int(ix["eta"]), -1.0)] +
               [(col, val) for col, val in cs[s].items()], 0.0)
        add_ub([(int(ix["cmax"]), -1.0)] + [(col, val) for col, val in cs[s].items()], 0.0)

    A_u = sp.coo_matrix((vals_r, (rows_r, cols_r)), shape=(nrow_u, nv)).tocsr()
    A_e = sp.coo_matrix((vals_e, (rows_e, cols_e)), shape=(nrow_e, nv)).tocsr()
    cons = [LinearConstraint(A_u, -np.inf, np.array(rhs_r)),
            LinearConstraint(A_e, np.array(rhs_e), np.array(rhs_e))]

    t0 = time.time()
    res = milp(c=c, constraints=cons, integrality=integ,
               bounds=Bounds(lb, ub),
               options={"time_limit": time_limit, "mip_rel_gap": gap, "presolve": True})
    rt = time.time() - t0
    if res.x is None:
        return Solution("infeasible", np.inf, np.zeros(N), np.zeros(N), 0.0, 0.0,
                        np.zeros(S), np.inf, np.inf, np.inf, np.inf, rt, [])

    x = res.x
    alpha = np.round(x[ix["alpha"]]).astype(int)
    w = x[ix["w1"]] + x[ix["w2"]]
    C = np.array([sum(v * x[col] for col, v in cs[s].items()) for s in range(S)])
    fs = float(fixed @ alpha + T * (price @ x[ix["w1"]] + c_lo @ x[ix["w2"]])
               + cB * x[ix["B"]] + P.cR * x[ix["R"]])
    status = "optimal" if res.status == 0 else f"status{res.status}"
    return Solution(status=status, obj=float(res.fun), alpha=alpha, w=w,
                    B=float(x[ix["B"]]), R=float(x[ix["R"]]), C=C,
                    first_stage=fs, mean_cost=float(C.mean()),
                    cvar=_cvar(C, P.alpha_cvar), worst=float(C.max()),
                    runtime=rt, support=[i for i in range(N) if alpha[i] == 1])
