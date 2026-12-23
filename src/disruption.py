"""Correlated-disruption scenario generator.

The shock process is a hierarchical Bernoulli mixture, the standard way of
representing common-cause risk in the supply-risk literature (super-events,
semi-global events and supplier-specific events; Tomlin 2006; Sawik 2014):

    supplier i in region r is down in week t  <=>
        G_t  (global shock)  OR  R_{r,t} (regional shock)  OR  I_{i,t}

G, R and I are independent renewal processes with geometric inter-arrival
times and random severities/durations.  The implied pairwise correlation of
outage indicators is positive within a region and smaller across regions, and
it is *not* a free parameter: it is an output of the four primitive hazards
(p_g, p_r, p_i) and the severities.  That is what makes the diversification
question non-trivial - adding a supplier inside an already-exposed region buys
far less independence than adding one elsewhere.

Capacity, lead time and demand are then drawn conditional on the shock state.
The emergency (spot) source is itself exposed to the global shock, which is
the empirically relevant case (2020-2022: everybody calls the same spot market).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from .config import Params, Supplier, regions


@dataclass
class Scenarios:
    cap: np.ndarray        # (S, T, N) available capacity
    dem: np.ndarray        # (S, T)    demand
    lead: np.ndarray       # (S, T, N) integer lead time for an order placed in t
    cap_e: np.ndarray      # (S, T)    emergency-source capacity
    shock_g: np.ndarray    # (S, T)    global shock indicator
    shock_r: np.ndarray    # (S, T, R) regional shock indicator
    shock_i: np.ndarray    # (S, T, N) idiosyncratic shock indicator

    @property
    def n(self) -> int:
        return self.cap.shape[2]


def _renewal(rng, T: int, hazard: float, lo: int, hi: int, severity, sev_range=None):
    """Simulate a renewal shock process; return (impact (T,), indicator (T,))."""
    impact = np.zeros(T)
    ind = np.zeros(T, dtype=np.int8)
    t = 0
    while True:
        t += rng.geometric(max(hazard, 1e-9))
        if t >= T:
            break
        dur = rng.integers(lo, hi + 1)
        sev = severity if sev_range is None else rng.uniform(*sev_range)
        end = min(T, t + dur)
        impact[t:end] = np.maximum(impact[t:end], sev)
        ind[t:end] = 1
        t = end - 1
    return impact, ind


def generate(suppliers: List[Supplier], P: Params, S: int | None = None,
             seed: int | None = None) -> Scenarios:
    S = P.S if S is None else S
    seed = P.seed if seed is None else seed
    rng = np.random.default_rng(seed)
    T, N = P.T, len(suppliers)
    regs = regions(suppliers)
    R = len(regs)
    ridx = {r: k for k, r in enumerate(regs)}

    cap = np.zeros((S, T, N))
    dem = np.zeros((S, T))
    lead = np.zeros((S, T, N), dtype=np.int16)
    cap_e = np.zeros((S, T))
    SG = np.zeros((S, T), dtype=np.int8)
    SR = np.zeros((S, T, R), dtype=np.int8)
    SI = np.zeros((S, T, N), dtype=np.int8)

    sig = np.sqrt(np.log(1.0 + P.cv ** 2))

    for s in range(S):
        ig, SG[s] = _renewal(rng, T, P.pg * P.rho_scale, *P.dur_g, P.sev_g)
        ir = np.zeros((R, T))
        for r, k in ridx.items():
            ir[k], SR[s, :, k] = _renewal(rng, T, P.pr * P.rho_scale, *P.dur_r, P.sev_r)
        for i, sup in enumerate(suppliers):
            ii, SI[s, :, i] = _renewal(
                rng, T, P.pi_idio * sup.reliability, *P.dur_i, 0.0, P.sev_i
            )
            impact = np.maximum.reduce([ig, ir[ridx[sup.region]], ii])
            cap[s, :, i] = sup.kmax * np.clip(1.0 - impact, 0.0, 1.0)
            # lead time: base + disruption delay + idiosyncratic noise
            lu = float(np.clip(P.lead_unc, 0.0, 1.0))
            mix = np.array([0.90, 0.10, 0.0, 0.0]) * (1 - lu) + \
                np.array([0.10, 0.55, 0.25, 0.10]) * lu
            mix = np.clip(mix, 0, None); mix = mix / mix.sum()
            jitter = rng.choice([-1, 0, 1, 2], size=T, p=mix)
            extra = np.where(impact > 0,
                             rng.choice([0, 1, 2], size=T, p=[0.35, 0.4, 0.25]),
                             rng.choice([0, 1], size=T, p=[0.8, 0.2]))
            extra = np.round(extra * min(P.lead_unc, 1.5)).astype(int)
            lead[s, :, i] = np.clip(sup.lead + jitter + extra, 1, sup.lead + 4)

        # emergency source capacity shrinks in global shocks and with severity
        cap_e[s] = P.cap_e * (1.0 - 0.65 * ig)
        # demand: AR(1) in logs, mean corrected
        z = np.zeros(T)
        e = rng.standard_normal(T)
        for t in range(T):
            z[t] = P.ar * (z[t - 1] if t > 0 else 0.0) + np.sqrt(1 - P.ar ** 2) * e[t]
        dem[s] = P.mu * np.exp(sig * z - 0.5 * sig ** 2)

    return Scenarios(cap=cap, dem=dem, lead=lead, cap_e=cap_e,
                     shock_g=SG, shock_r=SR, shock_i=SI)


def outage_correlation(sc: Scenarios, suppliers: List[Supplier],
                       horizon: int | None = None) -> np.ndarray:
    """Empirical pairwise correlation of supplier-outage indicators."""
    T = sc.cap.shape[1] if horizon is None else horizon
    down = (sc.cap[:, :T, :] < 0.5 * np.array([s.kmax for s in suppliers])).astype(float)
    X = down.reshape(-1, down.shape[2])
    if X.shape[0] < 2:
        return np.eye(X.shape[1])
    C = np.corrcoef(X, rowvar=False)
    return np.nan_to_num(C, nan=0.0)


def effective_sources(weights: np.ndarray, C: np.ndarray) -> float:
    """Effective Source Count: 1 / (w' C w)  with C the outage correlation matrix.

    Reduces to 1/HHI when outages are independent (C = I) and to 1 when outages
    are perfectly correlated.  This is the correlation-adjusted analogue of the
    effective number of suppliers used in the purchasing literature.
    """
    w = np.asarray(weights, dtype=float)
    if w.sum() <= 0:
        return 0.0
    w = w / w.sum()
    return float(1.0 / max(w @ C @ w, 1e-12))
