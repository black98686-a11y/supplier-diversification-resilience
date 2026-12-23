"""Out-of-sample Monte-Carlo evaluation of a first-stage sourcing policy.

The optimiser decides (alpha, w, B, R).  The weekly decision rule that is
simulated is the stationary policy those parameters imply:

  1. draw the committed volume y_i = min(w_i, available capacity_i)
  2. top up to the contractual volume at the spot premium if capacity allows
  3. buy from the emergency source, up to R and up to its realised capacity
  4. serve demand from on-hand inventory; unmet demand is lost

Step 2-4 are myopic, which makes the simulated performance *conservative*
relative to the scenario-foresighted recourse of the optimisation model.
All reported service levels and costs are from this simulator, never from the
optimiser's own objective value.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from .config import Params, Supplier
from .disruption import Scenarios


@dataclass
class Metrics:
    cost: np.ndarray          # per-path total cost
    fill: np.ndarray          # per-path fill rate
    cvar: float
    mean_cost: float
    std_cost: float
    mean_fill: float
    p5_fill: float
    stockout_path: np.ndarray
    worst_week_short: np.ndarray
    ttr: np.ndarray           # weeks to restore service after a shock
    ttsp: np.ndarray          # time-to-survive after loss of the largest source

    def summary(self) -> Dict[str, float]:
        return dict(mean_cost=float(self.mean_cost), cvar95=float(self.cvar),
                    sd_cost=float(self.std_cost), mean_fill=float(self.mean_fill),
                    p5_fill=float(self.p5_fill),
                    stockout_prob=float(self.stockout_path.mean()),
                    mean_ttr=float(np.nanmean(self.ttr)) if np.isfinite(self.ttr).any() else float("nan"),
                    mean_ttsp=float(np.nanmean(self.ttsp)) if np.isfinite(self.ttsp).any() else float("nan"))


def _cvar(c: np.ndarray, alpha: float) -> float:
    c = np.sort(c)
    k = max(1, int(np.ceil((1 - alpha) * len(c))))
    return float(c[-k:].mean())


def evaluate(suppliers: List[Supplier], P: Params, sc: Scenarios,
             w: np.ndarray, B: float, R: float,
             alpha: np.ndarray | None = None) -> Metrics:
    S, T, N = sc.cap.shape
    alpha = (w > 1e-6).astype(int) if alpha is None else alpha
    price = np.array([s.price for s in suppliers])
    qb = np.array([s.qb for s in suppliers])
    c_lo = price * (1 - np.array([s.discount for s in suppliers]))
    cbar = float(price.mean())
    c_spot = price * P.spot_premium
    c_e = P.c_e_mult * cbar
    cB = P.cB_mult * cbar * T / 52.0

    w1 = np.minimum(w, qb)
    w2 = np.maximum(w - qb, 0.0)
    # first-stage cost
    fs = float(T * (price @ w1 + c_lo @ w2) + np.array([s.fixed for s in suppliers]) @ alpha
               + (cbar + cB) * B + P.cR * R)

    inv = np.full(S, float(B))
    # pre-horizon pipeline: committed volume ordered before week 0
    pipe = [np.full(S, float(w[i])) for i in range(N)]
    pipe_age = [0 for _ in range(N)]
    total = np.zeros(S)
    served_tot = np.zeros(S)
    dem_tot = np.zeros(S)
    short_tot = np.zeros(S)
    worst = np.zeros(S)
    ttr = np.full(S, np.nan)
    in_shock = np.zeros(S, dtype=bool)
    shock_start = np.zeros(S)

    # releases: orders placed now arrive after the realised lead time
    queue: List[List[tuple]] = [[[] for _ in range(T)] for _ in range(N)]

    for t in range(T):
        arrivals = np.zeros(S)
        for i in range(N):
            # pipeline contribution (only during the first `lead` weeks)
            if t < suppliers[i].lead:
                arrivals += pipe[i]
            if queue[i][t]:
                arrivals += np.sum(queue[i][t], axis=0)
        cap = sc.cap[:, t, :]
        y = np.minimum(w[None, :], cap)
        e = np.minimum(np.minimum(P.flex * w[None, :], cap - y), np.maximum(w[None, :] - y, 0.0)
                       + P.flex * w[None, :])
        total += (c_spot[None, :] * e).sum(axis=1)
        # schedule arrivals
        for i in range(N):
            lead = sc.lead[:, t, i]
            for k in np.unique(lead):
                a = t + int(k)
                if a < T:
                    mask = lead == k
                    queue[i][a].append(np.where(mask, y[:, i] + e[:, i], 0.0))

        dem = sc.dem[:, t]
        avail = inv + arrivals
        short_before = np.maximum(dem - avail, 0.0)
        z = np.minimum.reduce([np.full(S, R), sc.cap_e[:, t], short_before])
        avail = avail + z
        served = np.minimum(avail, dem)
        lost = dem - served
        inv = avail - served

        total += c_e * z + P.h * inv + P.b * lost
        served_tot += served
        dem_tot += dem
        short_tot += lost
        worst = np.maximum(worst, lost / np.maximum(dem, 1e-9))

        # recovery: episode starts when the largest committed source is impaired
        impaired = (cap[:, int(np.argmax(w))] < 0.5 * max(w[int(np.argmax(w))], 1e-9)) \
            if w.sum() > 0 else np.zeros(S, dtype=bool)
        new = impaired & ~in_shock
        shock_start = np.where(new, t, shock_start)
        ratio = served / np.maximum(dem, 1e-9)
        recovered = in_shock & (ratio >= 0.95)
        ttr = np.where(recovered & np.isnan(ttr), t - shock_start, ttr)
        in_shock = impaired

    total = total + fs
    fill = served_tot / np.maximum(dem_tot, 1e-9)
    # time-to-survive: weeks of demand cover if the largest committed source is lost
    k = int(np.argmax(w)) if w.sum() > 0 else 0
    cover = (B + float(w.sum() - w[k])) / max(P.mu, 1e-9)
    return Metrics(cost=total, fill=fill, cvar=_cvar(total, P.alpha_cvar),
                   mean_cost=float(total.mean()), std_cost=float(total.std()),
                   mean_fill=float(fill.mean()), p5_fill=float(np.percentile(fill, 5)),
                   stockout_path=(short_tot > 1e-6), worst_week_short=worst,
                   ttr=ttr, ttsp=np.full(S, cover))


def resilience_curve(suppliers: List[Supplier], sc: Scenarios, w: np.ndarray,
                     B: float, P: Params, align: str = "onset",
                     horizon: int = 10) -> tuple[np.ndarray, int]:
    """Mean service ratio by week, either on the calendar or around shocks.

    Uses the same pre-horizon pipeline as :func:`evaluate`: orders for the
    committed volume placed before week 0 arrive during the first ``lead``
    weeks, so the path is not distorted by an empty order book at t=0.

    With ``align='onset'`` the ratio is aligned at the first week in which an
    engaged supplier becomes impaired and averaged over all such episodes, so
    the profile shows the response to a shock rather than the average over
    mostly undisturbed weeks.  Returns the curve and the number of episodes.
    """
    S, T, N = sc.cap.shape
    inv = np.full(S, float(B))
    queue = [[[] for _ in range(T)] for _ in range(N)]
    pipe = [np.full(S, float(w[i])) for i in range(N)]
    out = np.zeros(T)
    ratio = np.zeros((S, T))
    for t in range(T):
        arrivals = np.zeros(S)
        for i in range(N):
            if t < suppliers[i].lead:
                arrivals += pipe[i]
            if queue[i][t]:
                arrivals += np.sum(queue[i][t], axis=0)
        cap = sc.cap[:, t, :]
        y = np.minimum(w[None, :], cap)
        for i in range(N):
            for k in np.unique(sc.lead[:, t, i]):
                a = t + int(k)
                if a < T:
                    queue[i][a].append(np.where(sc.lead[:, t, i] == k, y[:, i], 0.0))
        dem = sc.dem[:, t]
        avail = inv + arrivals
        served = np.minimum(avail, dem)
        inv = avail - served
        ratio[:, t] = served / np.maximum(dem, 1e-9)
        out[t] = float(np.mean(ratio[:, t]))
    if align != "onset":
        return out, S
    engaged = np.flatnonzero(w > 1e-6)
    kmax = np.array([s.kmax for s in suppliers])
    down = sc.cap < 0.5 * kmax[None, None, :]
    anydown = down[:, :, engaged].any(axis=2)
    onset = anydown & ~np.concatenate(
        [np.zeros((S, 1), dtype=bool), anydown[:, :-1]], axis=1)
    acc = np.zeros(horizon)
    cnt = np.zeros(horizon)
    for s, t in zip(*np.nonzero(onset)):
        if t + horizon <= T:
            acc += ratio[s, t:t + horizon]
            cnt += 1
    curve = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    return curve, int(onset.sum())
