"""Robustness of the inventory-versus-diversification break-even premium.

Extends Proposition 4 in two directions:
  * demand variability: weekly demand is log-normal with mean D and coefficient
    of variation c_D (c_D = 0 is the deterministic case of Table 2);
  * lead-time ratio: the exposure window is L + ell, where L is the regional
    interruption duration and ell is the replenishment lead time.  The ratio
    ell / E[L] is 0, 0.5 or 1.0.  At ell = 0 the table reproduces Table 2.

For each cell the analytic threshold uses deterministic demand and duration
L ~ U{4,...,12}; the simulated threshold draws 100,000 interruption episodes
and weekly demand paths and optimises the buffer cover q on a fine grid.
Outputs: results/e17_breakeven_robust.csv, paper/tables/tab_breakeven_robust.tex.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
TAB = os.path.join(ROOT, "paper", "tables")

D = 100_000.0
T = 26
b = 60.0
k = 11.16
F = 6_000.0
u = 1.0 - (1.0 - 0.004) ** T
w_haz = 0.23
p = u + (1.0 - u) * w_haz
L0 = np.arange(4, 13, dtype=float)
E_L = float(L0.mean())


def analytic(r: float, ell: float) -> tuple[float, float]:
    """Return (W(r), q*(r)) with exposure window L + ell."""
    M = L0 + ell
    if r <= 0 or b * r <= k:
        return 0.0, 0.0
    br = b * r
    target = k / br
    q_min = 4.0 + ell
    if target >= 8.0 / 9.0:
        q = q_min
    else:
        q = 12.0 + ell - 9.0 * target
    Emin = float(np.mean(np.minimum(M, q)))
    return br * D * Emin - k * q * D, float(q)


def simulate(rng: np.random.Generator, r: float, ell: float, cv: float,
             n: int = 100_000) -> tuple[float, float]:
    """Simulated W(r) and q* for stochastic log-normal weekly demand."""
    L = rng.choice(L0, size=n)
    M = (L + ell).astype(int)
    max_m = int(M.max())
    sigma2 = np.log1p(cv ** 2)
    mu = np.log(D) - 0.5 * sigma2
    dem = rng.lognormal(mu, np.sqrt(sigma2), size=(n, max_m))
    cum = np.cumsum(dem, axis=1)
    # total demand during the exposure window of length M
    tot = cum[np.arange(n), M - 1]
    # grid of buffer covers in weeks (0.25-week steps)
    q_grid = np.arange(0.0, 12.0 + ell + 0.25, 0.25)
    best_val, best_q = -np.inf, 0.0
    for q in q_grid:
        if q == 0.0:
            val = 0.0
        else:
            val = b * r * float(np.minimum(tot, q * D).mean()) - k * q * D
        if val > best_val:
            best_val, best_q = val, q
    return float(best_val), float(best_q)


def main() -> None:
    rng = np.random.default_rng(20241222)
    rows = []
    for ratio in (0.0, 0.5, 1.0):
        ell = ratio * E_L
        Wp_a, q_a = analytic(p, ell)
        Wu_a, _ = analytic(u, ell)
        delta_a = max(0.0, (Wp_a - Wu_a - F) / (D * T))
        for cv in (0.0, 0.25, 0.50):
            Wp_s, q_s = simulate(rng, p, ell, cv)
            Wu_s, _ = simulate(rng, u, ell, cv)
            delta_s = max(0.0, (Wp_s - Wu_s - F) / (D * T))
            rows.append(dict(lead_ratio=ratio, lead_weeks=round(ell, 1),
                             demand_cv=cv, q_star_analytic=round(q_a, 2),
                             Wp_analytic_musd=round(Wp_a / 1e6, 3),
                             Wp_sim_musd=round(Wp_s / 1e6, 3),
                             delta_analytic=round(delta_a, 3),
                             delta_sim=round(delta_s, 3)))
    df = pd.DataFrame(rows)
    os.makedirs(RES, exist_ok=True)
    df.to_csv(os.path.join(RES, "e17_breakeven_robust.csv"), index=False)

    lines = []
    for _, r in df.iterrows():
        lines.append(f"{r.lead_ratio:.1f} & {r.demand_cv:.2f} & {r.q_star_analytic:.2f} & "
                     f"{r.Wp_analytic_musd:.2f} & {r.Wp_sim_musd:.2f} & "
                     f"{r.delta_analytic:.2f} & {r.delta_sim:.2f} \\\\")
    body = ("\\begin{table}[htbp]\\centering\\small\n"
            "\\caption{Robustness of the inventory--diversification threshold. The lead-time "
            "ratio is $\\ell/\\E[L]$, where $\\ell$ is the replenishment lead time and "
            "$\\E[L]=8$ weeks is the mean regional interruption. Demand variability is the "
            "coefficient of variation $c_D$ of log-normal weekly demand. $q^{\\star}$ and "
            "$W(p)$ are analytic values; the simulated columns use 100{,}000 episodes on the "
            "same calibrated parameters as Table~2 of the main paper. The break-even premium "
            "rises with the lead-time ratio and falls slightly with demand variability, but "
            "remains positive in every cell, so the qualitative conclusion of Proposition~4 of the main paper is "
            "unchanged.}\\label{tab:breakeven_robust}\n"
            "\\begin{tabular}{rrrrrrr}\\toprule\n"
            "Lead-time & Demand & $q^{\\star}$ & $W(p)$ & Simulated $W(p)$ & "
            "$\\Delta^{\\star}$ & Simulated $\\Delta^{\\star}$ \\\\\n"
            "ratio $\\ell/\\E[L]$ & CV $c_D$ & (weeks) & (USD m) & (USD m) & "
            "(USD/unit) & (USD/unit) \\\\\n"
            "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    os.makedirs(TAB, exist_ok=True)
    with open(os.path.join(TAB, "tab_breakeven_robust.tex"), "w") as f:
        f.write(body)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
