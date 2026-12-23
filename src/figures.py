"""All paper figures.  Run after src.experiments (missing inputs are skipped)."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import Params, baseline_suppliers, with_rho
from .disruption import effective_sources, generate, outage_correlation

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
    "axes.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
})
C1, C2, C3, C4 = "#1f3b57", "#c1663a", "#4b8b6b", "#8a6f9e"


def _save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", name)


def _read(name):
    p = os.path.join(RES, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def fig1_concentration():
    df = _read("trade_concentration.csv")
    if df is None:
        return
    d = df[(df["product"].astype(str) == "8542") & (df.year == 2023)].sort_values("hhi")
    if d.empty:
        d = df[df.year == 2023].sort_values("hhi")
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    y = np.arange(len(d))
    ax.barh(y, d.hhi, color=C1, height=0.62)
    ax.barh(y, d.top1, color=C2, height=0.28, alpha=0.85)
    ax.set_yticks(y); ax.set_yticklabels(d.reporter, fontsize=8)
    ax.axvline(0.25, ls="--", lw=1, color="grey")
    ax.set_xlabel("Import concentration, HS 8542 (2023)")
    for i, (_, r) in enumerate(d.iterrows()):
        ax.text(0.64, i, f"{r.hhi:.2f}  (N$_{{eff}}$={r.effective_n:.1f})",
                va="center", fontsize=7, color=C1)
    ax.set_xlim(0, 0.95)
    ax.set_title("Headline concentration understates exposure: shares are spread,\n"
                 "but the top sources cluster in one region", loc="left")
    _save(fig, "fig1_concentration")


def fig2_correlation():
    sup = baseline_suppliers()
    # correlation is a property of the environment: estimate it on a large
    # independent sample so the heatmap is not sampling noise
    P = Params(S=4000)
    sc = generate(sup, P, S=4000, seed=P.seed + 7919)
    C = outage_correlation(sc, sup)
    names = [s.name for s in sup]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.05, 1]})
    ax = axes[0]
    im = ax.imshow(C, cmap="YlOrRd", vmin=0, vmax=1)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=7)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if C[i, j] > 0.6 else "black")
    ax.set_title("Outage correlation of the six sources", loc="left")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    # effective sources vs number of suppliers, same-region first
    ax = axes[1]
    orders = {"cheapest-first (CN1,CN2,KR,TW,DE,US)": [0, 1, 2, 3, 4, 5],
              "region-spread first (CN1,KR,DE,US,CN2,TW)": [0, 2, 4, 5, 1, 3]}
    for (lab, order), col in zip(orders.items(), (C2, C1)):
        xs, ys = [], []
        for k in range(1, 7):
            idx = order[:k]
            w = np.zeros(6); w[idx] = 1.0 / k
            xs.append(k); ys.append(effective_sources(w, C))
        ax.plot(xs, ys, "o-", color=col, label=lab, lw=1.4, ms=4)
    ax.plot([1, 6], [1, 6], ls=":", color="grey", lw=1, label="independent sources")
    ax.set_xlabel("number of engaged suppliers")
    ax.set_ylabel("effective source count")
    ax.set_title("Nominal count vs effective count", loc="left")
    ax.legend(fontsize=6.5, loc="upper left")
    _save(fig, "fig2_correlation")


def fig3_frontier():
    a = _read("e1_archetypes.csv")
    c = _read("e4_cvar.csv")
    if a is None:
        return
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.scatter(a.mean_cost / 1e6, a.cvar95 / 1e6, s=22, color=C1, label="portfolio archetypes")
    show = {"CN1": (6, 1), "CN2": (6, 1), "KR+TW": (6, 1), "ALL": (-16, 6)}
    for _, r in a.iterrows():
        nm = str(r.support)
        if nm in show:
            ax.annotate(nm, (r.mean_cost / 1e6, r.cvar95 / 1e6), fontsize=6.5,
                        xytext=show[nm], textcoords="offset points", color="0.3")
    if c is not None:
        c = c.sort_values("mean_cost")
        ax.plot(c.mean_cost / 1e6, c.cvar95 / 1e6, "s-", color=C2, ms=4, lw=1.3,
                label="optimised portfolios")

    ax.set_xlabel("expected total cost (USD m, out-of-sample)")
    ax.set_ylabel("CVaR$_{95}$ of total cost (USD m)")
    ax.set_title("Cost-risk map: the cheapest portfolio and the optimised sequence", loc="left")
    ax.legend(fontsize=7)
    _save(fig, "fig3_frontier")


def fig4_map():
    d = _read("e2b_map_tail.csv")
    if d is None:
        d = _read("e2_rho_cost.csv")
    if d is None:
        return
    d = d.copy()
    d["rho"] = d.key.str.extract(r"rho:([\d.]+)").astype(float)
    d["f"] = d.key.str.extract(r"f:([\d.]+)").astype(float)
    rhos, fs = sorted(d.rho.unique()), sorted(d.f.unique())
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), constrained_layout=True)
    styles = ["o-", "s--", "^-.", "D:", "v-"]
    for k, f in enumerate(fs):
        g = d[d.f == f].sort_values("rho")
        axes[0].plot(g.rho, g.n_active, styles[k % 5], ms=4, lw=1.2,
                     color=plt.cm.Blues(0.35 + 0.15 * k), label=f"$\\times${f:g}")
        axes[1].plot(g.rho, g.cvar95 / 1e6, styles[k % 5], ms=4, lw=1.2,
                     color=plt.cm.Oranges(0.35 + 0.15 * k), label=f"$\\times${f:g}")
    axes[0].set_yticks(list(range(1, int(d.n_active.max()) + 1)))
    axes[0].set_xticks(rhos)
    axes[0].set_ylabel("optimal number of suppliers")
    axes[1].set_ylabel("CVaR$_{95}$ (USD m)")
    for ax in axes:
        ax.set_xlabel("common-cause hazard (multiple of baseline)")
    axes[0].set_title("Portfolio response", loc="left")
    axes[1].set_title("Realised tail risk", loc="left")
    axes[0].legend(fontsize=6.5, title="fixed cost", title_fontsize=6.5, ncol=2)
    _save(fig, "fig4_map")


def fig5_dro():
    d = _read("e3_dro.csv")
    if d is None:
        return
    d = d.copy()
    d["eps"] = d.key.str.split(":").str[1].astype(float)
    d = d.sort_values("eps")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)
    ax = axes[0]
    cols = ["share_cn", "share_ea", "share_eu", "share_na"]
    labs = ["China", "East Asia ex-CN", "Europe", "North America"]
    bottom = np.zeros(len(d))
    for c, l, col in zip(cols, labs, (C1, C2, C3, C4)):
        ax.bar(range(len(d)), d[c], bottom=bottom, label=l, color=col, width=0.62)
        bottom += d[c].values
    ax.set_xticks(range(len(d))); ax.set_xticklabels([f"{x:g}" for x in d.eps])
    ax.set_xlabel("ambiguity radius $\\epsilon$"); ax.set_ylabel("share of contracted volume")
    ax.set_title("Volume shifts under ambiguity", loc="left")
    ax = axes[1]
    ax.plot(d.eps, d.cvar95 / 1e6, "o-", color=C2, label="CVaR$_{95}$")
    ax.plot(d.eps, d.mean_cost / 1e6, "s-", color=C1, label="expected cost")
    ax.set_xlabel("ambiguity radius $\\epsilon$"); ax.set_ylabel("USD m")
    ax.set_title("Cost of robustness", loc="left"); ax.legend(fontsize=7)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, fontsize=7)
    _save(fig, "fig5_dro")


def fig6_recovery():
    d = _read("e8_recovery.csv")
    if d is None:
        return
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    for i, (nm, g) in enumerate(d.groupby("portfolio")):
        ax.plot(g.week, g.service, lw=1.4, label=nm, color=[C1, C2, C3, C4, "#777"][i % 5])
    ax.set_xlabel("weeks since an engaged supplier was first impaired")
    ax.set_ylabel("mean service ratio")
    ax.set_ylim(0, 1.01)
    ax.set_title("Service after a shock, by portfolio", loc="left")
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    _save(fig, "fig6_recovery")


def fig7_theory():
    d = _read("e9_theory.csv")
    p = _read("e9_premium.csv")
    if d is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    ax = axes[0]
    # closed form for the second source, equation (4): bD(1-u)v(1-v), bD = 1
    vv = np.linspace(0.0, 0.9, 181)
    for u, col in zip((0.0, 0.1, 0.3), (C1, C2, C3)):
        ax.plot(vv, (1 - u) * vv * (1 - vv), "-", color=col, lw=1.4, label=f"u={u:g}")
    ax.axvline(0.5, ls=":", color="grey", lw=1)
    ax.text(0.51, 0.01, "$v^\\star=1/2$", fontsize=6.5, color="0.35")
    ax.set_xlabel("supplier failure probability $v$")
    ax.set_ylabel("value of the second source (per period)")
    ax.set_title("Premium is hump-shaped in $v$", loc="left")
    ax.legend(fontsize=6.5, loc="upper right")
    ax = axes[1]
    if p is not None:
        # one global hazard for readability; the full e9 grid is in the CSV
        p = p[np.isclose(p.u, 0.05)]
        for w, col in zip(sorted(p.w.unique()), (C1, C2, C3, C4)):
            g = p[p.w == w].sort_values("v")
            ax.plot(g.v, 100 * g.premium, "o-", ms=3.5, color=col, lw=1.2,
                    label=f"regional hazard w={w:g}")
        ax.set_xlabel("idiosyncratic failure probability $v$")
        ax.set_ylabel("cross-region premium (% of demand)")
        ax.set_title("Value of a regional boundary ($u=0.05$)", loc="left")
        ax.legend(fontsize=6.5)
    _save(fig, "fig7_theory")


def fig8_esc():
    d = _read("e11_metric_test.csv")
    if d is None:
        return
    d = d.copy()
    d["rho"] = d.key.str.split(":").str[1].astype(float)
    d = d.sort_values("rho")
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    ax.plot(d.rho, d.cvar95 / 1e6, "o-", color=C2, label="CVaR$_{95}$ (USD m)")
    ax.set_xlabel("correlation strength (multiple of baseline hazards)")
    ax.set_ylabel("CVaR$_{95}$ (USD m)", color=C2)
    ax2 = ax.twinx()
    ax2.plot(d.rho, d.esc, "s--", color=C1, label="effective source count")
    ax2.set_ylabel("effective source count", color=C1)
    ax2.spines["right"].set_visible(True)
    ax.set_title("Same portfolio, same HHI (0.58), rising tail risk", loc="left")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper center",
              bbox_to_anchor=(0.5, -0.22), ncol=2)
    _save(fig, "fig8_esc")


def main():
    for f in (fig1_concentration, fig2_correlation, fig3_frontier, fig4_map,
              fig5_dro, fig6_recovery, fig7_theory, fig8_esc):
        try:
            f()
        except Exception as e:  # keep going: a missing input should not stop the rest
            print(f"{f.__name__} failed: {e}")


if __name__ == "__main__":
    main()
