"""Generate LaTeX tables from results/ so the manuscript cannot drift from the runs."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .config import Params, baseline_suppliers

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
TAB = os.path.join(ROOT, "paper", "tables")
os.makedirs(TAB, exist_ok=True)


def _w(name, body):
    with open(os.path.join(TAB, name), "w") as f:
        f.write(body)
    print("wrote", name)


def tab_calibration():
    sup = baseline_suppliers()
    rows = []
    for s in sup:
        rows.append(f"{s.name} & {s.region} & {s.price:.2f} & {s.kmax/1000:.0f} & {s.lead} & "
                    f"{s.fixed/1000:.0f} & {s.qb/1000:.0f} & {100*s.discount:.0f} \\\\")
    body = ("\\begin{table}[htbp]\\centering\\small\n"
            "\\caption{Baseline supplier set. Prices in USD/unit, capacity and discount break "
            "volume in thousand units/week, fixed qualification cost in thousand USD charged "
            "once over the 26-week horizon. The table shows the price and lead-time ordering: Chinese sources are cheapest and slowest, Western sources dearest and fastest.}\\label{tab:calib}\n"
            "\\begin{tabular}{lccccccc}\\toprule\n"
            "Source & Region & Price & Capacity & Lead & Fixed & $Q^{b}$ & Disc. \\\\\n"
            " & & (USD) & (k/wk) & (wk) & (k USD) & (k/wk) & (\\%) \\\\\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\\end{table}\n")
    _w("tab_calibration.tex", body)


def tab_concentration():
    p = os.path.join(RES, "trade_concentration.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p)
    d = d[(d["product"].astype(str) == "8542") & (d.year == 2023)]
    if d.empty:
        return
    d = d.sort_values("hhi", ascending=False)
    rows = []
    for _, r in d.iterrows():
        rows.append(f"{r.reporter} & {r.total_imports_bn:.1f} & {int(r.n_partners)} & "
                    f"{r.top1_partner} & {100*r.top1:.1f} & {100*r.top3:.1f} & {r.hhi:.3f} & "
                    f"{r.effective_n:.1f} \\\\")
    body = ("\\begin{table}[htbp]\\centering\\small\n"
            "\\caption{Import concentration for HS\\,8542 (integrated circuits), 2023. "
            "$N_{\\text{eff}}=1/\\text{HHI}$ is the effective number of supplying countries. "
            "Eleven reporting economies with complete bilateral records. "
            "Source: UN Comtrade, own calculations. The table shows that HHI and the largest-source share can rank import bases differently.}\\label{tab:conc}\n"
            "\\begin{tabular}{lrrlrrrr}\\toprule\n"
            "Reporter & Imports & Partners & Largest source & Top-1 & Top-3 & HHI & $N_{\\text{eff}}$\\\\\n"
            " & (USD bn) & ($>0.1\\%$) & & (\\%) & (\\%) & & \\\\\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\\end{table}\n")
    _w("tab_concentration.tex", body)


def tab_archetypes():
    p = os.path.join(RES, "e1_archetypes.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p)
    d = d[d.key.astype(str).str.startswith("arch:")]
    d["nm"] = d.key.str.replace("arch:", "", regex=False)
    order = ["CN1", "CN2", "KR", "TW", "DE", "US", "CN1+CN2", "CN1+KR", "CN1+TW",
             "CN1+DE", "CN1+US", "KR+TW", "CN1+KR+TW", "CN1+KR+US", "CN1+KR+TW+US", "ALL"]
    d["o"] = d.nm.apply(lambda x: order.index(x) if x in order else 99)
    d = d.sort_values("o")
    rows = []
    for _, r in d.iterrows():
        rows.append(f"{r.nm.replace('+', '+')} & {int(r.n_active)} & {r.hhi:.3f} & {r.esc:.2f} & "
                    f"{r.B/1000:.0f} & {r.mean_cost/1e6:.2f} & {r.cvar95/1e6:.2f} & "
                    f"{100*r.mean_fill:.2f} & {100*r.stockout_prob:.1f} \\\\")
    body = ("\\begin{table}[htbp]\\centering\\small\n"
            "\\caption{Out-of-sample performance of sourcing archetypes (3{,}000 simulated years). "
            "Costs in USD m over the 26-week horizon; ESC is the effective source count; FREE is "
            "the unconstrained mean-optimal draw at the baseline seed, not a constrained archetype. The table shows that the four-source archetype has the lowest tail among constrained portfolios while full diversification raises expected cost.}\\label{tab:arch}\n"
            "\\begin{tabular}{lrrrrrrrr}\\toprule\n"
            "Portfolio & $n$ & HHI & ESC & Buffer & $E[\\text{cost}]$ & CVaR$_{95}$ & Fill & "
            "Stockout \\\\\n & & & & (k) & (USD m) & (USD m) & (\\%) & prob.(\\%) \\\\\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\\end{table}\n")
    _w("tab_archetypes.tex", body)



def tab_frontier():
    p = os.path.join(RES, "e4_cvar.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p).copy()
    d["lam"] = d.key.str.split(":").str[1].astype(float)
    d = d.sort_values("lam")
    rows = []
    for _, r in d.iterrows():
        rows.append(f"{r.lam:.2f} & {r.support} & {r.hhi:.3f} & {r.esc:.2f} & "
                    f"{r.mean_cost/1e6:.2f} & {r.cvar95/1e6:.2f} & {100*r.mean_fill:.2f} \\\\")
    body = ("\\begin{table}[htbp]\\centering\\small\n"
            "\\caption{Portfolios chosen as the CVaR weight rises. $\\lambda$ is the weight on "
            "CVaR$_{95}$; all figures are out-of-sample. The table shows the sharp knee at $\\lambda=0.2$: a small risk weight buys most of the tail reduction.}\\label{tab:frontier}\n"
            "\\begin{tabular}{rlrrrrr}\\toprule\n"
            "$\\lambda$ & Optimal portfolio & HHI & ESC & $E[\\text{cost}]$ & CVaR$_{95}$ & Fill\\\\\n"
            " & & & & (USD m) & (USD m) & (\\%) \\\\\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\\end{table}\n")
    _w("tab_frontier.tex", body)


def tab_dro():
    p = os.path.join(RES, "e3_dro.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p).copy()
    d["eps"] = d.key.str.split(":").str[1].astype(float)
    d = d.sort_values("eps")
    rows = []
    for _, r in d.iterrows():
        rows.append(f"{r.eps:.2f} & {r.support} & {100*r.share_cn:.0f}/"
                    f"{100*(r.share_ea+r.share_eu+r.share_na):.0f} & {r.esc:.2f} & "
                    f"{r.mean_cost/1e6:.2f} & {r.cvar95/1e6:.2f} \\\\")
    body = ("\\begin{table}[htbp]\\centering\\small\n"
            "\\caption{Ambiguity radius and the optimal portfolio. ``CN/other'' is the share of "
            "contracted volume inside versus outside mainland China. The table shows that support rises with ambiguity and then stabilises at four sources.}\\label{tab:dro}\n"
            "\\begin{tabular}{rlrrrr}\\toprule\n"
            "$\\epsilon$ & Optimal portfolio & CN/other (\\%) & ESC & $E[\\text{cost}]$ & "
            "CVaR$_{95}$\\\\\n & & & & (USD m) & (USD m) \\\\\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\\end{table}\n")
    _w("tab_dro.tex", body)


def tab_metric():
    p = os.path.join(RES, "e11_metric_test.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p).copy()
    d["rho"] = d.key.str.split(":").str[1].astype(float)
    d = d.sort_values("rho")
    rows = []
    for _, r in d.iterrows():
        rows.append(f"{r.rho:g} & {r.corr_CN_EA:.3f} & {r.hhi:.3f} & {r.esc:.2f} & "
                    f"{r.mean_cost/1e6:.2f} & {r.cvar95/1e6:.2f} & {100*r.mean_fill:.1f} \\\\")
    body = ("\\begin{table}[htbp]\\centering\\small\n"
            "\\caption{A fixed portfolio (70\\% CN1, 30\\% KR) under increasing common-cause "
            "risk. The hazard multiple scales the global and regional hazards; weights, and "
            "therefore HHI, are unchanged by construction. $\\rho_{\\text{CN,EA}}$ is estimated "
            "on 4{,}000 paths. The table shows that HHI is constant while ESC and CVaR move together.}\\label{tab:metric}\n"
            "\\begin{tabular}{rrrrrrr}\\toprule\n"
            "Hazard & $\\rho_{\\text{CN,EA}}$ & HHI & ESC & $E[\\text{cost}]$ & "
            "CVaR$_{95}$ & Fill\\\\\n & & & & (USD m) & (USD m) & (\\%) \\\\\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\\end{table}\n")
    _w("tab_metric.tex", body)


def tab_theory():
    p = os.path.join(RES, "e9_theory.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p)
    g = (d.groupby(["u", "v"]).err.max().reset_index()
           .pivot(index="u", columns="v", values="err"))
    cols = " & ".join(f"{c:g}" for c in g.columns)

    def sci(x):
        e = int(np.floor(np.log10(x)))
        m = x / 10 ** e
        return f"${m:.1f}\\times 10^{{{e}}}$"

    rows = []
    for u, r in g.iterrows():
        rows.append(f"{u:g} & " + " & ".join(sci(v) for v in r.values) + " \\\\")
    body = ("\\begin{table}[htbp]\\centering\\small\n"
            "\\caption{Maximum absolute deviation between the closed-form all-failure "
            "probability $u+(1-u)v^{n}$ and 400{,}000-path simulation, by global-shock "
            "probability $u$ (rows) and supplier failure probability $v$ (columns), over "
            "$n=1,\\dots,4$. The table shows that the closed form matches simulation within Monte-Carlo error.}\\label{tab:theory}\n"
            "\\begin{tabular}{l" + "r" * len(g.columns) + "}\\toprule\n"
            f"$u$ & {cols} \\\\\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}\\end{table}\n")
    _w("tab_theory.tex", body)


def tab_levers():
    p = os.path.join(RES, "e5_levers.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p)
    label = {"flex": "Flexibility clause $\\phi$", "ce": "Emergency price multiplier",
             "cape": "Emergency capacity (k units)", "leadunc": "Lead-time dispersion"}
    rows = []
    for fam, lab in label.items():
        sub = d[d.key.str.startswith(fam + ":")]
        if sub.empty:
            continue
        rows.append("\\midrule")
        for _, r in sub.iterrows():
            val = r.key.split(":")[1]
            if fam == "cape":
                val = f"{int(float(val)):,}"
            rows.append(f"\\multicolumn{{1}}{{l}}{{{lab}}} & {val} & {r.support} & {r.esc:.2f} & "
                        f"{r.mean_cost/1e6:.2f} & {r.cvar95/1e6:.2f} & {100*r.mean_fill:.2f} \\\\")
    body = ("\\begin{table}[htbp]\\centering\\small\n"
            "\\caption{Operational levers as substitutes for diversification. All runs use the "
            "same demand and disruption process; only the named parameter changes. The table shows that cheap emergency capacity and flexibility act as substitutes for diversification.}\\label{tab:levers}\n"
            "\\begin{tabular}{llrrrrr}\\toprule\n"
            "Lever & Value & Optimal portfolio & ESC & $E[\\text{cost}]$ & CVaR$_{95}$ & Fill\\\\\n"
            " & & & & (USD m) & (USD m) & (\\%) \\\\\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\\end{table}\n")
    _w("tab_levers.tex", body)


def tab_seeds():
    p = os.path.join(RES, "e12_seeds.csv")
    q = os.path.join(RES, "e14_large_sample.csv")
    if not os.path.exists(p):
        return
    frames = []
    d = pd.read_csv(p)
    d = d[d.key.astype(str).str.startswith("seed:")]
    if not d.empty:
        d = d.copy()
        d["S"] = 40
        frames.append(d)
    if os.path.exists(q):
        e = pd.read_csv(q)
        e = e[e.key.astype(str).str.startswith("S:")].copy()
        if not e.empty:
            e["S"] = e.key.str.extract(r"S:(\d+)").astype(int)
            frames.append(e)
    if not frames:
        return
    d = pd.concat(frames, ignore_index=True)
    rows = []
    for S in sorted(d.S.unique()):
        for lam in (0.0, 0.2):
            sub = d[(d.S == S) & (d.lam == lam)].sort_values("key")
            if sub.empty:
                continue
            rows.append("\\midrule")
            for _, r in sub.iterrows():
                seed = r.key.split("seed:")[1].split("|")[0]
                rows.append(f"{S} & {seed} & {lam:g} & {r.support} & {int(r.n_active)} & "
                            f"{r.esc:.2f} & {r.mean_cost/1e6:.2f} & {r.cvar95/1e6:.2f} \\\\")
    body = ("\\begin{table}[htbp]\\centering\\small\n"
            "\\caption{Seed robustness of the two headline decisions. Only the optimisation "
            "sample (size and draw) changes; every policy is scored on the same 3{,}000-year "
            "out-of-sample sample. The table shows that exposure is stable across seeds even when exact support is not.}\\label{tab:seeds}\n"
            "\\begin{tabular}{rrrlrrrr}\\toprule\n"
            "$S$ & Seed & $\\lambda$ & Portfolio & $n$ & ESC & $E[\\text{cost}]$ & CVaR$_{95}$\\\\\n"
            " & & & & & & (USD m) & (USD m) \\\\\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\\end{table}\n")
    _w("tab_seeds.tex", body)


def tab_wb():
    p = os.path.join(ROOT, "data", "wb_indicators.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p).pivot(index="country", columns="indicator", values="value")
    d = d.sort_values("lpi_overall", ascending=False)
    rows = [f"{c} & {r.get('lpi_overall', float('nan')):.1f} & "
            f"{r.get('lpi_timeliness', float('nan')):.1f} & "
            f"{r.get('trade_pct_gdp', float('nan')):.0f} \\\\" for c, r in d.iterrows()]
    body = ("\\begin{table}[htbp]\\centering\\small\n"
            "\\caption{World Bank Logistics Performance Index (2022 survey, published 2023) and "
            "trade openness (2024, share of GDP) for the supplier economies. The table shows the logistics differences used to calibrate supplier lead times.}\\label{tab:wb}\n"
            "\\begin{tabular}{lrrr}\\toprule\n"
            "Economy & LPI overall & LPI timeliness & Trade (\\% GDP) \\\\\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\\end{table}\n")
    _w("tab_wb.tex", body)


def tab_stability():
    p = os.path.join(RES, "e7_stability.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p)
    rows = []
    for _, r in d.iterrows():
        lab = "Expected-value policy" if r.key == "EV_policy" else f"$S={r.key.split(':')[1]}$"
        rows.append(f"{lab} & {r.support} & {r.hhi:.3f} & {r.mean_cost/1e6:.2f} & "
                    f"{r.cvar95/1e6:.2f} & {100*r.mean_fill:.1f} \\\\")
    body = ("\\begin{table}[htbp]\\centering\\small\n"
            "\\caption{Optimisation sample size and the value of the stochastic solution. All "
            "policies evaluated on the same 3{,}000-year out-of-sample sample. The table shows that small optimisation samples produce unstable portfolio choices.}\\label{tab:stab}\n"
            "\\begin{tabular}{llrrrr}\\toprule\n"
            "Optimisation & Portfolio chosen & HHI & $E[\\text{cost}]$ & CVaR$_{95}$ & Fill \\\\\n"
            "sample & & & (USD m) & (USD m) & (\\%) \\\\\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\\end{table}\n")
    _w("tab_stability.tex", body)


def tab_bootstrap():
    p = os.path.join(RES, "bootstrap_ci.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p)
    order = ["CN1", "CN2", "KR", "TW", "DE", "US", "CN1+CN2", "CN1+KR", "CN1+TW",
             "CN1+DE", "CN1+US", "KR+TW", "CN1+KR+TW", "CN1+KR+US", "CN1+KR+TW+US",
             "ALL", "FREE"]
    d["o"] = d.portfolio.apply(lambda x: order.index(x) if x in order else 99)
    d = d.sort_values("o")
    rows = []
    for _, r in d.iterrows():
        rows.append(f"{r.portfolio.replace('+', '+')} & {int(r.n_active)} & "
                    f"{r.mean_cost:.2f} & {r.mean_ci_lo:.2f}--{r.mean_ci_hi:.2f} & "
                    f"{r.cvar95:.2f} & {r.cvar_ci_lo:.2f}--{r.cvar_ci_hi:.2f} \\\\")
    body = ("\\begin{table}[htbp]\\centering\\small\n"
            "\\caption{Bootstrap 95\\% intervals for the archetype costs of Table 8 of the main paper. "
            "Each interval is the 2.5--97.5 percentile of 5{,}000 bootstrap resamples (seed "
            "20261223) of the common 3{,}000-year evaluation sample; it measures simulation "
            "noise only. Costs in USD m.}\\label{tab:bootstrap}\n"
            "\\begin{tabular}{lrrrrr}\\toprule\n"
            "Portfolio & $n$ & $E[\\text{cost}]$ & 95\\% CI & CVaR$_{95}$ & 95\\% CI \\\\\n"
            " & & (USD m) & (USD m) & (USD m) & (USD m) \\\\\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\\end{table}\n")
    _w("tab_bootstrap.tex", body)


def main():
    for f in (tab_calibration, tab_concentration, tab_archetypes, tab_frontier,
              tab_dro, tab_metric, tab_theory, tab_levers, tab_seeds, tab_wb,
              tab_stability, tab_bootstrap):
        try:
            f()
        except Exception as e:
            print(f.__name__, "failed:", e)


if __name__ == "__main__":
    main()
