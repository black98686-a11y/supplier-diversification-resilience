"""Correlation-adjusted import concentration (ESC) from UN Comtrade data.

Reads data/comtrade_imports.csv and computes, for every reporter x product x
year:
  HHI        = sum_p s_p^2                       (conventional concentration)
  N_eff      = 1 / HHI                           (effective number of countries)
  ESC        = 1 / (w' C w)                      (effective source count)
where C is a block-equicorrelated outage-correlation matrix implied by the
paper's three-level shock process:
    C_pp = 1,  C_pq = rho_same if p,q share a region, else rho_cross.
The baseline (rho_same, rho_cross) = (0.87, 0.36) is the pair of same-region
and cross-region outage correlations produced by the calibrated shock process
(Proposition 3 and Figure 2).  A sensitivity pair (0.60, 0.15) is also stored.

Outputs
  results/trade_esc.csv
  paper/tables/tab_import_esc.tex
  figures/fig9_import_esc.pdf / .png
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
TAB = os.path.join(ROOT, "paper", "tables")
FIG = os.path.join(ROOT, "figures")

# UN M49 codes -> region blocks.  Codes not listed are assigned to "Other";
# they account for under 0.01% of import value in the extract.
REGION_CODES = {
    "East Asia": {156, 392, 410, 490, 344, 446, 496, 408},
    "Southeast Asia": {704, 458, 608, 764, 702, 360, 104, 116, 418, 96},
    "South Asia": {699, 50, 144, 524, 586, 4, 64, 356, 462},
    "Europe": {372, 616, 276, 348, 203, 528, 470, 40, 246, 826, 380, 620, 724,
               56, 300, 579, 752, 642, 703, 807, 705, 100, 208, 757, 442, 112,
               233, 643, 440, 191, 804, 428, 352, 196, 20, 234, 292, 304, 438,
               674, 70, 492, 498, 499, 578, 688, 744, 744},
    "North America": {842, 124, 484},
    "Latin America": {188, 170, 76, 604, 218, 32, 68, 152, 214, 222, 320, 340,
                      558, 591, 600, 858, 862, 328, 192, 332, 28, 44, 52, 84,
                      212, 308, 388, 659, 662, 670, 780, 238},
    "Middle East & West Asia": {376, 784, 792, 512, 634, 364, 368, 400, 414,
                                422, 682, 275, 760, 887, 48, 398, 417, 762,
                                795, 860, 31, 51, 268},
    "Africa": {504, 404, 710, 466, 12, 24, 72, 108, 120, 132, 140, 148, 174,
               178, 180, 204, 226, 231, 232, 262, 266, 270, 288, 324, 384,
               426, 430, 434, 450, 454, 478, 480, 508, 516, 562, 566, 624,
               646, 654, 686, 690, 694, 706, 716, 728, 729, 732, 748, 768,
               788, 800, 818, 834, 854, 894, 175, 638},
    "Oceania": {36, 554, 598, 90, 242, 548, 540, 583, 584, 585, 296, 798,
                776, 882, 570, 184, 258},
}
CODE_TO_REGION = {c: r for r, codes in REGION_CODES.items() for c in codes}


def region_of(code: int) -> str:
    return CODE_TO_REGION.get(int(code), "Other")


def esc_block(w: np.ndarray, regs: list[str], rho_same: float, rho_cross: float) -> float:
    """ESC for a block-equicorrelated correlation matrix (closed form)."""
    w = np.asarray(w, float)
    w = w / w.sum()
    hhi = float((w ** 2).sum())
    shares = {}
    for wi, r in zip(w, regs):
        shares[r] = shares.get(r, 0.0) + wi
    hhi_region = float(sum(v ** 2 for v in shares.values()))
    conj = rho_cross + (rho_same - rho_cross) * hhi_region + (1 - rho_same) * hhi
    return float(1.0 / max(conj, 1e-12))


def compute() -> pd.DataFrame:
    d = pd.read_csv(os.path.join(ROOT, "data", "comtrade_imports.csv"))
    d["value"] = pd.to_numeric(d["value"], errors="coerce")
    d = d.dropna(subset=["value"])
    rows = []
    for (rep, prod, year), g in d.groupby(["reporter", "product", "year"]):
        g = g.sort_values("value", ascending=False)
        w = g["value"].to_numpy(float)
        w = w / w.sum()
        regs = [region_of(c) for c in g["partner_code"]]
        top_reg = {}
        for wi, r in zip(w, regs):
            top_reg[r] = top_reg.get(r, 0.0) + wi
        best_reg = max(top_reg, key=top_reg.get)
        hhi = float((w ** 2).sum())
        rows.append(dict(
            reporter=rep, product=prod, year=int(year),
            total_imports_bn=round(g["value"].sum() / 1e9, 3),
            n_partners=int((w > 0.001).sum()),
            hhi=round(hhi, 4),
            n_eff=round(1.0 / hhi, 2),
            top_region=best_reg,
            top_region_share=round(top_reg[best_reg], 3),
            esc_base=round(esc_block(w, regs, 0.87, 0.36), 2),
            esc_low=round(esc_block(w, regs, 0.60, 0.15), 2),
            esc_indep=round(1.0 / hhi, 2),
            region_shares="; ".join(f"{k} {100*v:.1f}%" for k, v in
                                    sorted(top_reg.items(), key=lambda x: -x[1])[:4]),
        ))
    return pd.DataFrame(rows)


def write_table(df: pd.DataFrame) -> None:
    d = df[(df["product"].astype(str) == "8542") & (df["year"] == 2023)].copy()
    d = d.sort_values("hhi", ascending=False)
    rows = []
    for _, r in d.iterrows():
        rows.append(f"{r.reporter} & {r.total_imports_bn:.1f} & {r.n_partners} & "
                    f"{r.top_region} ({100*r.top_region_share:.0f}\\%) & "
                    f"{r.hhi:.3f} & {r.n_eff:.1f} & {r.esc_base:.2f} \\\\")
    body = ("\\begin{table}[t]\\centering\\small\n"
            "\\caption{Import concentration and correlation-adjusted effective source count, "
            "HS\\,8542 (integrated circuits), 2023. $N_{\\text{eff}}=1/\\text{HHI}$; ESC uses "
            "the block-equicorrelated correlation matrix implied by the calibrated shock "
            "process ($\\rho_{\\text{same}}=0.87$, $\\rho_{\\text{cross}}=0.36$) and partner "
            "regions. Source: UN Comtrade, own calculations. The table shows that correlation "
            "adjustment compresses ESC and can reorder countries relative to HHI.}\\label{tab:importesc}\n"
            "\\begin{tabular}{lrrlrrr}\\toprule\n"
            "Reporter & Imports & Partners & Largest region & HHI & $N_{\\text{eff}}$ & ESC \\\\\n"
            " & (USD bn) & ($>0.1\\%$) & (share) & & & \\\\ \\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\\end{table}\n")
    os.makedirs(TAB, exist_ok=True)
    with open(os.path.join(TAB, "tab_import_esc.tex"), "w") as f:
        f.write(body)
    print("wrote tab_import_esc.tex")


def write_figure(df: pd.DataFrame) -> None:
    d = df[(df["product"].astype(str) == "8542") & (df["year"] == 2023)].copy()
    d = d.sort_values("hhi")
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.barh(y + 0.18, d.n_eff, height=0.34, color="#c1663a", label="$1/\\mathrm{HHI}$ (count-based)")
    ax.barh(y - 0.18, d.esc_base, height=0.34, color="#1f3b57", label="ESC (correlation-adjusted)")
    ax.set_yticks(y); ax.set_yticklabels(d.reporter, fontsize=8)
    ax.set_xlabel("effective number of independent sources, HS 8542 (2023)")
    ax.set_title("Correlation adjustment compresses and reorders import exposure", loc="left")
    for i, (_, r) in enumerate(d.iterrows()):
        ax.text(max(r.n_eff, r.esc_base) + 0.15, i, f"HHI {r.hhi:.2f}", va="center", fontsize=6.5, color="0.35")
    ax.set_xlim(0, max(d.n_eff.max(), d.esc_base.max()) + 2.0)
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"fig9_import_esc.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("wrote fig9_import_esc")


def main() -> None:
    os.makedirs(RES, exist_ok=True)
    df = compute()
    df.to_csv(os.path.join(RES, "trade_esc.csv"), index=False)
    write_table(df)
    write_figure(df)
    print(df[df["product"].astype(str) == "8542"].to_string(index=False))


if __name__ == "__main__":
    main()
