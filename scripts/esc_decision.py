"""Worked example of the ESC decision rule on UN Comtrade import data.

Uses the 2023 US import portfolio for HS 8542 (integrated circuits) and the
baseline block-equicorrelated correlation structure (rho_same=0.87,
rho_cross=0.36).  Computes:
  * HHI, ESC and the correlation-weighted concentration s' Gamma s;
  * the marginal test s' r < s' Gamma s for a small new source in each region;
  * a hypothetical reallocation of 10 percentage points from Malaysia to a new
    European source, keeping total volume fixed.

Outputs: results/e17_esc_example.csv
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scripts.empirical_esc import esc_block, region_of
RES = os.path.join(ROOT, "results")
RHO_S, RHO_C = 0.87, 0.36


def shares_for(reporter: str, product: str = "8542", year: int = 2023):
    d = pd.read_csv(os.path.join(ROOT, "data", "comtrade_imports.csv"))
    d["value"] = pd.to_numeric(d["value"], errors="coerce")
    d = d.dropna(subset=["value"])
    g = d[(d.reporter == reporter) & (d["product"].astype(str) == product) &
          (d.year == year)].sort_values("value", ascending=False)
    w = g["value"].to_numpy(float)
    w = w / w.sum()
    regs = [region_of(c) for c in g.partner_code]
    return g, w, regs


def main() -> None:
    g, w, regs = shares_for("United States")
    hhi = float((w ** 2).sum())
    esc = esc_block(w, regs, RHO_S, RHO_C)
    s_gamma_s = 1.0 / esc

    region = {}
    for wi, r in zip(w, regs):
        region[r] = region.get(r, 0.0) + wi
    rows = []
    for r, sr in sorted(region.items(), key=lambda x: -x[1]):
        s_r = RHO_S * sr + RHO_C * (1.0 - sr)
        rows.append(dict(item=f"marginal_new_source_{r}", value=round(s_r, 4),
                         pass_test=int(s_r < s_gamma_s)))
    rows.insert(0, dict(item="HHI", value=round(hhi, 4), pass_test=np.nan))
    rows.insert(1, dict(item="ESC", value=round(esc, 3), pass_test=np.nan))
    rows.insert(2, dict(item="s_Gamma_s", value=round(s_gamma_s, 4), pass_test=np.nan))
    for r in ("Southeast Asia", "East Asia", "Europe"):
        rows.append(dict(item=f"region_share_{r}", value=round(region[r], 4),
                         pass_test=np.nan))

    # Hypothetical reallocation: 10 pp from the largest source (Malaysia) to a
    # new source in Europe.
    idx = int(np.argmax(w))
    w2 = w.copy()
    w2[idx] -= 0.10
    w2 = np.append(w2, 0.10)
    regs2 = regs + ["Europe"]
    w2 = w2 / w2.sum()
    rows.append(dict(item="new_source_Europe_shift10pp_from_largest",
                     value=round(esc_block(w2, regs2, RHO_S, RHO_C), 3),
                     pass_test=np.nan))
    rows.append(dict(item="HHI_after_reallocation",
                     value=round(float((w2 ** 2).sum()), 4), pass_test=np.nan))
    rows.append(dict(item="largest_source_share", value=round(float(w[idx]), 4),
                     pass_test=np.nan))

    df = pd.DataFrame(rows)
    os.makedirs(RES, exist_ok=True)
    df.to_csv(os.path.join(RES, "e17_esc_example.csv"), index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
