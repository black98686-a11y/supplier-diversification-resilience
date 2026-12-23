"""Empirical layer: supplier concentration from UN Comtrade + World Bank indicators.

Pulls (and caches) public UN Comtrade preview data for two strategic inputs
(HS 8542 electronic integrated circuits; HS 8507 electric accumulators) and
World Bank indicators (LPI overall and timeliness, WGI political stability and
government effectiveness).  Produces

    results/trade_concentration.csv   shares, HHI, top-3 share, effective N
    data/wb_indicators.csv            logistics/governance covariates

The cached raw JSON is kept so that the numbers in the paper can be re-derived
offline (data/comtrade_cache/*.json).
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "data", "comtrade_cache")
os.makedirs(CACHE, exist_ok=True)

PARTNERS = {
    0: "World", 156: "China", 158: "Taiwan", 344: "Hong Kong SAR", 446: "Macao SAR",
    392: "Japan", 410: "Korea", 704: "Viet Nam", 458: "Malaysia", 608: "Philippines",
    702: "Singapore", 764: "Thailand", 356: "India", 842: "United States",
    124: "Canada", 484: "Mexico", 76: "Brazil", 32: "Argentina", 276: "Germany",
    250: "France", 826: "United Kingdom", 372: "Ireland", 40: "Austria", 380: "Italy",
    724: "Spain", 528: "Netherlands", 56: "Belgium", 756: "Switzerland",
    616: "Poland", 203: "Czechia", 348: "Hungary", 36: "Australia", 682: "Saudi Arabia",
    784: "UAE", 376: "Israel", 792: "Turkey", 490: "Other Asia, nes (incl. Taiwan)",
    699: "India", 705: "Slovenia", 7050: "", 620: "Portugal", 300: "Greece",
    246: "Finland", 752: "Sweden", 578: "Norway", 208: "Denmark", 643: "Russia",
    804: "Ukraine", 5280: "", 191: "Croatia", 703: "Slovakia", 100: "Bulgaria",
}

REPORTERS = {
    842: "United States", 276: "Germany", 156: "China", 410: "Korea",
    392: "Japan", 528: "Netherlands", 484: "Mexico", 699: "India",
    76: "Brazil", 704: "Viet Nam", 250: "France", 826: "United Kingdom",
}

PRODUCTS = {8542: "Integrated circuits (HS 8542)", 8507: "Electric accumulators (HS 8507)"}
YEARS = [2022, 2023]


def _get(url: str, tries: int = 3) -> dict | None:
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-script/1.0"})
            with urllib.request.urlopen(req, timeout=45) as r:
                return json.loads(r.read().decode())
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as e:
            print(f"  retry {k+1}/{tries}: {e}")
            time.sleep(2 + 3 * k)
    return None


def fetch_comtrade() -> pd.DataFrame:
    rows = []
    for rep, repname in REPORTERS.items():
        for cmd, pname in PRODUCTS.items():
            for yr in YEARS:
                fn = os.path.join(CACHE, f"{rep}_{cmd}_{yr}.json")
                if os.path.exists(fn):
                    with open(fn) as f:
                        js = json.load(f)
                else:
                    url = ("https://comtradeapi.un.org/public/v1/preview/C/A/HS"
                           f"?reporterCode={rep}&period={yr}&cmdCode={cmd}&flowCode=M")
                    print(f"fetch {repname} {cmd} {yr}")
                    js = _get(url)
                    time.sleep(1.0)
                    if js is None:
                        continue
                    with open(fn, "w") as f:
                        json.dump(js, f)
                for rec in js.get("data", []):
                    if rec.get("partnerCode") in (0, None):
                        continue
                    if rec.get("cmdCode") != str(cmd):
                        continue
                    val = rec.get("primaryValue") or rec.get("cifvalue") or 0.0
                    rows.append(dict(reporter=repname, reporter_code=rep,
                                     product=str(cmd), product_name=pname, year=yr,
                                     partner_code=rec.get("partnerCode"),
                                     partner=PARTNERS.get(rec.get("partnerCode"),
                                                          f"Partner {rec.get('partnerCode')}"),
                                     value=float(val)))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # keep each (reporter, product, year) once; drop duplicates from partner2 rows
    df = (df.groupby(["reporter", "reporter_code", "product", "product_name",
                      "year", "partner_code", "partner"], as_index=False)["value"].max())
    return df


def concentration(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (rep, prod, yr), g in df.groupby(["reporter", "product", "year"]):
        g = g[g.value > 0].sort_values("value", ascending=False)
        tot = g.value.sum()
        if tot <= 0:
            continue
        sh = g.value / tot
        hhi = float((sh ** 2).sum())
        out.append(dict(reporter=rep, product=prod,
                        product_name=g.product_name.iloc[0], year=yr,
                        total_imports_bn=round(tot / 1e9, 3),
                        n_partners=int((sh > 0.001).sum()),
                        hhi=round(hhi, 4), top1=round(float(sh.iloc[0]), 4),
                        top1_partner=g.partner.iloc[0],
                        top3=round(float(sh.iloc[:3].sum()), 4),
                        effective_n=round(1.0 / hhi, 2) if hhi > 0 else np.nan,
                        top5="; ".join(f"{p} {100*s:.1f}%"
                                       for p, s in zip(g.partner.iloc[:5], sh.iloc[:5]))))
    return pd.DataFrame(out).sort_values(["product", "reporter", "year"])


WB_COUNTRIES = ("USA;DEU;CHN;KOR;JPN;NLD;MEX;IND;BRA;VNM;FRA;GBR;SGP;MYS;THA;TWN")
WB_INDICATORS = {
    "LP.LPI.OVRL.XQ": "lpi_overall",
    "LP.LPI.TIME.XQ": "lpi_timeliness",
    "PV.EST": "political_stability",
    "GE.EST": "gov_effectiveness",
    "NE.TRD.GNFS.ZS": "trade_pct_gdp",
}


def fetch_worldbank() -> pd.DataFrame:
    rows = []
    for ind, name in WB_INDICATORS.items():
        url = (f"https://api.worldbank.org/v2/country/{WB_COUNTRIES}/indicator/{ind}"
               f"?format=json&per_page=2000&date=2015:2024")
        js = _get(url)
        if not js or len(js) < 2 or js[1] is None:
            print(f"  no data for {ind}")
            continue
        for rec in js[1]:
            if rec.get("value") is None:
                continue
            rows.append(dict(country=rec["countryiso3code"], indicator=name,
                             year=int(rec["date"]), value=float(rec["value"])))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # latest available observation per country-indicator
    return (df.sort_values("year").groupby(["country", "indicator"], as_index=False)
              .last())


def main():
    df = fetch_comtrade()
    if df.empty:
        print("No Comtrade data retrieved.")
        return
    df.to_csv(os.path.join(ROOT, "data", "comtrade_imports.csv"), index=False)
    cc = concentration(df)
    cc.to_csv(os.path.join(ROOT, "results", "trade_concentration.csv"), index=False)
    print(cc.to_string(index=False))
    wb = fetch_worldbank()
    if not wb.empty:
        wb.to_csv(os.path.join(ROOT, "data", "wb_indicators.csv"), index=False)
        print(wb.pivot(index="country", columns="indicator", values="value").round(2).to_string())


if __name__ == "__main__":
    main()
