"""Central parameterisation for the supplier-portfolio / inventory study.

All monetary values are in USD per unit unless stated.  Time is in weeks.
The baseline instance is calibrated in `calibration.md` (see paper Appendix A):
prices and lead times are set from UN Comtrade import unit values and World Bank
LPI timeliness scores; disruption frequencies follow the documented-event
scenario library in `data/scenario_library.csv`.
"""
from dataclasses import dataclass, field, replace
from typing import List, Tuple
import numpy as np


@dataclass(frozen=True)
class Supplier:
    """A potential source of one critical input."""
    name: str
    region: str
    price: float          # contracted unit price for the first volume block
    kmax: float           # weekly capacity (units)
    lead: int             # nominal lead time (weeks)
    fixed: float          # weekly cost of keeping the supplier qualified
    qb: float             # volume-discount break quantity (units/week)
    discount: float       # fractional price reduction beyond qb
    lead_sigma: float = 1.0   # lead-time dispersion (weeks), drives delay draws
    reliability: float = 1.0  # multiplier on idiosyncratic hazard (<1 = better)


def baseline_suppliers() -> List[Supplier]:
    """Six suppliers in four geographic regions.

    Two Chinese suppliers (price leader, large capacity), two East-Asian
    suppliers outside mainland China (Korea, Taiwan/Other-Asia-n.e.s.), one
    European and one North-American (near-shore) supplier.  Prices rise and
    lead times fall as we move away from the Chinese incumbents, which is the
    central cost/responsiveness trade-off in the data (Appendix A).
    """
    return [
        Supplier("CN1", "CN", price=10.00, kmax=150_000, lead=6, fixed=5_000,
                 qb=40_000, discount=0.10, lead_sigma=1.6, reliability=1.00),
        Supplier("CN2", "CN", price=10.45, kmax=60_000, lead=6, fixed=4_000,
                 qb=25_000, discount=0.07, lead_sigma=1.6, reliability=1.15),
        Supplier("KR",  "EA", price=11.60, kmax=45_000, lead=4, fixed=6_000,
                 qb=20_000, discount=0.06, lead_sigma=0.9, reliability=0.85),
        Supplier("TW",  "EA", price=11.95, kmax=50_000, lead=4, fixed=6_000,
                 qb=20_000, discount=0.06, lead_sigma=1.0, reliability=0.95),
        Supplier("DE",  "EU", price=13.40, kmax=30_000, lead=3, fixed=7_000,
                 qb=15_000, discount=0.04, lead_sigma=0.6, reliability=0.75),
        Supplier("US",  "NA", price=13.90, kmax=25_000, lead=2, fixed=8_000,
                 qb=12_000, discount=0.03, lead_sigma=0.5, reliability=0.70),
    ]


@dataclass
class Params:
    """Instance parameters (baseline)."""
    T: int = 26                 # planning horizon (weeks)
    S: int = 100                # scenarios used inside the optimisation
    mu: float = 100_000.0       # mean weekly demand
    cv: float = 0.25            # coefficient of variation of demand
    ar: float = 0.35            # demand autocorrelation

    # economics
    b: float = 60.0             # shortage / lost-margin penalty per unit
    h: float = 0.04             # inventory holding cost per unit-week
    cB_mult: float = 0.20       # annual carrying rate applied to the buffer
    cR: float = 0.15            # option reservation cost per unit of emergency capacity-week
    c_e_mult: float = 3.00      # emergency (spot) price multiplier on mean price
    cap_e: float = 40_000.0     # emergency source capacity per week
    spot_premium: float = 1.35  # in-season top-up above the committed volume
    flex: float = 0.25          # flexibility clause: top-up <= flex * committed volume

    # correlated disruption process (weekly hazards)
    pg: float = 0.004           # global shock hazard  (~1 every 5 years)
    pr: float = 0.010           # regional shock hazard (~1 per region per 2 years)
    pi_idio: float = 0.006      # supplier-specific hazard
    dur_g: Tuple[int, int] = (8, 26)
    dur_r: Tuple[int, int] = (4, 12)
    dur_i: Tuple[int, int] = (1, 6)
    sev_g: float = 0.70         # capacity loss under a global shock
    sev_r: float = 0.85         # capacity loss under a regional shock
    sev_i: Tuple[float, float] = (0.30, 1.00)
    rho_scale: float = 1.0      # multiplies pg, pr and sev_* to sweep correlation
    lead_unc: float = 1.0       # 0 = deterministic lead time, 1 = baseline dispersion

    # risk preferences
    alpha_cvar: float = 0.95
    lam: float = 0.0            # weight on CVaR in the mean-CVaR objective
    eps: float = 0.0            # contamination radius of the DRO ambiguity set

    seed: int = 20261206


def regions(suppliers: List[Supplier]) -> List[str]:
    seen, out = set(), []
    for s in suppliers:
        if s.region not in seen:
            seen.add(s.region)
            out.append(s.region)
    return out


def price_vector(suppliers: List[Supplier]) -> np.ndarray:
    return np.array([s.price for s in suppliers], dtype=float)


def with_rho(P: Params, rho_mult: float) -> Params:
    """Scale the correlated (global + regional) part of the shock process.

    rho_mult = 0   -> only idiosyncratic shocks (independent suppliers)
    rho_mult = 1   -> baseline correlated process
    rho_mult > 1   -> more frequent/severe common-cause shocks
    """
    q = replace(P, rho_scale=rho_mult)
    q.pg = P.pg * rho_mult
    q.pr = P.pr * rho_mult
    q.sev_g = min(0.95, P.sev_g * (0.6 + 0.4 * rho_mult))
    q.sev_r = min(0.95, P.sev_r * (0.6 + 0.4 * rho_mult))
    return q
