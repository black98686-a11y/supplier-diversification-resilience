
import sys
sys.path.insert(0, '.')
import src.config
import src.disruption
import src.model
from src.config import Params, baseline_suppliers, Supplier
from src.disruption import generate
from src.model import solve
import numpy as np
from dataclasses import replace
import time

REGION_MAP = {"CN1":0,"CN2":1,"KR":2,"TW":3,"DE":4,"US":5}

def generate_instances(N, seed=20261206):
    rng = np.random.default_rng(seed)
    avail_masks = np.zeros(N, dtype=np.int32)
    h_mults = np.zeros(N, dtype=np.float32)
    rho_scales = np.zeros(N, dtype=np.float32)
    prems = np.zeros(N, dtype=np.float32)
    mu_fracs = np.zeros(N, dtype=np.float32)
    cap_scales = np.zeros(N, dtype=np.float32)
    for i in range(N):
        k = rng.integers(1, 7)
        pool = rng.choice(6, k, replace=False)
        mask = 0
        for s in pool:
            mask |= (1 << s)
        avail_masks[i] = mask
        h_mults[i] = float(rng.uniform(0.55, 1.55))
        rho_scales[i] = float(rng.uniform(0.2, 1.5))
        prems[i] = float(rng.uniform(1.0, 1.8))
        mu_fracs[i] = float(rng.uniform(0.5, 1.5))
        cap_scales[i] = float(rng.uniform(0.5, 1.5))
    return (avail_masks, h_mults, rho_scales, prems, mu_fracs, cap_scales)

def make_scenarios(rng, S, h_mult, rho_scale, prem, mu_frac, cap_scale, avail_mask):
    suppliers = []
    sup_indices = [i for i in range(6) if (avail_mask >> i) & 1]
    for i in sup_indices:
        s = config.baseline_suppliers()[i]
        s = replace(s, kmax=s.kmax * cap_scale)
        suppliers.append(s)
    P = config.Params(T=52, S=S,
        pg=0.004 * h_mult, pr=0.010 * h_mult,
        pi_idio=0.006 * h_mult,
        rho_scale=rho_scale,
        c_e_mult=prem,
        mu=100000.0 * mu_frac,
        seed=int(rng.integers(0, 2**31)))
    sc = disruption.generate(suppliers, P)
    return sc, sup_indices, suppliers

def solve_for_archetype(suppliers, sc, P, arch_idx, avail_set):
    """Solve with one archetype fixed; return (obj, mean_cost, cvar) or (inf, inf, inf)."""
    if arch_idx == FREE:
        sol = src.model.solve(suppliers, P, sc, lam=0.0, eps=0.0, time_limit=20.0)
    else:
        arch_name = ARCH_NAMES[arch_idx]
        arch_sup = [REGION_MAP[n] for n in arch_name.split("+")]
        fix = [i for i in arch_sup if i in avail_set]
        if not fix:
            return (np.inf, np.inf, np.inf)
        sol = src.model.solve(suppliers, P, sc, fix_support=fix, lam=0.0, eps=0.0,
                        time_limit=20.0)
    if sol is None or sol.status != 'optimal':
        return (np.inf, np.inf, np.inf)
    return (float(sol.obj), float(sol.mean_cost), float(sol.cvar))

def solve_instance_full(avail_mask, h_mult, rho_scale, prem, mu_frac, cap_scale, sc_seed):
    """Solve one instance for all 17 archetypes; return full cost matrix."""
    rng = np.random.default_rng(sc_seed)
    sc, sup_indices, suppliers = make_scenarios(
        rng, S=10, h_mult=h_mult, rho_scale=rho_scale,
        prem=prem, mu_frac=mu_frac, cap_scale=cap_scale,
        avail_mask=avail_mask)
    avail_set = set(sup_indices)
    P = config.Params(T=52, S=10,
        pg=0.004*h_mult, pr=0.010*h_mult, pi_idio=0.006*h_mult,
        rho_scale=rho_scale, c_e_mult=prem, mu=100000.0*mu_frac,
        seed=int(rng.integers(0, 2**31)))
    
    objs = np.full(N_CLASSES, np.inf, dtype=np.float64)
    mcs = np.full(N_CLASSES, np.inf, dtype=np.float64)
    cvs = np.full(N_CLASSES, np.inf, dtype=np.float64)
    
    for arch_idx in range(N_CLASSES):
        obj, mc, cv = solve_for_archetype(suppliers, sc, P, arch_idx, avail_set)
        objs[arch_idx] = obj
        mcs[arch_idx] = mc
        cvs[arch_idx] = cv
    
    return objs, mcs, cvs

P0=Params(); P0.S=10
sup0=baseline_suppliers()
ARCH_NAMES=["CN1","CN2","KR","TW","DE","US",
            "CN1+CN2","CN1+KR","CN1+TW","CN1+DE","CN1+US","KR+TW",
            "CN1+KR+TW","CN1+KR+US","CN1+KR+TW+US","ALL"]
NALL=len(ARCH_NAMES)
ARCH_SUPPORT={
 "CN1":[0],"CN2":[1],"KR":[2],"TW":[3],"DE":[4],"US":[5],
 "CN1+CN2":[0,1],"CN1+KR":[0,2],"CN1+TW":[0,3],"CN1+DE":[0,4],"CN1+US":[0,5],
 "KR+TW":[2,3],"CN1+KR+TW":[0,2,3],"CN1+KR+US":[0,2,5],
 "CN1+KR+TW+US":[0,2,3,5],"ALL":[0,1,2,3,4,5],
}

def make_instance(seed, avail_mask, h_mult=1.0, rho_scale=1.0, prem=1.35,
                  mu=100000.0, cap_scale=1.0, S=10):
    P=Params(); P.S=S; P.mu=mu; P.cv=0.25; P.ar=0.35
    P.pg=0.004*h_mult; P.pr=0.010*h_mult; P.pi_idio=0.006*h_mult
    P.rho_scale=rho_scale; P.spot_premium=prem; P.seed=seed
    new_sup=[]
    for i in range(6):
        if (avail_mask>>i)&1:
            s=sup0[i]
            new_sup.append(Supplier(
                name=s.name, region=s.region,
                price=s.price, kmax=s.kmax*cap_scale, lead=s.lead,
                fixed=s.fixed, qb=s.qb, discount=s.discount,
                lead_sigma=s.lead_sigma, reliability=s.reliability))
    return P, new_sup, generate(new_sup, P, S=S, seed=seed)

def label_one_instance(j, avail_mask, h_mult, rho_scale, prem, mu_frac, cap_scale):
    P, sup, sc=make_instance(1000000+j, avail_mask, h_mult=h_mult,
                             rho_scale=rho_scale, prem=prem,
                             mu=100000.0*mu_frac, cap_scale=cap_scale)
    objs=[]
    for name in ARCH_NAMES:
        m=solve(sup, P, sc, fix_support=ARCH_SUPPORT[name],
                 lam=0.0, eps=0.0, time_limit=20.0)
        if m.status=="optimal" and m.alpha.sum()>=1:
            objs.append((m.obj, ARCH_NAMES.index(name), m.mean_cost, m.cvar))
    mfree=solve(sup, P, sc, lam=0.0, eps=0.0, time_limit=20.0)
    if mfree.status=="optimal" and mfree.alpha.sum()>=1:
        objs.append((mfree.obj, NALL, mfree.mean_cost, mfree.cvar))
    if len(objs)==0:
        return (np.full(NALL+1, np.inf), np.full(NALL+1, np.inf), np.full(NALL+1, np.inf), NALL, 0)
    objs.sort(key=lambda x: x[0])
    best_obj=objs[0][0]
    n_tie=sum(1 for o,v,mc,cv in objs if abs(o-best_obj)<=1e-4)
    lab=objs[0][1]
    # Return full cost matrix
    all_obj_full=np.full(NALL+1, np.inf, dtype=np.float64)
    all_mc_full=np.full(NALL+1, np.inf, dtype=np.float64)
    all_cv_full=np.full(NALL+1, np.inf, dtype=np.float64)
    for o,v,mc,cv in objs:
        all_obj_full[v]=o
        all_mc_full[v]=mc
        all_cv_full[v]=cv
    return (all_obj_full, all_mc_full, all_cv_full, lab, n_tie)

if __name__=="__main__":
    RNG=np.random.default_rng(20261206)
    TOTAL=480
    avail_masks=[]; h_mults=[]; rho_scales=[]; prems=[]; mu_fracs=[]; cap_scales=[]
    for _ in range(TOTAL):
        k=int(RNG.integers(1,7))
        avail_mask=0
        for i in RNG.choice(6, size=k, replace=False):
            avail_mask|=(1<<i)
        avail_masks.append(avail_mask)
        h_mults.append(1.0+RNG.uniform(-0.45, 0.55))
        rho_scales.append(0.2+RNG.uniform(0.0, 1.3))
        prems.append(1.0+RNG.uniform(0.0, 0.8))
        mu_fracs.append(0.5+RNG.uniform(0.0, 1.0))
        cap_scales.append(0.5+RNG.uniform(0.0, 1.0))

    print(f"Labeling {TOTAL} instances...")
    T0=time.time()
    results=[]
    for j in range(TOTAL):
        r=label_one_instance(j, avail_masks[j], h_mults[j], rho_scales[j],
                             prems[j], mu_fracs[j], cap_scales[j])
        results.append(r)
        if (j+1)%50==0:
            elapsed=time.time()-T0
            print(f"  {j+1}/{TOTAL} elapsed {elapsed:.0f}s ({elapsed/60:.1f} min)")
    elapsed=time.time()-T0
    print(f"Done in {elapsed:.0f}s ({elapsed/60:.1f} min)")

    all_y=np.array([r[3] for r in results])
    all_obj=np.array([r[0] for r in results])  # shape (N, 17)
    all_mc=np.array([r[1] for r in results])    # shape (N, 17)
    all_cv=np.array([r[2] for r in results])    # shape (N, 17)
    tie_counts=np.array([r[4] for r in results])

    n_ties=sum(1 for tc in tie_counts if tc>1)
    print(f"Ties: {n_ties}/{TOTAL} ({n_ties/TOTAL*100:.1f}%)")
    print(f"Class dist: {np.bincount(all_y, minlength=NALL+1).tolist()}")
    print(f"Mean obj: {all_obj.mean()/1e6:.3f}m")

    np.save("results/e_ml_labeled.npy", {
        'all_y': all_y, 'all_obj': all_obj, 'all_mc': all_mc, 'all_cv': all_cv,
        'tie_counts': tie_counts, 'avail_masks': np.array(avail_masks),
        'h_mults': np.array(h_mults), 'rho_scales': np.array(rho_scales),
        'prems': np.array(prems), 'mu_fracs': np.array(mu_fracs),
        'cap_scales': np.array(cap_scales), 'elapsed': elapsed, 'n_ties': n_ties,
    })
    # Also save instance generation seed for reproducibility
    np.save("results/e_ml_labeled.npy", {
        'all_y': all_y, 'all_obj': all_obj, 'all_mc': all_mc, 'all_cv': all_cv,
        'tie_counts': tie_counts, 'avail_masks': np.array(avail_masks),
        'h_mults': np.array(h_mults), 'rho_scales': np.array(rho_scales),
        'prems': np.array(prems), 'mu_fracs': np.array(mu_fracs),
        'cap_scales': np.array(cap_scales), 'elapsed': elapsed, 'n_ties': n_ties,
    })
    print("Saved results/e_ml_labeled.npy")
