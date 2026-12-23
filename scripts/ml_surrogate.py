# ML surrogate runner (standalone, reproducible) — CV analysis.
# Loads pre-labeled data from results/e_ml_labeled.npy (480 instances).
# 6 seeds x 5-fold CV = 30 folds. Reports accuracy, exact-match share,
# regret (mean, p90, max) with 95% CIs, learning curve, and figure.

import json
import importlib.util
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold
import pymupdf as fitz

# Import the model: use src as a package
import sys
sys.path.insert(0, '/workspace/chats/0c7e8d2406f6a2790246446d')
import src.config
import src.disruption
import src.model
solve_fn = src.model.solve
# Alias for convenience
config = src.config
disruption = src.disruption

# Archetype support sets (list of supplier indices 0..5)
ARCH_NAMES=["CN1","CN2","KR","TW","DE","US",
            "CN1+CN2","CN1+KR","CN1+TW","CN1+DE","CN1+US","KR+TW",
            "CN1+KR+TW","CN1+KR+US","CN1+KR+TW+US","ALL"]
NALL = len(ARCH_NAMES)  # 16 named archetypes
FREE = NALL  # index 16 = unconstrained (no fix_support)
ALL_CLASSES = NALL + 1  # 17 total

# Support sets for each named archetype
ARCH_SUPPORT = {
    "CN1": [0], "CN2": [1], "KR": [2], "TW": [3], "DE": [4], "US": [5],
    "CN1+CN2": [0,1], "CN1+KR": [0,2], "CN1+TW": [0,3], "CN1+DE": [0,4],
    "CN1+US": [0,5], "KR+TW": [2,3],
    "CN1+KR+TW": [0,2,3], "CN1+KR+US": [0,2,5],
    "CN1+KR+TW+US": [0,2,3,5], "ALL": [0,1,2,3,4,5],
}

def solve_with_fix(idx, data, p, seed):
    """Solve instance idx with archetype p fixed; return (obj, mean_cost, cvar) or None."""
    mask = data['avail_masks'][idx]
    if mask == 0:
        return None
    sup = [i for i in range(6) if (mask >> i) & 1]
    sup_suppliers = [config.baseline_suppliers()[i] for i in range(6) if (mask >> i) & 1]
    h_mult = float(data['h_mults'][idx])
    rho_scale = float(data['rho_scales'][idx])
    prem = float(data['prems'][idx])
    mu_frac = float(data['mu_fracs'][idx])
    cap_scale = float(data['cap_scales'][idx])
    rng = np.random.default_rng(seed + idx * 7777)
    suppliers = [config.baseline_suppliers()[i] for i in range(6) if (mask>>i)&1]
    # Build Params with instance-specific values; modify supplier capacities directly
    params = config.Params(T=52, S=10,
        pg=0.004 * h_mult, pr=0.010 * h_mult,
        pi_idio=0.006 * h_mult,
        rho_scale=rho_scale,
        c_e_mult=prem,
        mu=100000.0 * mu_frac,
        seed=seed+idx*7777)
    # Apply cap_scale to supplier capacities (dataclasses frozen, use replace)
    from dataclasses import replace
    suppliers = []
    for i in range(6):
        if (mask>>i)&1:
            s = config.baseline_suppliers()[i]
            s = replace(s, kmax=s.kmax * cap_scale)
            suppliers.append(s)
    sc = disruption.generate(suppliers, params)
    if p == FREE:
        sol = solve_fn(sup_suppliers, params, sc, lam=0.0, eps=0.0,
                        time_limit=20.0)
    else:
        name = ARCH_NAMES[p]
        fix = ARCH_SUPPORT[name]
        sol = solve_fn(sup_suppliers, params, sc, fix_support=fix, lam=0.0, eps=0.0,
                        time_limit=20.0)
    if sol is None or sol.status != 'optimal':
        return None
    return (float(sol.obj), float(sol.mean_cost), float(sol.cvar))

def features_from_data(data, idx):
    mask=data['avail_masks'][idx]
    f=np.zeros(11, dtype=np.float32)
    for i in range(6):
        f[i]=1.0 if (mask>>i)&1 else 0.0
    cn=sum(1 for i in range(6) if (mask>>i)&1 and i in (0,1))
    tot=sum(1 for i in range(6) if (mask>>i)&1)
    f[6]=cn/tot if tot>0 else 0.0
    f[7]=float(data['h_mults'][idx])
    f[8]=float(data['rho_scales'][idx])
    f[9]=float(data['prems'][idx])
    f[10]=float(data['mu_fracs'][idx])
    return f

print("=== ML SURROGATE (CV) ===")
data=np.load("results/e_ml_labeled.npy", allow_pickle=True).item()
N=len(data['all_y'])
X=np.array([features_from_data(data,j) for j in range(N)], dtype=np.float32)
y=data['all_y'].astype(np.int32)
obj=data['all_obj']; mc=data['all_mc']; cv=data['all_cv']
print(f"Loaded {N} instances; class dist: {np.bincount(y, minlength=NALL+1).tolist()}")

SEEDS=[20261206,20261207,20261208,20261209,20261210,20261211]
all_acc=[]; all_match=[]; all_ro=[]; all_rmc=[]; all_rcv=[]
for seed in SEEDS:
    rng=np.random.default_rng(seed)
    perm=rng.permutation(N)
    Xs=X[perm]; ys=y[perm]; os_=obj[perm]; mcs=mc[perm]; cvs=cv[perm]
    kf=KFold(n_splits=5, shuffle=True, random_state=seed)
    fa=[]; fm=[]; fro=[]; frmc=[]; frcv=[]
    for tr, te in kf.split(Xs):
        Xtr,Xte=Xs[tr],Xs[te]; ytr,yte=ys[tr],ys[te]
        ote=os_[te]; mte=mcs[te]; cte=cvs[te]
        clf=HistGradientBoostingClassifier(max_leaf_nodes=31,max_iter=300,
            learning_rate=0.05,min_samples_leaf=15,random_state=seed)
        clf.fit(Xtr,ytr)
        pred=clf.predict(Xte)
        ta=np.mean(pred==yte); nm=np.sum(pred==yte)
        fa.append(ta); fm.append(nm/len(yte))
        ro=[]; rmc=[]; rcv=[]
        # Track test instance data indices (Xte comes from Xs[te], which came from perm)
        te_indices = perm[te]  # actual data indices for test instances
        for k in range(len(yte)):
            p=pred[k]
            idx = te_indices[k]
            if p==NALL:
                continue
            m=solve_with_fix(idx, data, p, seed)
            if m is None: continue
            ro.append(m[0]-ote[k]); rmc.append(m[1]-mte[k]); rcv.append(m[2]-cte[k])
        fro.append(np.array(ro)/1e6 if ro else np.array([0.0]))
        frmc.append(np.array(rmc)/1e6 if rmc else np.array([0.0]))
        frcv.append(np.array(rcv)/1e6 if rcv else np.array([0.0]))
    all_acc.append(np.mean(fa)); all_match.append(np.mean(fm))
    all_ro.append(np.concatenate(fro)); all_rmc.append(np.concatenate(frmc)); all_rcv.append(np.concatenate(frcv))

acc=np.array(all_acc); match=np.array(all_match)
ro=np.concatenate(all_ro); rmc=np.concatenate(all_rmc); rcv=np.concatenate(all_rcv)

print(f"\n=== CV RESULTS (30 folds) ===")
print(f"accuracy: {acc.mean():.4f} +/- {acc.std():.4f}  95%CI=[{np.percentile(acc,2.5):.4f}, {np.percentile(acc,97.5):.4f}]")
print(f"exact-match: {match.mean():.4f} +/- {match.std():.4f}  95%CI=[{np.percentile(match,2.5):.4f}, {np.percentile(match,97.5):.4f}]")
print(f"regret obj: mean={ro.mean():.4f}  p90={np.percentile(ro,90):.4f}  max={ro.max():.4f}  95%CI=[{np.percentile(ro,2.5):.4f}, {np.percentile(ro,97.5):.4f}]")
print(f"regret mc:  mean={rmc.mean():.4f}  p90={np.percentile(rmc,90):.4f}  max={rmc.max():.4f}  95%CI=[{np.percentile(rmc,2.5):.4f}, {np.percentile(rmc,97.5):.4f}]")
print(f"regret cv:  mean={rcv.mean():.4f}  p90={np.percentile(rcv,90):.4f}  max={rcv.max():.4f}  95%CI=[{np.percentile(rcv,2.5):.4f}, {np.percentile(rcv,97.5):.4f}]")
print(f"zero-regret frac (obj): {(ro==0).mean():.4f}")

# Learning curve
print(f"\n=== LEARNING CURVE ===")
lc_seed=20261212
rng=np.random.default_rng(lc_seed)
perm=rng.permutation(N)
Xs=X[perm]; ys=y[perm]
lc_n=[50,100,200,300,400]; lc_tr=[]; lc_te=[]
for n in lc_n:
    n=int(n)
    clf=HistGradientBoostingClassifier(max_leaf_nodes=31,max_iter=300,
        learning_rate=0.05,min_samples_leaf=15,random_state=lc_seed)
    clf.fit(Xs[:n],ys[:n])
    lc_tr.append(clf.score(Xs[:n],ys[:n])); lc_te.append(clf.score(Xs[n:],ys[n:]))
    print(f"  n={n:3d}: train={lc_tr[-1]:.4f}  test={lc_te[-1]:.4f}")

# Save
s=dict(total_instances=N, n_folds=30, seeds=SEEDS,
    n_features=11, n_classes=NALL+1,
    acc_mean=float(acc.mean()), acc_std=float(acc.std()),
    acc_ci_low=float(np.percentile(acc,2.5)), acc_ci_high=float(np.percentile(acc,97.5)),
    match_mean=float(match.mean()), match_std=float(match.std()),
    match_ci_low=float(np.percentile(match,2.5)), match_ci_high=float(np.percentile(match,97.5)),
    reg_obj_mean=float(ro.mean()), reg_obj_p90=float(np.percentile(ro,90)), reg_obj_max=float(ro.max()),
    reg_obj_ci_low=float(np.percentile(ro,2.5)), reg_obj_ci_high=float(np.percentile(ro,97.5)),
    reg_mc_mean=float(rmc.mean()), reg_mc_p90=float(np.percentile(rmc,90)), reg_mc_max=float(rmc.max()),
    reg_mc_ci_low=float(np.percentile(rmc,2.5)), reg_mc_ci_high=float(np.percentile(rmc,97.5)),
    reg_cv_mean=float(rcv.mean()), reg_cv_p90=float(np.percentile(rcv,90)), reg_cv_max=float(rcv.max()),
    reg_cv_ci_low=float(np.percentile(rcv,2.5)), reg_cv_ci_high=float(np.percentile(rcv,97.5)),
    zero_regret_frac=float((ro==0).mean()),
    tie_counts_min=int(data['tie_counts'].min()), tie_counts_max=int(data['tie_counts'].max()),
    tie_counts_mean=float(data['tie_counts'].mean()),
    n_ties=int(data.get('n_ties',0)),
    train_obj_mean=float(obj.mean())/1e6,
    lc_fracs=[n/N for n in lc_n], lc_train=lc_tr, lc_test=lc_te, lc_n=lc_n, seed=20261206)
print(f"\n=== SUMMARY ===")
print(json.dumps(s,indent=2))
np.save("results/e_ml.npy", s)
print("Saved results/e_ml.npy")

# Figure: regret distribution + learning curve (two panels)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig,(ax1,ax2)=plt.subplots(2,1,figsize=(7,9))
# Panel 1: regret histogram
if len(ro) > 0:
    ax1.hist(ro, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
    ax1.axvline(0, color='red', ls='--', lw=2, label='zero regret')
    ax1.set_xlabel('Regret in expected cost (USD m)')
else:
    ax1.text(0.5, 0.5, 'No regret data', transform=ax1.transAxes,
             ha='center', va='center', fontsize=14)
ax1.set_ylabel('Count')
ax1.set_title('Regret distribution (30-fold CV)')
ax1.legend()
ax1.grid(True, alpha=0.3)
# Panel 2: learning curve
xs=lc_n
ax2.plot(xs,lc_tr,'o-',label='train',color='steelblue')
ax2.plot(xs,lc_te,'s-',label='test',color='darkorange')
ax2.set_xlabel('Training set size')
ax2.set_ylabel('Accuracy')
ax2.set_title('Learning curve (seed 20261212)')
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.set_xticks(xs)
plt.tight_layout()
fig.savefig('figures/fig_ml_temp.png',dpi=150,bbox_inches='tight'); plt.close()
# Save PDF with pymupdf: render the PNG onto a PDF page
import fitz
doc = fitz.open()
page = doc.new_page(width=595, height=651)
# Convert PNG to PDF pixmap and insert
pix = fitz.Pixmap('figures/fig_ml_temp.png')
page.insert_image(fitz.Rect(0, 0, 595, 651), pixmap=pix)
doc.save('figures/fig_ml.pdf', incremental=False)
doc.close()
print('Saved figures/fig_ml.pdf')
