import numpy as np
import json
import time
from sklearn.ensemble import HistGradientBoostingClassifier as GBC, HistGradientBoostingRegressor as GBR
from sklearn.preprocessing import OneHotEncoder

ARCH_NAMES=["CN1","CN2","KR","TW","DE","US",
            "CN1+CN2","CN1+KR","CN1+TW","CN1+DE","CN1+US","KR+TW",
            "CN1+KR+TW","CN1+KR+US","CN1+KR+TW+US","ALL"]
FREE=len(ARCH_NAMES)
N_CLASSES=FREE+1  # include FREE

# ---- Load the labelled data ----
d=np.load("results/e_ml_labeled.npy", allow_pickle=True).item()
all_obj=d['all_obj']; all_mc=d['all_mc']; all_cv=d['all_cv']
y_label=d['all_y']; avail_masks=d['avail_masks']
h_mults=d['h_mults']; rho_scales=d['rho_scales']
prems=d['prems']; mu_fracs=d['mu_fracs']
N=len(y_label)

def features(idx):
    mask=avail_masks[idx]
    f=np.zeros(11, dtype=np.float32)
    for i in range(6):
        f[i]=1.0 if (mask>>i)&1 else 0.0
    cn=sum(1 for i in range(6) if (mask>>i)&1 and i in (0,1))
    tot=sum(1 for i in range(6) if (mask>>i)&1)
    f[6]=cn/tot if tot>0 else 0.0
    f[7]=float(h_mults[idx])
    f[8]=float(rho_scales[idx])
    f[9]=float(prems[idx])
    f[10]=float(mu_fracs[idx])
    return f

# Optimum values for reference
opt_obj=all_obj[np.arange(N), y_label]/1e6
opt_mean=opt_obj.mean()
opt_max=opt_obj.max()
opt_arr=opt_obj

seeds=list(range(20261206,20261212))
print("=== 6-fold CV across 6 seeds (36 folds) ===", flush=True)

# Accumulators
reg_acc_all=[]; reg_obj_all=[]; reg_mc_all=[]; reg_cv_all=[]
clf_acc_all=[]; clf_obj_all=[]; clf_mc_all=[]; clf_cv_all=[]

# For share-of-optimum we need the opt values per fold
reg_ret_all=None; reg_ret_mc=None; reg_ret_cv=None
clf_ret_all=None; clf_ret_mc=None; clf_ret_cv=None
reg_ret_opt=None; clf_ret_opt=None

for seed in seeds:
    rng=np.random.default_rng(seed)
    for fold in range(6):
        # 6 folds of 80 test each
        te_idx=fold*80+np.arange(80)
        tr_mask=rng.permutation(N)
        tr_idx_all=tr_mask[:N-80]
        # Ensure tr_idx has 400 and te_idx has 80 — but we already defined te_idx, so just use
        # those indices for test, and all others for train
        tr_idx=np.setdiff1d(np.arange(N), te_idx)
        
        # ---- Build regression training rows ----
        rows_feat=[]; rows_arch=[]; rows_obj=[]; rows_mc=[]; rows_cv=[]
        for idx in tr_idx:
            f=features(idx)
            for a in range(N_CLASSES):
                if np.isfinite(all_obj[idx,a]):
                    rows_feat.append(f)
                    rows_arch.append(a)
                    rows_obj.append(all_obj[idx,a]/1e6)
                    rows_mc.append(all_mc[idx,a]/1e6)
                    rows_cv.append(all_cv[idx,a]/1e6)
        Xr_feat=np.array(rows_feat, dtype=np.float32)
        Xr_arch=np.array(rows_arch, dtype=np.int32).reshape(-1,1)
        Yr_obj=np.array(rows_obj, dtype=np.float32)
        Yr_mc=np.array(rows_mc, dtype=np.float32)
        Yr_cv=np.array(rows_cv, dtype=np.float32)
        ohe=OneHotEncoder(sparse_output=False, categories=[np.arange(N_CLASSES)])
        Xr_full=np.hstack([Xr_feat, ohe.fit_transform(Xr_arch)])
        
        reg_obj=GBR(max_leaf_nodes=31, max_iter=500, learning_rate=0.05,
                    min_samples_leaf=15, random_state=seed)
        reg_mc=GBR(max_leaf_nodes=31, max_iter=500, learning_rate=0.05,
                    min_samples_leaf=15, random_state=seed)
        reg_cv=GBR(max_leaf_nodes=31, max_iter=500, learning_rate=0.05,
                    min_samples_leaf=15, random_state=seed)
        reg_obj.fit(Xr_full, Yr_obj)
        reg_mc.fit(Xr_full, Yr_mc)
        reg_cv.fit(Xr_full, Yr_cv)
        
        # Evaluate regression on test fold
        reg_obj_ret=[]; reg_mc_ret=[]; reg_cv_ret=[]
        reg_opt_here=[]
        for idx in te_idx:
            true_obj=all_obj[idx, y_label[idx]]/1e6
            true_mc=all_mc[idx, y_label[idx]]/1e6
            true_cv=all_cv[idx, y_label[idx]]/1e6
            f=features(idx)
            best_pred_obj=1e18; best_a=-1
            for a in range(N_CLASSES):
                if not np.isfinite(all_obj[idx,a]): continue
                row=np.hstack([f.reshape(1,-1), ohe.transform(np.array([[a]], dtype=np.int32))]).astype(np.float32)
                pred_obj=reg_obj.predict(row)[0]
                if pred_obj < best_pred_obj:
                    best_pred_obj=pred_obj; best_a=a
            if best_a>=0 and np.isfinite(all_obj[idx, best_a]):
                reg_obj_ret.append(all_obj[idx, best_a]/1e6 - true_obj)
                reg_mc_ret.append(all_mc[idx, best_a]/1e6 - true_mc)
                reg_cv_ret.append(all_cv[idx, best_a]/1e6 - true_cv)
            else:
                reg_obj_ret.append(0.0); reg_mc_ret.append(0.0); reg_cv_ret.append(0.0)
            reg_opt_here.append(true_obj)
        
        reg_obj_ret=np.array(reg_obj_ret)
        reg_mc_ret=np.array(reg_mc_ret)
        reg_cv_ret=np.array(reg_cv_ret)
        reg_opt_here=np.array(reg_opt_here)
        
        reg_acc_all.append((reg_obj_ret==0).sum()/len(reg_obj_ret))
        reg_obj_all.append(reg_obj_ret.mean())
        reg_mc_all.append(reg_mc_ret.mean())
        reg_cv_all.append(reg_cv_ret.mean())
        
        if reg_ret_all is None:
            reg_ret_all=reg_obj_ret; reg_ret_mc=reg_mc_ret; reg_ret_cv=reg_cv_ret
            reg_ret_opt=reg_opt_here
        else:
            reg_ret_all=np.concatenate([reg_ret_all, reg_obj_ret])
            reg_ret_mc=np.concatenate([reg_ret_mc, reg_mc_ret])
            reg_ret_cv=np.concatenate([reg_ret_cv, reg_cv_ret])
            reg_ret_opt=np.concatenate([reg_ret_opt, reg_opt_here])
        
        # ---- Classifier baseline ----
        X_inst_tr=np.array([features(i) for i in tr_idx], dtype=np.float32)
        clf=GBC(max_leaf_nodes=31, max_iter=300,
            learning_rate=0.05, min_samples_leaf=15, random_state=seed)
        clf.fit(X_inst_tr, y_label[tr_idx])
        X_inst_te=np.array([features(i) for i in te_idx], dtype=np.float32)
        pred=clf.predict(X_inst_te)
        
        clf_obj_ret=[]; clf_mc_ret=[]; clf_cv_ret=[]
        clf_opt_here=[]
        for k in range(len(te_idx)):
            p=pred[k]; a_true=y_label[te_idx[k]]
            true_obj=all_obj[te_idx[k], a_true]/1e6
            true_mc=all_mc[te_idx[k], a_true]/1e6
            true_cv=all_cv[te_idx[k], a_true]/1e6
            clf_opt_here.append(true_obj)
            if np.isfinite(all_obj[te_idx[k], p]):
                clf_obj_ret.append(all_obj[te_idx[k], p]/1e6 - true_obj)
                clf_mc_ret.append(all_mc[te_idx[k], p]/1e6 - true_mc)
                clf_cv_ret.append(all_cv[te_idx[k], p]/1e6 - true_cv)
            else:
                clf_obj_ret.append(0.0); clf_mc_ret.append(0.0); clf_cv_ret.append(0.0)
        
        clf_obj_ret=np.array(clf_obj_ret)
        clf_mc_ret=np.array(clf_mc_ret)
        clf_cv_ret=np.array(clf_cv_ret)
        clf_opt_here=np.array(clf_opt_here)
        
        clf_acc_all.append(np.sum(pred==y_label[te_idx])/len(te_idx))
        clf_obj_all.append(clf_obj_ret.mean())
        clf_mc_all.append(clf_mc_ret.mean())
        clf_cv_all.append(clf_cv_ret.mean())
        
        if clf_ret_all is None:
            clf_ret_all=clf_obj_ret; clf_ret_mc=clf_mc_ret; clf_ret_cv=clf_cv_ret
            clf_ret_opt=clf_opt_here
        else:
            clf_ret_all=np.concatenate([clf_ret_all, clf_obj_ret])
            clf_ret_mc=np.concatenate([clf_ret_mc, clf_mc_ret])
            clf_ret_cv=np.concatenate([clf_ret_cv, clf_cv_ret])
            clf_ret_opt=np.concatenate([clf_ret_opt, clf_opt_here])
        
    print("seed %d done: reg_acc=%.4f clf_acc=%.4f" % (seed, reg_acc_all[-1], clf_acc_all[-1]), flush=True)

reg_acc_all=np.array(reg_acc_all)
reg_obj_all=np.array(reg_obj_all)
reg_mc_all=np.array(reg_mc_all)
reg_cv_all=np.array(reg_cv_all)
clf_acc_all=np.array(clf_acc_all)
clf_obj_all=np.array(clf_obj_all)
clf_mc_all=np.array(clf_mc_all)
clf_cv_all=np.array(clf_cv_all)

# Build results dict
reg_acc_ci_low = float(np.percentile(reg_acc_all, 2.5))
reg_acc_ci_high = float(np.percentile(reg_acc_all, 97.5))
reg_obj_ci_low = float(np.percentile(reg_obj_all, 2.5))
reg_obj_ci_high = float(np.percentile(reg_obj_all, 97.5))
clf_acc_ci_low = float(np.percentile(clf_acc_all, 2.5))
clf_acc_ci_high = float(np.percentile(clf_acc_all, 97.5))
clf_obj_ci_low = float(np.percentile(clf_obj_all, 2.5))
clf_obj_ci_high = float(np.percentile(clf_obj_all, 97.5))

# Share of optimum: use the per-instance optimum value
reg_obj_share_mean = float((reg_ret_all/reg_ret_opt).mean()*100)
reg_obj_share_p90 = float(np.percentile(reg_ret_all/reg_ret_opt, 90)*100)
reg_obj_share_max = float((reg_ret_all/reg_ret_opt).max()*100)

clf_obj_share_mean = float((clf_ret_all/clf_ret_opt).mean()*100)
clf_obj_share_p90 = float(np.percentile(clf_ret_all/clf_ret_opt, 90)*100)
clf_obj_share_max = float((clf_ret_all/clf_ret_opt).max()*100)

n_ties = int(d.get('n_ties', 0))
tie_counts = np.array(d.get('tie_counts', []))
n_ties = n_ties or int(np.sum(tie_counts > 0))

s=dict(
    total_instances=N,
    n_folds=6,
    seeds=seeds,
    n_features=11,
    n_classes=N_CLASSES,
    split="6 seeds x 6-fold CV (36 folds, 80 test per fold) over 480 instances",
    reg_acc_mean=float(reg_acc_all.mean()),
    reg_acc_std=float(reg_acc_all.std()),
    reg_acc_ci_low=reg_acc_ci_low,
    reg_acc_ci_high=reg_acc_ci_high,
    reg_obj_mean=float(reg_obj_all.mean()),
    reg_obj_p90=float(np.percentile(reg_obj_all, 90)),
    reg_obj_max=float(reg_obj_all.max()),
    reg_obj_ci_low=reg_obj_ci_low,
    reg_obj_ci_high=reg_obj_ci_high,
    reg_obj_share_mean=reg_obj_share_mean,
    reg_obj_share_p90=reg_obj_share_p90,
    reg_obj_share_max=reg_obj_share_max,
    reg_mc_mean=float(reg_mc_all.mean()),
    reg_mc_p90=float(np.percentile(reg_mc_all, 90)),
    reg_mc_max=float(reg_mc_all.max()),
    reg_cv_mean=float(reg_cv_all.mean()),
    reg_cv_p90=float(np.percentile(reg_cv_all, 90)),
    reg_cv_max=float(reg_cv_all.max()),
    clf_acc_mean=float(clf_acc_all.mean()),
    clf_acc_std=float(clf_acc_all.std()),
    clf_acc_ci_low=clf_acc_ci_low,
    clf_acc_ci_high=clf_acc_ci_high,
    clf_obj_mean=float(clf_obj_all.mean()),
    clf_obj_p90=float(np.percentile(clf_obj_all, 90)),
    clf_obj_max=float(clf_obj_all.max()),
    clf_obj_ci_low=clf_obj_ci_low,
    clf_obj_ci_high=clf_obj_ci_high,
    clf_obj_share_mean=clf_obj_share_mean,
    clf_obj_share_p90=clf_obj_share_p90,
    clf_obj_share_max=clf_obj_share_max,
    clf_mc_mean=float(clf_mc_all.mean()),
    clf_mc_p90=float(np.percentile(clf_mc_all, 90)),
    clf_mc_max=float(clf_mc_all.max()),
    clf_cv_mean=float(clf_cv_all.mean()),
    clf_cv_p90=float(np.percentile(clf_cv_all, 90)),
    clf_cv_max=float(clf_cv_all.max()),
    n_ties=n_ties,
    tie_counts_min=int(tie_counts.min()) if len(tie_counts) else 0,
    tie_counts_max=int(tie_counts.max()) if len(tie_counts) else 0,
    tie_counts_mean=float(tie_counts.mean()) if len(tie_counts) else 0.0,
    train_obj_mean=float(opt_mean),
    train_obj_max=float(opt_max),
    finite_cells=int(np.isfinite(all_obj).sum()),
    total_cells=int(all_obj.size),
    free_count=int(np.sum(y_label==FREE)),
    free_pct=float(np.sum(y_label==FREE)/N*100),
    seed=20261206,
    cost_matrix_shape=all_obj.shape,
)

print("\n=== RESULTS ===\n")
print(json.dumps(s, indent=2))
print("\nDONE", flush=True)
np.save("results/e_ml_cv.npy", s)
print("Saved results/e_ml_cv.npy")
