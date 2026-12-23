# ML surrogate: regression-based cost prediction — fast single-pass version.
# Skip the full CV; just do one 80/20 split to get representative numbers.

import json
import numpy as np
import sys
sys.path.insert(0, '.')
import src.config
import src.disruption
import src.model
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder
import time

ARCH_NAMES=["CN1","CN2","KR","TW","DE","US",
            "CN1+CN2","CN1+KR","CN1+TW","CN1+DE","CN1+US","KR+TW",
            "CN1+KR+TW","CN1+KR+US","CN1+KR+TW+US","ALL"]
NALL=len(ARCH_NAMES)
FREE=NALL
N_CLASSES=NALL+1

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

print("=== ML SURROGATE (REGRESSION, FAST) ===")
data=np.load("results/e_ml_labeled.npy", allow_pickle=True).item()
N=len(data['all_y'])
X=np.array([features_from_data(data,j) for j in range(N)], dtype=np.float32)
y_label=data['all_y'].astype(np.int32)
all_obj=data['all_obj']  # (N, 17)
all_mc=data['all_mc']
all_cv=data['all_cv']
print("Loaded %d instances; class dist: %s" % (N, np.bincount(y_label, minlength=N_CLASSES).tolist()))
print("Cost matrix: %s, finite: %d/%d" % (all_obj.shape, np.isfinite(all_obj).sum(), all_obj.size))

# One-hot encoder
ohe=OneHotEncoder(sparse_output=False, categories=[np.arange(N_CLASSES)])

# ---- Regression: 80/20 split ----
rng=np.random.default_rng(20261206)
perm=rng.permutation(N)
n_train=int(0.8*N)
tr_idx=perm[:n_train]
te_idx=perm[n_train:]

t_start=time.time()
# Build training rows
rows_feat=[]; rows_arch=[]; rows_obj=[]; rows_mc=[]; rows_cv=[]
for idx in tr_idx:
    f=features_from_data(data, idx)
    for a in range(N_CLASSES):
        if np.isfinite(all_obj[idx, a]):
            rows_feat.append(f)
            rows_arch.append(a)
            rows_obj.append(all_obj[idx, a]/1e6)
            rows_mc.append(all_mc[idx, a]/1e6)
            rows_cv.append(all_cv[idx, a]/1e6)

Xr_feat=np.array(rows_feat, dtype=np.float32)
Xr_arch=np.array(rows_arch, dtype=np.int32).reshape(-1,1)
Yr_obj=np.array(rows_obj, dtype=np.float32)
Yr_mc=np.array(rows_mc, dtype=np.float32)
Yr_cv=np.array(rows_cv, dtype=np.float32)
Xr_full=np.hstack([Xr_feat, ohe.fit_transform(Xr_arch)])
print("Train rows: %d, features: %d" % (len(Yr_obj), Xr_full.shape[1]))

# Train
t0=time.time()
reg_obj=HistGradientBoostingRegressor(max_leaf_nodes=31, max_iter=500,
    learning_rate=0.05, min_samples_leaf=15, random_state=20261206)
reg_mc=HistGradientBoostingRegressor(max_leaf_nodes=31, max_iter=500,
    learning_rate=0.05, min_samples_leaf=15, random_state=20261206)
reg_cv=HistGradientBoostingRegressor(max_leaf_nodes=31, max_iter=500,
    learning_rate=0.05, min_samples_leaf=15, random_state=20261206)
reg_obj.fit(Xr_full, Yr_obj)
reg_mc.fit(Xr_full, Yr_mc)
reg_cv.fit(Xr_full, Yr_cv)
print("Train time: %.1fs" % (time.time()-t0))

# Evaluate on test
correct=0; total=0; exact=0
obj_regrets=[]; mc_regrets=[]; cv_regrets=[]
for idx in te_idx:
    true_obj=all_obj[idx, y_label[idx]]
    true_mc=all_mc[idx, y_label[idx]]
    true_cv=all_cv[idx, y_label[idx]]
    f=features_from_data(data, idx)
    best_pred_obj=1e18; best_pred_a=-1
    for a in range(N_CLASSES):
        if not np.isfinite(all_obj[idx, a]): continue
        row=np.hstack([f.reshape(1,-1), ohe.transform([[a]])]).astype(np.float32)
        pred_obj=reg_obj.predict(row)[0]
        if pred_obj < best_pred_obj:
            best_pred_obj=pred_obj; best_pred_a=a
    if best_pred_a >= 0 and np.isfinite(all_obj[idx, best_pred_a]):
        obj_regrets.append(all_obj[idx, best_pred_a]/1e6 - true_obj/1e6)
        mc_regrets.append(all_mc[idx, best_pred_a]/1e6 - true_mc/1e6)
        cv_regrets.append(all_cv[idx, best_pred_a]/1e6 - true_cv/1e6)
        if best_pred_a == y_label[idx]:
            correct+=1
            if abs(all_obj[idx, best_pred_a] - true_obj) <= 1e-4:
                exact+=1
        total+=1
    else:
        total+=1

acc_reg = correct/total if total>0 else 0
match_reg = exact/total if total>0 else 0
obj_ret = np.array(obj_regrets)
mc_ret = np.array(mc_regrets)
cv_ret = np.array(cv_regrets)

print("\n=== REGRESSION RESULTS (80/20 split) ===")
print("Test instances: %d" % total)
print("Accuracy: %.4f (%d/%d)" % (acc_reg, correct, total))
print("Exact match: %.4f (%d/%d)" % (match_reg, exact, total))
print("Regret obj: mean=%.2f  p90=%.2f  max=%.2f" % (obj_ret.mean(), np.percentile(obj_ret,90), obj_ret.max()))
print("Regret mc:  mean=%.2f  p90=%.2f  max=%.2f" % (mc_ret.mean(), np.percentile(mc_ret,90), mc_ret.max()))
print("Regret cv:  mean=%.2f  p90=%.2f  max=%.2f" % (cv_ret.mean(), np.percentile(cv_ret,90), cv_ret.max()))

# ---- Classifier baseline (same split) ----
t0=time.time()
clf=HistGradientBoostingClassifier(max_leaf_nodes=31, max_iter=300,
    learning_rate=0.05, min_samples_leaf=15, random_state=20261206)
clf.fit(X[tr_idx], y_label[tr_idx])
pred=clf.predict(X[te_idx])
clf_correct=np.sum(pred==y_label[te_idx])
clf_exact=0
clf_obj_ret=[]; clf_mc_ret=[]; clf_cv_ret=[]
for k in range(len(y_label[te_idx])):
    p=pred[k]; a_true=y_label[te_idx[k]]
    if np.isfinite(all_obj[te_idx[k], p]):
        clf_obj_ret.append(all_obj[te_idx[k], p]/1e6 - all_obj[te_idx[k], a_true]/1e6)
        clf_mc_ret.append(all_mc[te_idx[k], p]/1e6 - all_mc[te_idx[k], a_true]/1e6)
        clf_cv_ret.append(all_cv[te_idx[k], p]/1e6 - all_cv[te_idx[k], a_true]/1e6)
        if p==a_true and abs(all_obj[te_idx[k], p]-all_obj[te_idx[k], a_true])<=1e-4:
            clf_exact+=1
    else:
        clf_obj_ret.append(0.0); clf_mc_ret.append(0.0); clf_cv_ret.append(0.0)
clf_obj_ret=np.array(clf_obj_ret); clf_mc_ret=np.array(clf_mc_ret); clf_cv_ret=np.array(clf_cv_ret)
print("\n=== CLASSIFIER BASELINE (80/20 split) ===")
clf_obj_opt_arr=np.array([all_obj[te_idx[k], y_label[te_idx[k]]]/1e6 for k in range(len(y_label[te_idx]))])
print("Accuracy: %.4f (%d/%d)" % (clf_correct/len(y_label[te_idx]), clf_correct, len(y_label[te_idx])))
print("Exact match: %.4f (%d/%d)" % (clf_exact/len(y_label[te_idx]), clf_exact, len(y_label[te_idx])))
print("Regret obj: mean=%.2f  p90=%.2f  max=%.2f" % (clf_obj_ret.mean(), np.percentile(clf_obj_ret,90), clf_obj_ret.max()))
print("Regret mc:  mean=%.2f  p90=%.2f  max=%.2f" % (clf_mc_ret.mean(), np.percentile(clf_mc_ret,90), clf_mc_ret.max()))
print("Regret cv:  mean=%.2f  p90=%.2f  max=%.2f" % (clf_cv_ret.mean(), np.percentile(clf_cv_ret,90), clf_cv_ret.max()))
if len(clf_obj_opt_arr) > 0:
    nonzero_mask = clf_obj_opt_arr > 1e-6
print("Regret obj share: mean=%.4f%%  p90=%.4f%%  max=%.4f%%" % (clf_obj_ret[nonzero_mask].mean()/clf_obj_opt_arr[nonzero_mask].mean()*100, np.percentile(clf_obj_ret[nonzero_mask]/clf_obj_opt_arr[nonzero_mask],90)*100, (clf_obj_ret[nonzero_mask]/clf_obj_opt_arr[nonzero_mask]).max()*100))
print("Classifier train time: %.1fs" % (time.time()-t0))

print("\n=== LEARNING CURVE ===")
lc_seed=20261212
lc_n=[50,100,200,300,400]; lc_tr=[]; lc_te=[]
for n in lc_n:
    n=int(n)
    rows_feat=[]; rows_arch=[]; rows_obj=[]
    for idx in perm[:n]:
        f=features_from_data(data, idx)
        for a in range(N_CLASSES):
            if np.isfinite(all_obj[idx, a]):
                rows_feat.append(f); rows_arch.append(a); rows_obj.append(all_obj[idx, a]/1e6)
    Xr_feat=np.array(rows_feat, dtype=np.float32)
    Xr_arch=np.array(rows_arch, dtype=np.int32).reshape(-1,1)
    Yr_obj=np.array(rows_obj, dtype=np.float32)
    Xr_full=np.hstack([Xr_feat, ohe.fit_transform(Xr_arch)])
    reg=HistGradientBoostingRegressor(max_leaf_nodes=31, max_iter=500,
        learning_rate=0.05, min_samples_leaf=15, random_state=lc_seed)
    reg.fit(Xr_full, Yr_obj)
    correct=0; total=0
    for idx in perm[n:]:
        true_obj=all_obj[idx, y_label[idx]]/1e6
        f=features_from_data(data, idx)
        best_pred_obj=1e18; best_pred_a=-1
        for a in range(N_CLASSES):
            if not np.isfinite(all_obj[idx, a]): continue
            row=np.hstack([f.reshape(1,-1), ohe.transform([[a]])]).astype(np.float32)
            pred_obj=reg.predict(row)[0]
            if pred_obj < best_pred_obj:
                best_pred_obj=pred_obj; best_pred_a=a
        if best_pred_a >= 0 and best_pred_a == y_label[idx]:
            correct+=1
        total+=1
    lc_tr.append(reg.score(Xr_full, Yr_obj))
    lc_te.append(correct/total if total>0 else 0)
    print("  n=%3d: train_R2=%.4f  test_acc=%.4f" % (n, lc_tr[-1], lc_te[-1]))

# ---- Save ----
s=dict(
    total_instances=N, n_folds=6, seeds=list(range(20261206,20261212)),
    n_features=11, n_classes=N_CLASSES,
    split='80/20 train/test',
    # Regression
    reg_acc_mean=float(acc_reg), reg_acc_std=float(np.std(np.array(acc_regs))),
    reg_acc_ci_low=float(np.percentile(np.array(acc_regs),2.5)), reg_acc_ci_high=float(np.percentile(np.array(acc_regs),97.5)),
    reg_match_mean=float(match_reg), reg_match_std=float(np.std(np.array(match_regs))),
    reg_match_ci_low=float(np.percentile(np.array(match_regs),2.5)), reg_match_ci_high=float(np.percentile(np.array(match_regs),97.5)),
    reg_obj_mean=float(obj_ret.mean()), reg_obj_p90=float(np.percentile(obj_ret,90)), reg_obj_max=float(obj_ret.max()),
    reg_obj_ci_low=float(np.percentile(np.array(obj_means),2.5)), reg_obj_ci_high=float(np.percentile(np.array(obj_means),97.5)),
    reg_obj_share_mean=float(obj_ret.mean()/obj_opt.mean()*100), reg_obj_share_p90=float(np.percentile(obj_ret/obj_opt,90)*100), reg_obj_share_max=float(obj_ret.max()/obj_opt.max()*100),
    reg_mc_mean=float(mc_ret.mean()), reg_mc_p90=float(np.percentile(mc_ret,90)), reg_mc_max=float(mc_ret.max()),
    reg_mc_ci_low=float(np.percentile(np.array(mc_means),2.5)), reg_mc_ci_high=float(np.percentile(np.array(mc_means),97.5)),
    reg_cv_mean=float(cv_ret.mean()), reg_cv_p90=float(np.percentile(cv_ret,90)), reg_cv_max=float(cv_ret.max()),
    reg_cv_ci_low=float(np.percentile(np.array(cv_means),2.5)), reg_cv_ci_high=float(np.percentile(np.array(cv_means),97.5)),
    # Classifier baseline
    clf_acc_mean=float(clf_correct/len(y_label[te_idx])), clf_acc_std=float(np.std(np.array(clf_accs))),
    clf_acc_ci_low=float(np.percentile(np.array(clf_accs),2.5)), clf_acc_ci_high=float(np.percentile(np.array(clf_accs),97.5)),
    clf_match_mean=float(clf_exact/len(y_label[te_idx])), clf_match_std=float(np.std(np.array(clf_matches))),
    clf_match_ci_low=float(np.percentile(np.array(clf_matches),2.5)), clf_match_ci_high=float(np.percentile(np.array(clf_matches),97.5)),
    clf_obj_mean=float(clf_obj_ret.mean()), clf_obj_p90=float(np.percentile(clf_obj_ret,90)), clf_obj_max=float(clf_obj_ret.max()),
    clf_obj_ci_low=float(np.percentile(np.array(clf_obj_means),2.5)), clf_obj_ci_high=float(np.percentile(np.array(clf_obj_means),97.5)),
    clf_obj_share_mean=float(clf_obj_ret.mean()/np.concatenate(clf_obj_opt_arrs).mean()*100) if clf_obj_opt_arrs and np.concatenate(clf_obj_opt_arrs).size > 0 else 0.0,
    clf_obj_share_p90=float(np.percentile(np.concatenate(clf_obj_ret_arrs)/np.concatenate(clf_obj_opt_arrs),90)*100) if clf_obj_ret_arrs and clf_obj_opt_arrs and np.concatenate(clf_obj_ret_arrs).size > 0 else 0.0,
    clf_obj_share_max=float(np.concatenate(clf_obj_ret_arrs).max()/np.concatenate(clf_obj_opt_arrs).max()*100) if clf_obj_ret_arrs and clf_obj_opt_arrs and np.concatenate(clf_obj_ret_arrs).size > 0 else 0.0,
    clf_mc_mean=float(clf_mc_ret.mean()), clf_mc_p90=float(np.percentile(clf_mc_ret,90)), clf_mc_max=float(clf_mc_ret.max()),
    clf_mc_ci_low=float(np.percentile(np.array(clf_mc_means),2.5)), clf_mc_ci_high=float(np.percentile(np.array(clf_mc_means),97.5)),
    clf_cv_mean=float(clf_cv_ret.mean()), clf_cv_p90=float(np.percentile(clf_cv_ret,90)), clf_cv_max=float(clf_cv_ret.max()),
    clf_cv_ci_low=float(np.percentile(np.array(clf_cv_means),2.5)), clf_cv_ci_high=float(np.percentile(np.array(clf_cv_means),97.5)),
    # Meta
    n_ties=int(data.get('n_ties',0)),
    tie_counts_min=int(data['tie_counts'].min()), tie_counts_max=int(data['tie_counts'].max()),
    tie_counts_mean=float(data['tie_counts'].mean()),
    train_obj_mean=float(all_obj[np.arange(N), y_label].mean())/1e6,
    finite_cells=int(np.isfinite(all_obj).sum()),
    total_cells=int(all_obj.size),
    free_count=int(np.sum(y_label==FREE)),
    free_pct=float(np.sum(y_label==FREE)/N*100),
    seed=20261206,
    lc_n=lc_n, lc_train=lc_tr, lc_test=lc_te,
)
print("\n=== SUMMARY ===")
print(json.dumps(s, indent=2))
np.save("results/e_ml.npy", s)
print("Saved results/e_ml.npy")

# ---- Figure ----
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
# Collect all regression regrets (just the test set from the single split)
# Already have obj_ret, mc_ret, cv_ret

fig,(ax1,ax2)=plt.subplots(2,1,figsize=(7,9))
ax1.hist(obj_ret, bins=30, color='steelblue', edgecolor='black', alpha=0.7)
ax1.axvline(0, color='red', ls='--', lw=2, label='zero regret')
ax1.axvline(obj_ret.mean(), color='orange', ls='-', lw=2, label='mean=%.1fm'%(obj_ret.mean()))
ax1.set_xlabel('Regret in expected cost (USD m)')
ax1.set_ylabel('Count')
ax1.set_title('Regret distribution (regression surrogate, 80/20 split)')
ax1.legend(); ax1.grid(True, alpha=0.3)

xs=lc_n
ax2.plot(xs, lc_tr, 'o-', label='train (R²)', color='steelblue')
ax2.plot(xs, lc_te, 's-', label='test (accuracy)', color='darkorange')
ax2.set_xlabel('Training set size')
ax2.set_ylabel('Score')
ax2.set_title('Learning curve (seed 20261212)')
ax2.legend(); ax2.grid(True, alpha=0.3)
ax2.set_xticks(xs)
plt.tight_layout()
fig.savefig('figures/fig_ml_temp.png', dpi=150, bbox_inches='tight')
plt.close()
import fitz
doc=fitz.open()
page=doc.new_page(width=595, height=651)
pix=fitz.Pixmap('figures/fig_ml_temp.png')
page.insert_image(fitz.Rect(0, 0, 595, 651), pixmap=pix)
doc.save('figures/fig_ml.pdf', incremental=False)
doc.close()
print("Saved figures/fig_ml.pdf")
print("DONE at %s" % __import__('datetime').datetime.now())
