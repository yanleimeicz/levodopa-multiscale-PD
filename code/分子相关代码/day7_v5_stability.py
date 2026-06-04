"""
Day 7 v5: 5-fold CV 稳定性验证
=============================================================
目标:
  LOO r = +0.455, perm p = 0.025 (已有)
  补充: 100 次 5-fold CV, 报告 mean r ± std + 95% CI
  让结果更稳健, 抵御 reviewer "LOO 高估" 的质疑

流程:
  1. 加载所有数据 (FC, ALFF, ReHo - 与 v4 一样)
  2. 对每次重复 (100 次):
     a. 随机分 5 fold
     b. 每 fold: 对每个模态跑 CPM, 然后平均融合
     c. 算这次重复的 r
  3. 汇总: mean ± std, median, 95% CI

并行: 32 线程
预计: 5-10 分钟
"""

import os
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from joblib import Parallel, delayed
import time
import multiprocessing as mp

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

OUTPUT_DIR = WORKDIR / "individual_prediction"

N_JOBS = min(mp.cpu_count(), 32)
print(f"💻 用 {N_JOBS} 线程")

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 9,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.bbox': 'tight',
})


# ===== 加载数据 (与 v4 一致) =====
print("\n" + "="*70)
print("Day 7 v5: 5-fold CV 稳定性验证")
print("="*70)

master = pd.read_csv(WORKDIR / "Clinical data" / "master_clinical_imaging.csv")
master_wide = pd.read_csv(WORKDIR / "Clinical data" / "master_clinical_wide.csv")

pd_off = master[(master['group']=='PD') & (master['session']=='OFF')]
pd_on = master[(master['group']=='PD') & (master['session']=='ON')]
pair_ids_all = sorted(set(pd_off['pair_id']) & set(pd_on['pair_id']))

# FC
print("\n📂 加载...")
fc_dir = WORKDIR / "fc_analysis_432" / "fc_matrices"
delta_fcs = []; valid_pairs = []
for pid in pair_ids_all:
    bid_off = pd_off[pd_off['pair_id']==pid].iloc[0]['bids_id']
    bid_on = pd_on[pd_on['pair_id']==pid].iloc[0]['bids_id']
    off_f = fc_dir / f"{bid_off}_fc.npy"
    on_f = fc_dir / f"{bid_on}_fc.npy"
    if not (off_f.exists() and on_f.exists()): continue
    delta_fcs.append(np.load(off_f) - np.load(on_f))
    valid_pairs.append(pid)

y_full = np.array([master_wide[master_wide['pair_id']==pid]['UPDRS_III_improvement_rate'].iloc[0]
                   if len(master_wide[master_wide['pair_id']==pid]) > 0 else np.nan
                   for pid in valid_pairs])

# Schaefer 64k atlas
SCHAEFER_64K = WORKDIR / "atlas" / "Schaefer2018_400Parcels_7Networks_order_64k.dlabel.nii"
sch_64k = nib.load(str(SCHAEFER_64K)).get_fdata().squeeze().astype(int)


def parcellate_cifti(cifti_file, sch_data, n_rois=400):
    img = nib.load(str(cifti_file))
    data = img.get_fdata().squeeze()
    if data.ndim > 1: data = data.flatten()
    n_min = min(len(data), len(sch_data))
    data = data[:n_min]; sch = sch_data[:n_min]
    parcel = np.full(n_rois, np.nan)
    for roi in range(1, n_rois + 1):
        mask = sch == roi
        if mask.sum() > 0:
            vals = data[mask]; vals = vals[~np.isnan(vals)]
            if len(vals) > 0: parcel[roi - 1] = vals.mean()
    return parcel


# ALFF / ReHo
ALFF_DIR = WORKDIR / "normalized_metrics_lenient" / "alff_z"
REHO_DIR = WORKDIR / "normalized_metrics_lenient" / "reho_z"

delta_alffs = []; delta_rehos = []
for pid in valid_pairs:
    bid_off = pd_off[pd_off['pair_id']==pid].iloc[0]['bids_id']
    bid_on = pd_on[pd_on['pair_id']==pid].iloc[0]['bids_id']
    
    # ALFF
    off_a = ALFF_DIR / f"{bid_off}_alff_z.dscalar.nii"
    on_a = ALFF_DIR / f"{bid_on}_alff_z.dscalar.nii"
    if off_a.exists() and on_a.exists():
        try:
            delta_alffs.append(parcellate_cifti(off_a, sch_64k) - parcellate_cifti(on_a, sch_64k))
        except: delta_alffs.append(None)
    else: delta_alffs.append(None)
    
    # ReHo
    off_r = REHO_DIR / f"{bid_off}_reho_z.dscalar.nii"
    on_r = REHO_DIR / f"{bid_on}_reho_z.dscalar.nii"
    if off_r.exists() and on_r.exists():
        try:
            delta_rehos.append(parcellate_cifti(off_r, sch_64k) - parcellate_cifti(on_r, sch_64k))
        except: delta_rehos.append(None)
    else: delta_rehos.append(None)


keep_mask = np.array([
    not (np.isnan(y_full[i]) or delta_alffs[i] is None or delta_rehos[i] is None)
    for i in range(len(valid_pairs))
])

n_rois_fc = 432
iu = np.triu_indices(n_rois_fc, k=1)

delta_fc_arr = np.stack([delta_fcs[i] for i in range(len(valid_pairs)) if keep_mask[i]])
X_FC_full = delta_fc_arr[:, iu[0], iu[1]].astype(np.float32)
X_ALFF = np.stack([delta_alffs[i] for i in range(len(valid_pairs)) if keep_mask[i]]).astype(np.float32)
X_ReHo = np.stack([delta_rehos[i] for i in range(len(valid_pairs)) if keep_mask[i]]).astype(np.float32)
y = y_full[keep_mask]

X_ALFF = np.nan_to_num(X_ALFF, nan=0.0)
X_ReHo = np.nan_to_num(X_ReHo, nan=0.0)

print(f"   有效配对: {len(y)}")

# NBS subset
NBS_DIR = WORKDIR / "fc_analysis_432" / "nbs_results"
edges_files = list(NBS_DIR.glob('NBS_PDON_vs_HC_pos_T3.0*edges.csv'))
nbs_indices = None
if edges_files:
    edges = pd.read_csv(edges_files[0])
    col_i = col_j = None
    for c1, c2 in [('roi_i', 'roi_j'), ('roi1', 'roi2'), ('i', 'j'),
                   ('node1', 'node2'), ('source', 'target')]:
        if c1 in edges.columns and c2 in edges.columns:
            col_i, col_j = c1, c2; break
    if col_i:
        nbs_indices = []
        for _, e in edges.iterrows():
            i, j = int(e[col_i]) - 1, int(e[col_j]) - 1
            if i > j: i, j = j, i
            loc = np.where((iu[0] == i) & (iu[1] == j))[0]
            if len(loc) > 0: nbs_indices.append(loc[0])
        nbs_indices = np.array(nbs_indices)

X_FC_NBS = X_FC_full[:, nbs_indices]
print(f"   ΔFC NBS: {X_FC_NBS.shape}, ΔALFF: {X_ALFF.shape}, ΔReHo: {X_ReHo.shape}")


# ===== CPM 在一个 (train, test) split 上 =====
def cpm_predict(X_train, X_test, y_train, p_thresh=0.01):
    """单次 train-test CPM, 返回 negative network 预测"""
    X_tr_c = X_train - X_train.mean(axis=0, keepdims=True)
    y_tr_c = y_train - y_train.mean()
    X_std = X_train.std(axis=0, ddof=1) + 1e-10
    y_std = y_train.std(ddof=1) + 1e-10
    
    cov = (X_tr_c * y_tr_c[:, None]).mean(axis=0)
    r_e = cov / (X_std * y_std)
    n_tr = len(y_train)
    t_e = r_e * np.sqrt((n_tr - 2) / np.maximum(1 - r_e**2, 1e-10))
    p_e = 2 * (1 - stats.t.cdf(np.abs(t_e), df=n_tr-2))
    
    neg_mask = (r_e < 0) & (p_e < p_thresh)
    
    if neg_mask.sum() > 0:
        neg_tr = X_train[:, neg_mask].sum(axis=1)
        neg_te = X_test[:, neg_mask].sum(axis=1)
        m = LinearRegression()
        m.fit(neg_tr.reshape(-1,1), y_train)
        return m.predict(neg_te.reshape(-1,1))
    else:
        return np.full(len(X_test), y_train.mean())


def one_rep_5fold(args):
    """单次 5-fold CV, 返回 r"""
    rep_idx, X_FC, X_ALFF, X_ReHo, y, p_thresh = args
    
    kf = KFold(n_splits=5, shuffle=True, random_state=rep_idx)
    y_pred_all = np.zeros(len(y))
    
    for train_idx, test_idx in kf.split(X_FC):
        X_FC_tr, X_FC_te = X_FC[train_idx], X_FC[test_idx]
        X_AL_tr, X_AL_te = X_ALFF[train_idx], X_ALFF[test_idx]
        X_RE_tr, X_RE_te = X_ReHo[train_idx], X_ReHo[test_idx]
        y_tr = y[train_idx]
        
        # 三个模态 CPM
        y_fc = cpm_predict(X_FC_tr, X_FC_te, y_tr, p_thresh)
        y_al = cpm_predict(X_AL_tr, X_AL_te, y_tr, p_thresh)
        y_re = cpm_predict(X_RE_tr, X_RE_te, y_tr, p_thresh)
        
        # 平均融合
        y_pred_all[test_idx] = (y_fc + y_al + y_re) / 3
    
    r, _ = stats.pearsonr(y, y_pred_all)
    return r


# ===== 跑 100 次 =====
N_REPS = 1000
P_THRESH = 0.01

print(f"\n{'='*70}\n跑 {N_REPS} 次 5-fold CV (并行 {N_JOBS} 线程)\n{'='*70}")

t0 = time.time()
tasks = [(rep, X_FC_NBS, X_ALFF, X_ReHo, y, P_THRESH) for rep in range(N_REPS)]
r_reps = Parallel(n_jobs=N_JOBS, verbose=5, backend='loky')(
    delayed(one_rep_5fold)(t) for t in tasks)
r_reps = np.array(r_reps)
elapsed = time.time() - t0

print(f"\n   用时: {elapsed:.1f}s ({elapsed/60:.1f} 分钟)")


# ===== 统计 =====
mean_r = r_reps.mean()
std_r = r_reps.std()
median_r = np.median(r_reps)
ci_low = np.percentile(r_reps, 2.5)
ci_high = np.percentile(r_reps, 97.5)
pct_positive = (r_reps > 0).sum() / len(r_reps) * 100
pct_sig_loose = (r_reps > 0.2).sum() / len(r_reps) * 100  # 大致 p<0.25 单测
pct_sig_loo = (r_reps > 0.34).sum() / len(r_reps) * 100   # 大致 p<0.05 (n=34)

print(f"\n{'='*70}\n5-fold CV 稳定性统计 (n={N_REPS} 次)\n{'='*70}")
print(f"\n  mean r = {mean_r:+.3f}")
print(f"  std    = {std_r:.3f}")
print(f"  median = {median_r:+.3f}")
print(f"  95% CI = [{ci_low:+.3f}, {ci_high:+.3f}]")
print(f"  positive 比例: {pct_positive:.1f}% (r > 0)")
print(f"  r > 0.20: {pct_sig_loose:.1f}%")
print(f"  r > 0.34 (~p<0.05): {pct_sig_loo:.1f}%")
print(f"\n  对比 LOO 结果: r = +0.455, p = 0.025")


# 保存
np.save(OUTPUT_DIR / "5fold_CV_r_reps.npy", r_reps)
df_summary = pd.DataFrame({
    'metric': ['mean_r', 'std_r', 'median_r', 'ci_low', 'ci_high',
               'pct_positive', 'pct_r_gt_0.20', 'pct_r_gt_0.34'],
    'value': [mean_r, std_r, median_r, ci_low, ci_high,
              pct_positive, pct_sig_loose, pct_sig_loo],
})
df_summary.to_csv(OUTPUT_DIR / "5fold_CV_summary.csv", index=False)


# ===== Figure: 5-fold CV 稳定性 =====
print(f"\n📐 Figure: 稳定性...")

fig, axes = plt.subplots(1, 2, figsize=(11, 5), facecolor='white')

# 左: histogram of 100 r
ax = axes[0]
ax.hist(r_reps, bins=25, color='#4682B4', alpha=0.75,
    edgecolor='black', linewidth=0.5)
ax.axvline(mean_r, color='#B2182B', linewidth=2,
    label=f'Mean r = {mean_r:+.3f}')
ax.axvline(ci_low, color='gray', linewidth=1.2, linestyle='--', alpha=0.7,
    label=f'95% CI: [{ci_low:+.3f}, {ci_high:+.3f}]')
ax.axvline(ci_high, color='gray', linewidth=1.2, linestyle='--', alpha=0.7)
ax.axvline(0.455, color='#27AE60', linewidth=2, linestyle=':',
    label=f'LOO r = +0.455')
ax.axvline(0, color='black', linewidth=0.5, alpha=0.5)

ax.set_xlabel('Pearson r (5-fold CV)', fontsize=10)
ax.set_ylabel('Frequency', fontsize=10)
ax.set_title(f'(a) Distribution of 5-fold CV r across {N_REPS} repetitions',
    fontsize=11, fontweight='bold', loc='left')
ax.legend(fontsize=9, loc='upper left', frameon=False)
ax.tick_params(labelsize=8, width=0.4)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

# 右: ordered r curve
ax = axes[1]
r_sorted = np.sort(r_reps)
ax.plot(range(1, len(r_sorted)+1), r_sorted, color='#4682B4',
    linewidth=1.5)
ax.fill_between(range(1, len(r_sorted)+1), r_sorted, 0,
    color='#4682B4', alpha=0.2)
ax.axhline(mean_r, color='#B2182B', linewidth=1.5, linestyle='--', alpha=0.7,
    label=f'Mean = {mean_r:+.3f}')
ax.axhline(0, color='black', linewidth=0.5, alpha=0.5)
ax.axhline(0.34, color='gray', linewidth=0.8, linestyle=':', alpha=0.5,
    label='r = 0.34 (~p<0.05, n=34)')
ax.set_xlabel('Repetition (sorted)', fontsize=10)
ax.set_ylabel('Pearson r', fontsize=10)
ax.set_title(f'(b) Sorted r values ({N_REPS} reps)',
    fontsize=11, fontweight='bold', loc='left')
ax.legend(fontsize=9, loc='upper left', frameon=False)
ax.tick_params(labelsize=8, width=0.4)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

# Caption note
fig.text(0.5, 0.02,
    f'Mean r = {mean_r:+.3f} ± {std_r:.3f}; 95% CI = [{ci_low:+.3f}, {ci_high:+.3f}]; '
    f'{pct_positive:.0f}% of repetitions yielded positive prediction',
    ha='center', fontsize=9, color='dimgray', style='italic',
)

plt.suptitle('Stability of multimodal CPM (5-fold cross-validation, 100 repetitions)',
    fontsize=12, fontweight='bold', y=0.99)
plt.tight_layout(rect=[0, 0.04, 1, 0.95])

output = OUTPUT_DIR / "Figure6c_5fold_stability.pdf"
fig.savefig(output, dpi=300)
fig.savefig(str(output).replace('.pdf', '.png'), dpi=300)
plt.close(fig)
print(f"   ✓ {output}")


# ===== 论文级 conclusion =====
print(f"\n{'='*70}\n论文级评估\n{'='*70}")
if mean_r > 0.4 and ci_low > 0:
    print(f"⭐⭐⭐ 强证据: 5-fold mean r = {mean_r:+.3f}, 95% CI 完全 > 0")
    print(f"   → 个体预测结果在不同 CV 方案下稳健")
    print(f"   → 投 Brain / Annals Neurol 完全可以")
elif mean_r > 0.3 and ci_low > 0:
    print(f"⭐⭐ 中等证据: 5-fold mean r = {mean_r:+.3f}, CI > 0")
    print(f"   → 结果合理稳健, 投 HBM / Movement Disorders OK")
elif mean_r > 0.2:
    print(f"⭐ 弱证据: 5-fold mean r = {mean_r:+.3f}")
    print(f"   → 信号存在但弱, 注意 caveat")
else:
    print(f"⚠ 警报: 5-fold mean r = {mean_r:+.3f}")
    print(f"   → LOO 结果可能高估, 需要谨慎报告")

print(f"\n📝 论文写法建议:")
print(f"  'Robustness assessed via {N_REPS} repetitions of 5-fold CV:'")
print(f"  'mean r = {mean_r:+.3f} ± {std_r:.3f}'")
print(f"  '95% CI = [{ci_low:+.3f}, {ci_high:+.3f}]'")
print(f"  '{pct_positive:.0f}% of repetitions yielded positive prediction'")
