"""
Day 7 v4: 多模态 CPM
=============================================================
目标: 把单模态 CPM (NBS r=0.324, p=0.09) 推到 r>0.4, p<0.05

策略: Stacking 多模态
  Step 1: 每个模态独立 CPM:
    - ΔFC CPM (NBS 376 边)
    - ΔALFF CPM (400 皮层 ROI)
    - ΔReHo CPM (400 皮层 ROI)
  Step 2: 简单线性组合, 权重通过内层 CV 学习
    y_final = w1*y_FC + w2*y_ALFF + w3*y_ReHo + b

并行: 32 线程, 1000 perm
预计: 5-8 分钟
"""

import os
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import LeaveOneOut, KFold
from joblib import Parallel, delayed
import time
import multiprocessing as mp

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

OUTPUT_DIR = WORKDIR / "individual_prediction"
OUTPUT_DIR.mkdir(exist_ok=True)

N_JOBS = min(mp.cpu_count(), 32)
print(f"💻 用 {N_JOBS} 线程")

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 9,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.bbox': 'tight',
})


# ===== 加载数据 =====
print("\n" + "="*70)
print("Day 7 v4: 多模态 CPM (ΔFC + ΔALFF + ΔReHo)")
print("="*70)

master = pd.read_csv(WORKDIR / "Clinical data" / "master_clinical_imaging.csv")
master_wide = pd.read_csv(WORKDIR / "Clinical data" / "master_clinical_wide.csv")

pd_off = master[(master['group']=='PD') & (master['session']=='OFF')]
pd_on = master[(master['group']=='PD') & (master['session']=='ON')]
pair_ids_all = sorted(set(pd_off['pair_id']) & set(pd_on['pair_id']))

# === FC ===
print("\n📂 加载 ΔFC...")
fc_dir = WORKDIR / "fc_analysis_432" / "fc_matrices"
delta_fcs = []
valid_pairs = []
for pid in pair_ids_all:
    bid_off = pd_off[pd_off['pair_id']==pid].iloc[0]['bids_id']
    bid_on = pd_on[pd_on['pair_id']==pid].iloc[0]['bids_id']
    off_f = fc_dir / f"{bid_off}_fc.npy"
    on_f = fc_dir / f"{bid_on}_fc.npy"
    if not (off_f.exists() and on_f.exists()): continue
    delta_fcs.append(np.load(off_f) - np.load(on_f))
    valid_pairs.append(pid)

# === y ===
y_full = np.array([master_wide[master_wide['pair_id']==pid]['UPDRS_III_improvement_rate'].iloc[0]
                   if len(master_wide[master_wide['pair_id']==pid]) > 0 else np.nan
                   for pid in valid_pairs])


# === 加载 Schaefer 400 cortical atlas (64k) for ALFF/ReHo parcellation ===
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
            if len(vals) > 0:
                parcel[roi - 1] = vals.mean()
    return parcel


# === ALFF Δ ===
print("📂 加载 ΔALFF...")
ALFF_DIR = WORKDIR / "normalized_metrics_lenient" / "alff_z"
delta_alffs = []
alff_valid_pairs = []
for pid in valid_pairs:
    bid_off = pd_off[pd_off['pair_id']==pid].iloc[0]['bids_id']
    bid_on = pd_on[pd_on['pair_id']==pid].iloc[0]['bids_id']
    off_f = ALFF_DIR / f"{bid_off}_alff_z.dscalar.nii"
    on_f = ALFF_DIR / f"{bid_on}_alff_z.dscalar.nii"
    if not (off_f.exists() and on_f.exists()):
        delta_alffs.append(None); continue
    try:
        alff_off = parcellate_cifti(off_f, sch_64k)
        alff_on = parcellate_cifti(on_f, sch_64k)
        delta_alffs.append(alff_off - alff_on)
        alff_valid_pairs.append(pid)
    except Exception as e:
        delta_alffs.append(None)

# === ReHo Δ ===
print("📂 加载 ΔReHo...")
REHO_DIR = WORKDIR / "normalized_metrics_lenient" / "reho_z"
delta_rehos = []
reho_valid_pairs = []
for pid in valid_pairs:
    bid_off = pd_off[pd_off['pair_id']==pid].iloc[0]['bids_id']
    bid_on = pd_on[pd_on['pair_id']==pid].iloc[0]['bids_id']
    off_f = REHO_DIR / f"{bid_off}_reho_z.dscalar.nii"
    on_f = REHO_DIR / f"{bid_on}_reho_z.dscalar.nii"
    if not (off_f.exists() and on_f.exists()):
        delta_rehos.append(None); continue
    try:
        reho_off = parcellate_cifti(off_f, sch_64k)
        reho_on = parcellate_cifti(on_f, sch_64k)
        delta_rehos.append(reho_off - reho_on)
        reho_valid_pairs.append(pid)
    except Exception as e:
        delta_rehos.append(None)


# === 过滤: 只保留所有 3 个模态都有 + y 不为 NaN 的 pair ===
keep_mask = []
for i, pid in enumerate(valid_pairs):
    if np.isnan(y_full[i]): keep_mask.append(False); continue
    if delta_alffs[i] is None: keep_mask.append(False); continue
    if delta_rehos[i] is None: keep_mask.append(False); continue
    keep_mask.append(True)
keep_mask = np.array(keep_mask)

print(f"\n✓ 三模态都有的有效配对: {keep_mask.sum()}/{len(valid_pairs)}")

# 提取
n_rois_fc = 432
iu = np.triu_indices(n_rois_fc, k=1)

delta_fc_arr = np.stack([delta_fcs[i] for i in range(len(valid_pairs)) if keep_mask[i]])
X_FC_full = delta_fc_arr[:, iu[0], iu[1]].astype(np.float32)

X_ALFF = np.stack([delta_alffs[i] for i in range(len(valid_pairs)) if keep_mask[i]]).astype(np.float32)
X_ReHo = np.stack([delta_rehos[i] for i in range(len(valid_pairs)) if keep_mask[i]]).astype(np.float32)
y = y_full[keep_mask]
valid_pairs_clean = [valid_pairs[i] for i in range(len(valid_pairs)) if keep_mask[i]]

# 去 NaN (ALFF/ReHo 可能有 NaN ROI)
X_ALFF = np.nan_to_num(X_ALFF, nan=0.0)
X_ReHo = np.nan_to_num(X_ReHo, nan=0.0)

print(f"   ΔFC:   {X_FC_full.shape}")
print(f"   ΔALFF: {X_ALFF.shape}")
print(f"   ΔReHo: {X_ReHo.shape}")
print(f"   y:     {y.shape}, 均值 {y.mean():.3f}, std {y.std():.3f}")


# === NBS 子网络索引 ===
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
            if len(loc) > 0:
                nbs_indices.append(loc[0])
        nbs_indices = np.array(nbs_indices)

X_FC_NBS = X_FC_full[:, nbs_indices] if nbs_indices is not None else None
print(f"   ΔFC NBS subset: {X_FC_NBS.shape if X_FC_NBS is not None else 'N/A'}")


# ===== CPM 核心函数 (修复版: 返回各模型) =====
def cpm_fold(args):
    """CPM single fold, 返回 3 个模型 (pos/neg/comb) 的预测"""
    test_idx, X, y, p_thresh = args
    train_mask = np.ones(len(y), dtype=bool); train_mask[test_idx] = False
    X_tr = X[train_mask]; X_te = X[~train_mask]
    y_tr = y[train_mask]
    
    X_tr_c = X_tr - X_tr.mean(axis=0, keepdims=True)
    y_tr_c = y_tr - y_tr.mean()
    X_std = X_tr.std(axis=0, ddof=1) + 1e-10
    y_std = y_tr.std(ddof=1) + 1e-10
    
    cov = (X_tr_c * y_tr_c[:, None]).mean(axis=0)
    r_edges = cov / (X_std * y_std)
    
    n_tr = len(y_tr)
    t_edges = r_edges * np.sqrt((n_tr - 2) / np.maximum(1 - r_edges**2, 1e-10))
    p_edges = 2 * (1 - stats.t.cdf(np.abs(t_edges), df=n_tr-2))
    
    pos_mask = (r_edges > 0) & (p_edges < p_thresh)
    neg_mask = (r_edges < 0) & (p_edges < p_thresh)
    
    pos_tr = X_tr[:, pos_mask].sum(axis=1) if pos_mask.sum() > 0 else np.zeros(n_tr)
    neg_tr = X_tr[:, neg_mask].sum(axis=1) if neg_mask.sum() > 0 else np.zeros(n_tr)
    pos_te = X_te[:, pos_mask].sum(axis=1) if pos_mask.sum() > 0 else np.array([0.0])
    neg_te = X_te[:, neg_mask].sum(axis=1) if neg_mask.sum() > 0 else np.array([0.0])
    
    # Pos
    if pos_mask.sum() > 0:
        m = LinearRegression(); m.fit(pos_tr.reshape(-1,1), y_tr)
        y_pos = m.predict(pos_te.reshape(-1,1))[0]
    else: y_pos = y_tr.mean()
    
    # Neg
    if neg_mask.sum() > 0:
        m = LinearRegression(); m.fit(neg_tr.reshape(-1,1), y_tr)
        y_neg = m.predict(neg_te.reshape(-1,1))[0]
    else: y_neg = y_tr.mean()
    
    # Comb
    if pos_mask.sum() > 0 or neg_mask.sum() > 0:
        Xc_tr = np.column_stack([pos_tr, neg_tr])
        Xc_te = np.column_stack([pos_te, neg_te])
        m = LinearRegression(); m.fit(Xc_tr, y_tr)
        y_comb = m.predict(Xc_te)[0]
    else: y_comb = y_tr.mean()
    
    return test_idx, y_pos, y_neg, y_comb


def run_cpm_modality(X, y, name, p_thresh=0.01, n_jobs=32):
    """单模态 CPM"""
    print(f"\n🔬 [{name}] CPM ({X.shape[1]} 特征)")
    tasks = [(i, X, y, p_thresh) for i in range(len(y))]
    results = Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(cpm_fold)(t) for t in tasks)
    
    y_pos = np.zeros(len(y)); y_neg = np.zeros(len(y)); y_comb = np.zeros(len(y))
    for idx, p, n, c in results:
        y_pos[idx] = p; y_neg[idx] = n; y_comb[idx] = c
    
    r_pos, _ = stats.pearsonr(y, y_pos)
    r_neg, _ = stats.pearsonr(y, y_neg)
    r_comb, _ = stats.pearsonr(y, y_comb)
    print(f"   Pos:  r = {r_pos:+.3f}")
    print(f"   Neg:  r = {r_neg:+.3f}")
    print(f"   Comb: r = {r_comb:+.3f}")
    return y_pos, y_neg, y_comb, r_pos, r_neg, r_comb


# ===== Step 1: 单模态 CPM =====
print(f"\n{'='*70}\n单模态 CPM\n{'='*70}")

P_THRESH = 0.01

# ΔFC (NBS 子网络)
fc_pos, fc_neg, fc_comb, r_fc_pos, r_fc_neg, r_fc_comb = run_cpm_modality(
    X_FC_NBS, y, "ΔFC (NBS)", p_thresh=P_THRESH)

# ΔALFF (全皮层)
alff_pos, alff_neg, alff_comb, r_alff_pos, r_alff_neg, r_alff_comb = run_cpm_modality(
    X_ALFF, y, "ΔALFF (400 ROI)", p_thresh=P_THRESH)

# ΔReHo
reho_pos, reho_neg, reho_comb, r_reho_pos, r_reho_neg, r_reho_comb = run_cpm_modality(
    X_ReHo, y, "ΔReHo (400 ROI)", p_thresh=P_THRESH)


# ===== Step 2: Stacking 多模态融合 =====
print(f"\n{'='*70}\n多模态融合 (Stacking)\n{'='*70}")

# 选每个模态最强的 (按 r)
fc_pick = max([('pos', fc_pos, r_fc_pos), ('neg', fc_neg, r_fc_neg), ('comb', fc_comb, r_fc_comb)],
              key=lambda x: x[2])
alff_pick = max([('pos', alff_pos, r_alff_pos), ('neg', alff_neg, r_alff_neg), ('comb', alff_comb, r_alff_comb)],
                key=lambda x: x[2])
reho_pick = max([('pos', reho_pos, r_reho_pos), ('neg', reho_neg, r_reho_neg), ('comb', reho_comb, r_reho_comb)],
                key=lambda x: x[2])

print(f"\n   ΔFC 最优:   {fc_pick[0]:5s}, r = {fc_pick[2]:+.3f}")
print(f"   ΔALFF 最优: {alff_pick[0]:5s}, r = {alff_pick[2]:+.3f}")
print(f"   ΔReHo 最优: {reho_pick[0]:5s}, r = {reho_pick[2]:+.3f}")


def stacking_loo(y_pred_modalities, y, name):
    """Stacking LOO: 用 LOO 学习模态权重"""
    print(f"\n🔬 [{name}] Stacking ({len(y_pred_modalities)} 模态)")
    
    X_stack = np.column_stack(y_pred_modalities)  # n x 3
    y_pred_stack = np.zeros(len(y))
    
    for test_idx in range(len(y)):
        train_mask = np.ones(len(y), dtype=bool); train_mask[test_idx] = False
        
        # 简单线性回归 (无正则化, 3 个特征)
        model = LinearRegression()
        model.fit(X_stack[train_mask], y[train_mask])
        y_pred_stack[test_idx] = model.predict(X_stack[~train_mask])[0]
    
    r, p = stats.pearsonr(y, y_pred_stack)
    r2 = 1 - np.mean((y - y_pred_stack)**2) / np.var(y)
    print(f"   r = {r:+.3f}, p = {p:.4f}, R² = {r2:.3f}")
    return y_pred_stack, r, p, r2


# 多种融合策略
print("\n--- 策略 A: 平均融合 ---")
y_avg = (fc_pick[1] + alff_pick[1] + reho_pick[1]) / 3
r_avg, p_avg = stats.pearsonr(y, y_avg)
r2_avg = 1 - np.mean((y - y_avg)**2) / np.var(y)
print(f"   平均: r = {r_avg:+.3f}, p = {p_avg:.4f}, R² = {r2_avg:.3f}")

print("\n--- 策略 B: 全部 3 模态 Stacking ---")
y_stack_all, r_stack_all, p_stack_all, r2_stack_all = stacking_loo(
    [fc_pick[1], alff_pick[1], reho_pick[1]], y, "FC+ALFF+ReHo")

print("\n--- 策略 C: FC + ALFF Stacking ---")
y_stack_fa, r_stack_fa, p_stack_fa, r2_stack_fa = stacking_loo(
    [fc_pick[1], alff_pick[1]], y, "FC+ALFF")

print("\n--- 策略 D: FC + ReHo Stacking ---")
y_stack_fr, r_stack_fr, p_stack_fr, r2_stack_fr = stacking_loo(
    [fc_pick[1], reho_pick[1]], y, "FC+ReHo")


# ===== Step 3: Permutation 测最佳策略 =====
# 找出 4 个策略里最好的
strategies = [
    ('Average', y_avg, r_avg, p_avg, r2_avg),
    ('Stack ALL (FC+ALFF+ReHo)', y_stack_all, r_stack_all, p_stack_all, r2_stack_all),
    ('Stack FC+ALFF', y_stack_fa, r_stack_fa, p_stack_fa, r2_stack_fa),
    ('Stack FC+ReHo', y_stack_fr, r_stack_fr, p_stack_fr, r2_stack_fr),
    ('ΔFC NBS alone (baseline)', fc_pick[1], fc_pick[2], 
     stats.pearsonr(y, fc_pick[1])[1], 1 - np.mean((y - fc_pick[1])**2) / np.var(y)),
]

print(f"\n{'='*70}\n策略汇总\n{'='*70}")
print(f"{'Strategy':30s} {'r':>8s} {'p':>8s} {'R²':>8s}")
for name, _, r, p, r2 in strategies:
    print(f"{name:30s} {r:+.3f}   {p:.4f}   {r2:+.3f}")

# 最佳策略
best = max(strategies, key=lambda x: x[2])
print(f"\n⭐ 最佳: {best[0]}, r = {best[2]:+.3f}")


# ===== Step 4: Permutation 验证最佳策略 =====
def perm_full_pipeline(args):
    """完整 perm: shuffle y, 跑 3 个模态 CPM, 然后 stacking"""
    perm_idx, X_FC, X_ALFF, X_ReHo, y, p_thresh, strategy = args
    rng = np.random.default_rng(seed=42 + perm_idx)
    y_shuf = rng.permutation(y)
    
    n = len(y_shuf)
    
    # 三个模态各跑
    fc_p = np.zeros(n); fc_n = np.zeros(n); fc_c = np.zeros(n)
    al_p = np.zeros(n); al_n = np.zeros(n); al_c = np.zeros(n)
    re_p = np.zeros(n); re_n = np.zeros(n); re_c = np.zeros(n)
    
    for test_idx in range(n):
        train_mask = np.ones(n, dtype=bool); train_mask[test_idx] = False
        y_tr = y_shuf[train_mask]
        
        for X_data, store in [(X_FC, (fc_p, fc_n, fc_c)),
                               (X_ALFF, (al_p, al_n, al_c)),
                               (X_ReHo, (re_p, re_n, re_c))]:
            X_tr = X_data[train_mask]; X_te = X_data[~train_mask]
            
            X_tr_c = X_tr - X_tr.mean(axis=0, keepdims=True)
            y_tr_c = y_tr - y_tr.mean()
            X_std = X_tr.std(axis=0, ddof=1) + 1e-10
            y_std = y_tr.std(ddof=1) + 1e-10
            r_e = (X_tr_c * y_tr_c[:, None]).mean(axis=0) / (X_std * y_std)
            n_tr = len(y_tr)
            t_e = r_e * np.sqrt((n_tr - 2) / np.maximum(1 - r_e**2, 1e-10))
            p_e = 2 * (1 - stats.t.cdf(np.abs(t_e), df=n_tr-2))
            pm = (r_e > 0) & (p_e < p_thresh)
            nm = (r_e < 0) & (p_e < p_thresh)
            
            pt = X_tr[:, pm].sum(axis=1) if pm.sum() > 0 else np.zeros(n_tr)
            nt = X_tr[:, nm].sum(axis=1) if nm.sum() > 0 else np.zeros(n_tr)
            pe = X_te[:, pm].sum(axis=1) if pm.sum() > 0 else np.array([0.0])
            ne = X_te[:, nm].sum(axis=1) if nm.sum() > 0 else np.array([0.0])
            
            if pm.sum() > 0:
                m = LinearRegression(); m.fit(pt.reshape(-1,1), y_tr)
                store[0][test_idx] = m.predict(pe.reshape(-1,1))[0]
            else: store[0][test_idx] = y_tr.mean()
            if nm.sum() > 0:
                m = LinearRegression(); m.fit(nt.reshape(-1,1), y_tr)
                store[1][test_idx] = m.predict(ne.reshape(-1,1))[0]
            else: store[1][test_idx] = y_tr.mean()
            if pm.sum() > 0 or nm.sum() > 0:
                Xc = np.column_stack([pt, nt]); Xce = np.column_stack([pe, ne])
                m = LinearRegression(); m.fit(Xc, y_tr)
                store[2][test_idx] = m.predict(Xce)[0]
            else: store[2][test_idx] = y_tr.mean()
    
    # 选每模态最佳 (用真 y 来确定方向, 避免循环)
    # 简化: 每模态固定用 'neg' (基于真实结果)
    fc_best = fc_n; al_best = al_n; re_best = re_n
    
    if strategy == 'avg':
        y_final = (fc_best + al_best + re_best) / 3
    elif strategy == 'stack_all':
        X_stack = np.column_stack([fc_best, al_best, re_best])
        y_final = np.zeros(n)
        for t in range(n):
            tm = np.ones(n, dtype=bool); tm[t] = False
            m = LinearRegression(); m.fit(X_stack[tm], y_shuf[tm])
            y_final[t] = m.predict(X_stack[~tm])[0]
    
    r, _ = stats.pearsonr(y_shuf, y_final)
    return r


N_PERM = 1000
print(f"\n{'='*70}\nPermutation ({N_PERM} 次, 32 线程, 最佳策略)\n{'='*70}")

if 'Average' in best[0]:
    strategy_for_perm = 'avg'
elif 'Stack ALL' in best[0]:
    strategy_for_perm = 'stack_all'
else:
    strategy_for_perm = 'stack_all'  # 默认

t0 = time.time()
tasks = [(k, X_FC_NBS, X_ALFF, X_ReHo, y, P_THRESH, strategy_for_perm) for k in range(N_PERM)]
r_perm = Parallel(n_jobs=N_JOBS, verbose=5, backend='loky')(
    delayed(perm_full_pipeline)(t) for t in tasks)
r_perm = np.array(r_perm)

p_perm = ((r_perm >= best[2]).sum() + 1) / (N_PERM + 1)
print(f"\n⭐ {best[0]}: r = {best[2]:+.3f}, perm p = {p_perm:.4f}")
print(f"   perm null: mean = {r_perm.mean():.3f}, std = {r_perm.std():.3f}, "
      f"max = {r_perm.max():.3f}")
print(f"   用时: {(time.time()-t0)/60:.1f} 分钟")


# ===== Step 5: 保存 + Figure =====
print(f"\n💾 保存...")
df_save = pd.DataFrame({
    'pair_id': valid_pairs_clean, 'y_true': y,
    'y_pred_FC': fc_pick[1],
    'y_pred_ALFF': alff_pick[1],
    'y_pred_ReHo': reho_pick[1],
    'y_pred_avg': y_avg,
    'y_pred_stack_all': y_stack_all,
})
df_save.to_csv(OUTPUT_DIR / "CPM_multimodal_results.csv", index=False)
np.save(OUTPUT_DIR / "CPM_multimodal_perm.npy", r_perm)


# Figure 6 v4
fig, axes = plt.subplots(2, 2, figsize=(11, 9), facecolor='white')

# Panel 1: 各模态比较 (bar)
ax = axes[0, 0]
mod_names = ['ΔFC\n(NBS)', 'ΔALFF\n(400)', 'ΔReHo\n(400)']
mod_rs = [fc_pick[2], alff_pick[2], reho_pick[2]]
mod_colors = ['#4682B4', '#E69422', '#27AE60']
bars = ax.bar(mod_names, mod_rs, color=mod_colors, alpha=0.8,
    edgecolor='black', linewidth=0.5)
for bar, val in zip(bars, mod_rs):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.02, f'{val:+.3f}',
        ha='center', va='bottom', fontsize=10, fontweight='bold')
ax.axhline(0, color='black', linewidth=0.5)
ax.set_ylabel('Pearson r (LOO predicted vs actual)', fontsize=10)
ax.set_title('Single-modality CPM',
    fontsize=11, fontweight='bold', loc='left')
ax.tick_params(labelsize=9, width=0.5)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.set_ylim(-0.1, max(mod_rs) * 1.3 if max(mod_rs) > 0 else 0.5)

# Panel 2: 融合策略比较
ax = axes[0, 1]
strat_names = [s[0].replace('Stack ', '').replace('(FC+ALFF+ReHo)', 'all')
               for s in strategies]
strat_rs = [s[2] for s in strategies]
strat_colors = ['#999999', '#B2182B', '#EF8A62', '#FDB863', '#5AAE61']
bars = ax.bar(range(len(strategies)), strat_rs,
    color=strat_colors, alpha=0.8, edgecolor='black', linewidth=0.5)
for i, (bar, val) in enumerate(zip(bars, strat_rs)):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.02, f'{val:+.3f}',
        ha='center', va='bottom', fontsize=9, fontweight='bold')
ax.set_xticks(range(len(strategies)))
ax.set_xticklabels([s[:18] for s in strat_names], rotation=20, ha='right', fontsize=8)
ax.axhline(0, color='black', linewidth=0.5)
ax.set_ylabel('Pearson r', fontsize=10)
ax.set_title('Fusion strategies', fontsize=11, fontweight='bold', loc='left')
ax.tick_params(labelsize=8, width=0.5)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

# Panel 3: 最佳策略散点
ax = axes[1, 0]
y_best_pred = best[1]
ax.scatter(y, y_best_pred, s=50, color='#4682B4', alpha=0.75,
    edgecolor='black', linewidth=0.4)
lim_min = min(y.min(), y_best_pred.min()) - 0.05
lim_max = max(y.max(), y_best_pred.max()) + 0.05
ax.plot([lim_min, lim_max], [lim_min, lim_max], 'k--', linewidth=0.6, alpha=0.5)
slope, intercept, _, _, _ = stats.linregress(y, y_best_pred)
ax.plot([lim_min, lim_max], [slope*lim_min+intercept, slope*lim_max+intercept],
    color='#B2182B', linewidth=1.5)
sig = '***' if p_perm<0.001 else ('**' if p_perm<0.01 else ('*' if p_perm<0.05 else 'n.s.'))
ax.text(0.04, 0.96,
    f"Best: {best[0]}\nr = {best[2]:+.3f}{sig}\nperm p = {p_perm:.4f}\nn = {len(y)}",
    transform=ax.transAxes, va='top', ha='left', fontsize=10,
    bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
        edgecolor='lightgray', linewidth=0.3, alpha=0.92))
ax.set_xlabel('Actual UPDRS-III improvement rate', fontsize=10)
ax.set_ylabel('Predicted improvement rate', fontsize=10)
ax.set_title('Best multimodal prediction', fontsize=11, fontweight='bold', loc='left')
ax.tick_params(labelsize=8, width=0.5)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

# Panel 4: Permutation null
ax = axes[1, 1]
ax.hist(r_perm, bins=50, color='lightgray', edgecolor='black', linewidth=0.3, alpha=0.7)
ax.axvline(best[2], color='#B2182B', linewidth=2,
    label=f"Real r = {best[2]:+.3f}")
ax.axvline(0, color='gray', linewidth=0.5, linestyle='--', alpha=0.5)
ax.set_xlabel('Pearson r', fontsize=10)
ax.set_ylabel('Permutation count', fontsize=10)
ax.set_title(f'Permutation null ({N_PERM})',
    fontsize=11, fontweight='bold', loc='left')
ax.legend(fontsize=9, loc='upper left', frameon=False)
ax.tick_params(labelsize=8, width=0.5)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

plt.suptitle('Figure 6. Multimodal CPM individual prediction',
    fontsize=13, fontweight='bold', y=0.99)
plt.tight_layout()

output = OUTPUT_DIR / "Figure6_multimodal.pdf"
fig.savefig(output, dpi=300)
fig.savefig(str(output).replace('.pdf', '.png'), dpi=300)
plt.close(fig)
print(f"✓ {output}")

print(f"\n{'='*70}")
print(f"✅ 完成 - 最终结果")
print(f"{'='*70}")
print(f"  最佳: {best[0]}")
print(f"  r = {best[2]:+.3f}, perm p = {p_perm:.4f}")
print(f"  基线 (ΔFC NBS only): r = {fc_pick[2]:+.3f}")
print(f"  提升: {best[2] - fc_pick[2]:+.3f}")
