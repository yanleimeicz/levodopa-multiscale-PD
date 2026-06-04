"""
AHBA Step 2: 基因 × 脑图相关 + spin permutation
=============================================================
输入:
  - ahba_results/expression_matrix.pkl  (400 ROI × 15,632 基因)
  - FC matrices (432 × 432, 取前 400 即皮层部分)
  - NBS edges
  - 临床数据 (UPDRS 改善)

3 个脑图 (cortex only, 400 ROI):
  B. ΔFC degree: |ΔFC|.sum(axis=1) 每 ROI, 跨 PD 平均
  C. NBS node degree: NBS 边在每 ROI 上的度数
  E. Brain-behavior r-map: 每 ROI 边的 (ΔFC vs Δy) r 平均

对每个脑图:
  1. 计算 vs 每个基因的 Spearman r → 15,632 个 r
  2. Spin permutation (5,000 spins, netneurotools)
  3. 显著基因 (spin p < 0.05)

输出:
  ahba_results/
    brainmap_B_dfc_degree.npy
    brainmap_C_nbs_degree.npy
    brainmap_E_behavior.npy
    gene_correlations_B.csv
    gene_correlations_C.csv
    gene_correlations_E.csv
    sig_genes_B.csv (after spin perm p<0.05)
    sig_genes_C.csv
    sig_genes_E.csv

时间: ~30-60 分钟 (5,000 spins × 3 map × 15,632 基因 = 234M 计算)
     ← 并行后大幅缩短
"""

import os
import sys
import numpy as np
import pandas as pd
import nibabel as nib
import pickle
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path
from joblib import Parallel, delayed
import time
import multiprocessing as mp

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

OUTPUT_DIR = WORKDIR / "ahba_results"
OUTPUT_DIR.mkdir(exist_ok=True)

N_JOBS = min(mp.cpu_count(), 32)
print(f"💻 用 {N_JOBS} 线程")

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 9,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.bbox': 'tight',
})


# ===== 加载 AHBA =====
print("\n" + "="*70)
print("AHBA Step 2: 基因相关 + spin permutation")
print("="*70)
print("\n📂 加载 AHBA expression...")
with open(OUTPUT_DIR / "expression_matrix.pkl", 'rb') as f:
    expression = pickle.load(f)
print(f"   shape: {expression.shape}")  # (400, 15632)
ahba_roi_ids = expression.index.values  # 1..400


# ===== 加载临床 =====
print("\n📂 加载临床数据...")
master = pd.read_csv(WORKDIR / "Clinical data" / "master_clinical_imaging.csv")
master_wide = pd.read_csv(WORKDIR / "Clinical data" / "master_clinical_wide.csv")

pd_off = master[(master['group']=='PD') & (master['session']=='OFF')]
pd_on = master[(master['group']=='PD') & (master['session']=='ON')]
hc = master[master['group']=='HC']
pair_ids = sorted(set(pd_off['pair_id']) & set(pd_on['pair_id']))


# ===== 加载 FC matrices =====
print("\n📂 加载 FC matrices...")
fc_dir = WORKDIR / "fc_analysis_432" / "fc_matrices"

delta_fcs = []
valid_pairs = []
for pid in pair_ids:
    bid_off = pd_off[pd_off['pair_id']==pid].iloc[0]['bids_id']
    bid_on = pd_on[pd_on['pair_id']==pid].iloc[0]['bids_id']
    off_f = fc_dir / f"{bid_off}_fc.npy"
    on_f = fc_dir / f"{bid_on}_fc.npy"
    if not (off_f.exists() and on_f.exists()): continue
    delta_fcs.append(np.load(off_f) - np.load(on_f))
    valid_pairs.append(pid)
delta_arr = np.stack(delta_fcs)
print(f"   ΔFC: {delta_arr.shape} (34 pairs × 432 × 432)")

# y (UPDRS improvement)
y = np.array([master_wide[master_wide['pair_id']==pid]['UPDRS_III_improvement_rate'].iloc[0]
              if len(master_wide[master_wide['pair_id']==pid]) > 0 else np.nan
              for pid in valid_pairs])
print(f"   y (UPDRS improvement): {len(y)} 配对, 均值 {np.nanmean(y):.3f}")


# ===== 构建 3 个脑图 =====
print(f"\n{'='*70}\n构建 3 个脑图\n{'='*70}")

# 取皮层部分 (前 400 ROI), Schaefer
N_CORTEX = 400


# --- B. ΔFC degree map ---
print("\n📐 脑图 B: ΔFC degree (cortex 400)")
abs_dfc = np.abs(delta_arr)  # (34, 432, 432)
abs_dfc_mean = abs_dfc.mean(axis=0)  # (432, 432), 跨 PD 平均
brainmap_B = abs_dfc_mean[:N_CORTEX, :N_CORTEX].sum(axis=1)  # 行求和
np.save(OUTPUT_DIR / "brainmap_B_dfc_degree.npy", brainmap_B)
print(f"   B shape: {brainmap_B.shape}, range [{brainmap_B.min():.2f}, {brainmap_B.max():.2f}]")


# --- C. NBS node degree ---
print("\n📐 脑图 C: NBS node degree (cortex 400)")
nbs_file = list((WORKDIR / "fc_analysis_432" / "nbs_results").glob('NBS_PDON_vs_HC_pos_T3.0*edges.csv'))[0]
edges = pd.read_csv(nbs_file)
col_i = col_j = None
for c1, c2 in [('roi_i', 'roi_j'), ('roi1', 'roi2'), ('i', 'j'),
               ('node1', 'node2'), ('source', 'target')]:
    if c1 in edges.columns and c2 in edges.columns:
        col_i, col_j = c1, c2; break

brainmap_C = np.zeros(N_CORTEX)
for _, e in edges.iterrows():
    i, j = int(e[col_i]) - 1, int(e[col_j]) - 1  # 0-indexed
    if i < N_CORTEX:
        brainmap_C[i] += 1
    if j < N_CORTEX:
        brainmap_C[j] += 1
print(f"   C shape: {brainmap_C.shape}, range [{brainmap_C.min():.0f}, {brainmap_C.max():.0f}]")
print(f"   非零 ROI: {(brainmap_C > 0).sum()}/{N_CORTEX}")
np.save(OUTPUT_DIR / "brainmap_C_nbs_degree.npy", brainmap_C)


# --- E. Brain-behavior r-map ---
print("\n📐 脑图 E: Brain-behavior r-map (cortex 400)")
# 对每条边 (i, j), 计算 ΔFC[:,i,j] vs y 的 Spearman r
# 然后对每个 ROI, 平均它所有边的 |r|
valid_y_mask = ~np.isnan(y)
y_clean = y[valid_y_mask]
dfc_clean = delta_arr[valid_y_mask]  # (n_valid, 432, 432)

# Vectorized edge-wise correlation (上三角)
iu = np.triu_indices(N_CORTEX, k=1)
edge_dfc = dfc_clean[:, iu[0], iu[1]]  # (n_valid, n_edges)
n_edges = edge_dfc.shape[1]
print(f"   Computing {n_edges} edge-y correlations...")

# 用 vectorized spearman
from scipy.stats import rankdata
edge_dfc_ranked = np.apply_along_axis(rankdata, 0, edge_dfc)
y_ranked = rankdata(y_clean)

# Pearson on ranks = Spearman
y_mean = y_ranked.mean()
edge_mean = edge_dfc_ranked.mean(axis=0)
y_centered = y_ranked - y_mean
edge_centered = edge_dfc_ranked - edge_mean

y_std = np.sqrt((y_centered**2).sum())
edge_std = np.sqrt((edge_centered**2).sum(axis=0))

cov = (edge_centered * y_centered[:, None]).sum(axis=0)
edge_r = cov / (edge_std * y_std + 1e-10)
print(f"   edge_r 分布: [{edge_r.min():.3f}, {edge_r.max():.3f}], mean |r| = {np.abs(edge_r).mean():.3f}")

# 把 edge r 映射回 432×432 matrix
r_matrix = np.zeros((N_CORTEX, N_CORTEX))
r_matrix[iu] = edge_r
r_matrix[(iu[1], iu[0])] = edge_r

# 每 ROI: |r| 平均
brainmap_E = np.abs(r_matrix).mean(axis=1)  # mean across all edges of this ROI
print(f"   E shape: {brainmap_E.shape}, range [{brainmap_E.min():.3f}, {brainmap_E.max():.3f}]")
np.save(OUTPUT_DIR / "brainmap_E_behavior.npy", brainmap_E)


# ===== 3 个脑图相关 (sanity check) =====
print(f"\n📊 脑图间相关 (sanity check):")
for n1, m1 in [('B', brainmap_B), ('C', brainmap_C), ('E', brainmap_E)]:
    for n2, m2 in [('B', brainmap_B), ('C', brainmap_C), ('E', brainmap_E)]:
        if n1 < n2:
            r, _ = stats.spearmanr(m1, m2)
            print(f"   {n1} vs {n2}: r = {r:+.3f}")


# ===== Spin permutation 准备: 计算 ROI 中心坐标 =====
print(f"\n{'='*70}\nSpin permutation 准备\n{'='*70}")

ATLAS_PATH = None
for c in [
    WORKDIR / "atlas" / "Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.nii.gz",
    Path.home() / "nilearn_data" / "schaefer_2018" / "Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.nii.gz",
    Path("C:/Users/admin/nilearn_data/schaefer_2018/Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"),
]:
    if c.exists():
        ATLAS_PATH = c; break

print(f"\n📂 Atlas: {ATLAS_PATH}")
atlas_img = nib.load(str(ATLAS_PATH))
atlas_data = atlas_img.get_fdata().astype(int)
affine = atlas_img.affine

# 计算每个 ROI 的 MNI 中心坐标
print(f"   计算 ROI 中心 MNI 坐标...")
roi_centers = np.zeros((N_CORTEX, 3))
for roi_id in range(1, N_CORTEX + 1):
    mask = atlas_data == roi_id
    if mask.sum() == 0:
        roi_centers[roi_id - 1] = np.nan
        continue
    coords = np.array(np.where(mask)).T
    voxel_center = coords.mean(axis=0)
    mni_center = (affine @ np.append(voxel_center, 1))[:3]
    roi_centers[roi_id - 1] = mni_center

# hemisphere assignment for spin (L/R)
# Schaefer 1-200 = LH, 201-400 = RH
hemi = np.array(['L' if i < 200 else 'R' for i in range(N_CORTEX)])

print(f"   ROI centers: shape {roi_centers.shape}, "
      f"LH={sum(hemi=='L')}, RH={sum(hemi=='R')}")


# ===== 生成 spin samples (netneurotools) =====
print(f"\n🌀 生成 spin samples (netneurotools)...")
N_SPINS = 5000

try:
    from netneurotools.stats import gen_spinsamples
    t0 = time.time()
    # gen_spinsamples 在 ROI level 工作
    # 输入: ROI centers (N, 3), hemisphere (N,)
    # 输出: spin permutation indices (N, n_spins)
    
    # Convert L/R to numeric for netneurotools
    hemi_idx = np.array([0 if h == 'L' else 1 for h in hemi])
    
    spin_indices = gen_spinsamples(
        coords=roi_centers,
        hemiid=hemi_idx,
        n_rotate=N_SPINS,
        seed=42,
        method='vasa',  # Váša 2018 method
        verbose=False,
    )
    elapsed = time.time() - t0
    print(f"   ✓ spin samples: {spin_indices.shape}, 用时 {elapsed:.1f}s")
    
except Exception as e:
    print(f"   ⚠ netneurotools 错误: {e}")
    print(f"   降级: 使用简单 permutation (无空间约束)")
    rng = np.random.default_rng(42)
    spin_indices = np.array([rng.permutation(N_CORTEX) for _ in range(N_SPINS)]).T


# ===== 基因相关 (vectorized) =====
def correlate_brainmap_with_genes(brainmap, expression, spin_indices, name):
    """
    Returns:
      r_real: (n_genes,) real Spearman r
      p_spin: (n_genes,) spin p value (2-tailed)
    """
    print(f"\n🧬 [{name}] 计算基因相关 + spin perm...")
    
    n_rois, n_genes = expression.shape
    
    # 去 NaN
    valid_rois = ~np.isnan(brainmap)
    bm = brainmap[valid_rois]
    exp = expression.values[valid_rois]
    
    # Rank for Spearman
    bm_ranked = rankdata(bm)
    exp_ranked = np.apply_along_axis(rankdata, 0, exp)
    
    # Real r (vectorized)
    bm_c = bm_ranked - bm_ranked.mean()
    exp_c = exp_ranked - exp_ranked.mean(axis=0)
    bm_std = np.sqrt((bm_c**2).sum())
    exp_std = np.sqrt((exp_c**2).sum(axis=0))
    cov = (exp_c * bm_c[:, None]).sum(axis=0)
    r_real = cov / (exp_std * bm_std + 1e-10)
    
    print(f"   Real r: 分布 [{r_real.min():.3f}, {r_real.max():.3f}], "
          f"mean |r| = {np.abs(r_real).mean():.3f}")
    print(f"   |r| > 0.3: {(np.abs(r_real) > 0.3).sum()}/{n_genes} 基因")
    
    # Spin: 把 brainmap 按 spin_indices 重排, 重算相关
    n_spins = spin_indices.shape[1]
    print(f"   Spin permutation ({n_spins} spins)...")
    
    t0 = time.time()
    # 并行化: 把 spin 分成 chunks
    chunk_size = max(1, n_spins // N_JOBS)
    chunks = [spin_indices[:, i:i+chunk_size] for i in range(0, n_spins, chunk_size)]
    
    def compute_spin_chunk(chunk):
        chunk_r = []
        for s in range(chunk.shape[1]):
            # Spin: 用 spin_indices 重排 brainmap
            # 但需要先确保 brainmap 是 cortex only (400)
            spun = brainmap[chunk[:, s]]
            valid_spun = ~np.isnan(spun)
            if valid_spun.sum() < 10:
                chunk_r.append(np.full(n_genes, np.nan))
                continue
            spun_v = spun[valid_spun]
            exp_v = expression.values[valid_spun]
            # Rank
            spun_ranked = rankdata(spun_v)
            exp_ranked = np.apply_along_axis(rankdata, 0, exp_v)
            spun_c = spun_ranked - spun_ranked.mean()
            exp_c = exp_ranked - exp_ranked.mean(axis=0)
            spun_std = np.sqrt((spun_c**2).sum())
            exp_std = np.sqrt((exp_c**2).sum(axis=0))
            cov = (exp_c * spun_c[:, None]).sum(axis=0)
            chunk_r.append(cov / (exp_std * spun_std + 1e-10))
        return np.array(chunk_r)
    
    spin_r_chunks = Parallel(n_jobs=N_JOBS, verbose=5, backend='loky')(
        delayed(compute_spin_chunk)(c) for c in chunks)
    spin_r = np.vstack(spin_r_chunks)  # (n_spins, n_genes)
    
    elapsed = time.time() - t0
    print(f"   ✓ spin 完成: {spin_r.shape}, 用时 {elapsed:.1f}s ({elapsed/60:.1f} min)")
    
    # 2-tailed spin p value
    p_spin = (np.abs(spin_r) >= np.abs(r_real[None, :])).mean(axis=0)
    p_spin = np.where(p_spin == 0, 1/(n_spins + 1), p_spin)  # 避免 p=0
    
    print(f"   显著基因 (spin p<0.05): {(p_spin < 0.05).sum()}/{n_genes}")
    print(f"   显著基因 (spin p<0.01): {(p_spin < 0.01).sum()}/{n_genes}")
    
    return r_real, p_spin


# ===== 跑 3 个脑图 =====
print(f"\n{'='*70}\n跑 3 个脑图 × 15,632 基因\n{'='*70}")

T_TOTAL = time.time()

# B
r_B, p_B = correlate_brainmap_with_genes(brainmap_B, expression, spin_indices, "B: ΔFC degree")
df_B = pd.DataFrame({
    'gene_symbol': expression.columns,
    'r_spearman': r_B,
    'p_spin': p_B,
})
df_B = df_B.sort_values('p_spin')
df_B.to_csv(OUTPUT_DIR / "gene_correlations_B.csv", index=False)

# C
r_C, p_C = correlate_brainmap_with_genes(brainmap_C, expression, spin_indices, "C: NBS degree")
df_C = pd.DataFrame({
    'gene_symbol': expression.columns,
    'r_spearman': r_C,
    'p_spin': p_C,
})
df_C = df_C.sort_values('p_spin')
df_C.to_csv(OUTPUT_DIR / "gene_correlations_C.csv", index=False)

# E
r_E, p_E = correlate_brainmap_with_genes(brainmap_E, expression, spin_indices, "E: Behavior")
df_E = pd.DataFrame({
    'gene_symbol': expression.columns,
    'r_spearman': r_E,
    'p_spin': p_E,
})
df_E = df_E.sort_values('p_spin')
df_E.to_csv(OUTPUT_DIR / "gene_correlations_E.csv", index=False)


# Significant genes
for name, df in [('B', df_B), ('C', df_C), ('E', df_E)]:
    sig = df[df['p_spin'] < 0.05]
    sig.to_csv(OUTPUT_DIR / f"sig_genes_{name}.csv", index=False)
    print(f"\n📋 Top 10 sig genes for {name}:")
    print(sig.head(10).to_string(index=False))


# ===== 总结 =====
print(f"\n{'='*70}")
print(f"✅ AHBA Step 2 完成 (总耗时 {(time.time()-T_TOTAL)/60:.1f} 分钟)")
print(f"{'='*70}\n")
print(f"📊 显著基因数 (spin p < 0.05):")
print(f"   B (ΔFC degree):       {(p_B < 0.05).sum()}/{len(p_B)}")
print(f"   C (NBS degree):        {(p_C < 0.05).sum()}/{len(p_C)}")
print(f"   E (Behavior r-map):    {(p_E < 0.05).sum()}/{len(p_E)}")

print(f"\n📂 输出 ({OUTPUT_DIR}):")
print(f"   brainmap_B_dfc_degree.npy  (400 维)")
print(f"   brainmap_C_nbs_degree.npy")
print(f"   brainmap_E_behavior.npy")
print(f"   gene_correlations_B.csv  (15632 基因, 按 p_spin 排序)")
print(f"   gene_correlations_C.csv")
print(f"   gene_correlations_E.csv")
print(f"   sig_genes_B.csv  (显著基因, 用于 Step 3 富集分析)")
print(f"   sig_genes_C.csv")
print(f"   sig_genes_E.csv")
print(f"\n下一步: Step 3 - GO/KEGG/PD GWAS 富集分析")
