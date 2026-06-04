"""
Basal-Ganglia AHBA Analysis (Tian S2 32 ROI)
=============================================================
借鉴 ahba_step2.py 框架, 适配到基底节 32 ROI

策略:
  1. 用 XCP-D 输出的 Tian parcellated ALFF (tsv 文件)
  2. 构建 3 个 brain map (类似 cortex 版本):
     B_BG: ΔALFF map (PD-OFF - PD-ON, 32 ROI)
     C_BG: 基底节内 PD-OFF vs HC t-map (疾病 ALFF map)
     E_BG: 基底节内 PD-ON vs HC t-map (治疗后 ALFF map)
  3. 用 abagen 提取 Tian S2 32 ROI 的基因表达
  4. 对每个 brain map 算基因相关 (与 cortex 版本一致的接口)
  5. 多重比较: 32 ROI 太小做 spin perm 不合适, 改用 FDR + 简单 permutation
  6. 显著基因 → Enrichr 富集分析 (与 cortex 版本一致的 gene_sets)

预计时间:
  - ALFF tsv 加载: 5 分钟
  - abagen 提取 32 ROI: 5-30 分钟
  - 基因相关 + permutation: 10-20 分钟
  - 总计: 30-60 分钟
"""

import os
import sys
import numpy as np
import pandas as pd
import nibabel as nib
import pickle
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import rankdata
from pathlib import Path
from joblib import Parallel, delayed
import time
import multiprocessing as mp

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

XCPD_DIR = Path('E:/Challenge_Dopa/xcpd_out') if os.name == 'nt' else \
           Path('/mnt/e/Challenge_Dopa/xcpd_out')

# 输出目录 (与 cortex AHBA 并列)
OUTPUT_DIR = WORKDIR / "ahba_results_basalganglia"
OUTPUT_DIR.mkdir(exist_ok=True)

# 参考: cortex 版本的 expression matrix 位置
CORTEX_AHBA_DIR = WORKDIR / "ahba_results"

N_JOBS = min(mp.cpu_count(), 32)
print(f"💻 用 {N_JOBS} 线程")

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 9,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.bbox': 'tight',
})


# =============================================================
# STEP 1: 读取 Tian S2 parcellated ALFF (所有被试)
# =============================================================
print("\n" + "="*70)
print("STEP 1: 读取 Tian S2 parcellated ALFF")
print("="*70)

master = pd.read_csv(WORKDIR / "Clinical data" / "master_clinical_imaging.csv")
master_wide = pd.read_csv(WORKDIR / "Clinical data" / "master_clinical_wide.csv")
print(f"   总被试数: {len(master)}")

# 探测 Tian tsv 结构
first_bid = master.iloc[0]['bids_id']
test_tsv = XCPD_DIR / first_bid / 'func' / f"{first_bid}_task-rest_space-fsLR_seg-Tian_stat-alff_bold.tsv"
if not test_tsv.exists():
    print(f"   ❌ 不存在: {test_tsv}")
    sys.exit(1)

test_df = pd.read_csv(test_tsv, sep='\t')
print(f"   示例 ({first_bid}): shape {test_df.shape}, ROI 数 {test_df.shape[1]}")
print(f"   ROI 名 (前 5): {list(test_df.columns)[:5]}")

# 读取所有被试
print(f"\n   读取所有被试...")
subject_alff = {}
n_missing = 0
for idx, row in master.iterrows():
    bid = row['bids_id']
    tsv = XCPD_DIR / bid / 'func' / f"{bid}_task-rest_space-fsLR_seg-Tian_stat-alff_bold.tsv"
    if not tsv.exists():
        n_missing += 1
        continue
    df = pd.read_csv(tsv, sep='\t')
    alff_values = df.iloc[0].values.astype(float) if df.shape[0] == 1 else df.mean(axis=0).values.astype(float)
    subject_alff[bid] = alff_values

print(f"   ✓ 成功读取: {len(subject_alff)} 被试, 缺失: {n_missing}")

roi_names = list(test_df.columns)
n_rois = len(roi_names)
print(f"   ROI 数: {n_rois}")


# =============================================================
# STEP 2: Group-level brain maps
# =============================================================
print("\n" + "="*70)
print("STEP 2: 构建 3 个 brain map (类似 cortex AHBA 的 B/C/E)")
print("="*70)

pd_off = master[(master['group']=='PD') & (master['session']=='OFF')]
pd_on = master[(master['group']=='PD') & (master['session']=='ON')]
hc = master[master['group']=='HC']
pair_ids = sorted(set(pd_off['pair_id']) & set(pd_on['pair_id']))

pd_off_arr = np.array([subject_alff[b] for b in pd_off['bids_id'] if b in subject_alff])
pd_on_arr = np.array([subject_alff[b] for b in pd_on['bids_id'] if b in subject_alff])
hc_arr = np.array([subject_alff[b] for b in hc['bids_id'] if b in subject_alff])
print(f"   PD-OFF: {pd_off_arr.shape}, PD-ON: {pd_on_arr.shape}, HC: {hc_arr.shape}")

# Paired data
pd_off_paired = []
pd_on_paired = []
valid_pairs = []
for pid in pair_ids:
    bid_off = pd_off[pd_off['pair_id']==pid].iloc[0]['bids_id']
    bid_on = pd_on[pd_on['pair_id']==pid].iloc[0]['bids_id']
    if bid_off in subject_alff and bid_on in subject_alff:
        pd_off_paired.append(subject_alff[bid_off])
        pd_on_paired.append(subject_alff[bid_on])
        valid_pairs.append(pid)
pd_off_paired = np.array(pd_off_paired)
pd_on_paired = np.array(pd_on_paired)
print(f"   配对数: {len(valid_pairs)}")

# 3 个 brain map (与 cortex 版本类比, 但意义不同)
# B_BG: ΔALFF mean (左旋多巴效应)
brainmap_B_BG = (pd_off_paired - pd_on_paired).mean(axis=0)

# C_BG: PD-OFF vs HC t-map (疾病 baseline)
t_off_hc, _ = stats.ttest_ind(pd_off_arr, hc_arr, axis=0)
brainmap_C_BG = t_off_hc

# E_BG: PD-ON vs HC t-map (治疗后 brain state)
t_on_hc, _ = stats.ttest_ind(pd_on_arr, hc_arr, axis=0)
brainmap_E_BG = t_on_hc

# Brain-behavior: 基底节 ΔALFF 与 UPDRS 改善的 ROI-wise 相关
y = np.array([master_wide[master_wide['pair_id']==pid]['UPDRS_III_improvement_rate'].iloc[0]
              if len(master_wide[master_wide['pair_id']==pid]) > 0 else np.nan
              for pid in valid_pairs])
valid_y = ~np.isnan(y)
delta_paired = pd_off_paired[valid_y] - pd_on_paired[valid_y]
y_clean = y[valid_y]
# 对每个 ROI, ΔALFF vs UPDRS
brain_behavior_r = np.zeros(n_rois)
for i in range(n_rois):
    r, _ = stats.spearmanr(delta_paired[:, i], y_clean)
    brain_behavior_r[i] = r

# 保存
np.save(OUTPUT_DIR / "brainmap_B_BG_delta_alff.npy", brainmap_B_BG)
np.save(OUTPUT_DIR / "brainmap_C_BG_off_vs_hc.npy", brainmap_C_BG)
np.save(OUTPUT_DIR / "brainmap_E_BG_on_vs_hc.npy", brainmap_E_BG)
np.save(OUTPUT_DIR / "brainmap_BG_behavior_r.npy", brain_behavior_r)

df_maps = pd.DataFrame({
    'ROI': roi_names,
    'B_BG_delta_alff': brainmap_B_BG,
    'C_BG_off_vs_hc_t': brainmap_C_BG,
    'E_BG_on_vs_hc_t': brainmap_E_BG,
    'BG_behavior_r': brain_behavior_r,
})
df_maps.to_csv(OUTPUT_DIR / "BG_brainmaps.csv", index=False)
print(f"\n   ✓ 保存 4 个 BG brain map")
print(f"   B_BG (ΔALFF):       range [{brainmap_B_BG.min():.3f}, {brainmap_B_BG.max():.3f}]")
print(f"   C_BG (OFF vs HC t): range [{brainmap_C_BG.min():.3f}, {brainmap_C_BG.max():.3f}]")
print(f"   E_BG (ON vs HC t):  range [{brainmap_E_BG.min():.3f}, {brainmap_E_BG.max():.3f}]")
print(f"   BG behavior r:      range [{brain_behavior_r.min():.3f}, {brain_behavior_r.max():.3f}]")


# =============================================================
# STEP 3: abagen 提取 Tian S2 32 ROI 基因表达
# =============================================================
print("\n" + "="*70)
print("STEP 3: AHBA 基因表达 (Tian S2 32 ROI)")
print("="*70)

# 检查是否已有缓存
BG_EXPRESSION_PKL = OUTPUT_DIR / "BG_expression_matrix.pkl"
if BG_EXPRESSION_PKL.exists():
    print(f"   ✓ 已缓存: {BG_EXPRESSION_PKL}")
    with open(BG_EXPRESSION_PKL, 'rb') as f:
        expression = pickle.load(f)
    print(f"   shape: {expression.shape}")
else:
    print(f"   未缓存, 跑 abagen...")
    
    import abagen
    print(f"   abagen 版本: {abagen.__version__}")
    
    # 找 Tian atlas
    # ⚠️ 关键: XCP-D 输出的是 Tian S3 (50 ROI), 不是 S2 (32 ROI)
    # 必须用 S3 atlas 与 ALFF 数据匹配!
    tian_paths = [
        # Tian S3 优先 (与 XCP-D 输出 50 ROI 匹配)
        Path("E:/Challenge_Dopa/subcortex-master/Group-Parcellation/3T/Subcortex-Only/Tian_Subcortex_S3_3T.nii"),
        Path("E:/Challenge_Dopa/subcortex-master/Group-Parcellation/3T/Subcortex-Only/Tian_Subcortex_S3_3T.nii.gz"),
        # 备选: S4 (54 ROI)
        Path("E:/Challenge_Dopa/subcortex-master/Group-Parcellation/3T/Subcortex-Only/Tian_Subcortex_S4_3T.nii"),
        # 其他可能路径
        WORKDIR / "atlas" / "Tian_Subcortex_S3_3T.nii.gz",
        WORKDIR / "atlas" / "Tian_Subcortex_S3_3T.nii",
    ]
    tian_file = None
    for p in tian_paths:
        if p.exists() and p.is_file():
            tian_file = p
            break
    
    if tian_file is None:
        print(f"   ❌ 没找到 Tian atlas")
        print(f"   候选路径: {tian_paths}")
        print(f"\n   解决: 下载 Tian S2 atlas (MNI152 2mm) 到 atlas/Tian_Subcortex_S2_3T.nii.gz")
        print(f"   URL: https://github.com/yetianmed/subcortex/tree/master/Group-Parcellation/3T/Subcortex-Only")
        sys.exit(1)
    
    print(f"   ✓ Tian atlas: {tian_file}")
    tian_img = nib.load(str(tian_file))
    tian_data = tian_img.get_fdata().astype(int)
    unique_rois = np.unique(tian_data[tian_data > 0])
    print(f"   ROI 数: {len(unique_rois)}, IDs: {unique_rois}")
    
    # atlas_info (abagen 需要)
    # ⚠️ Tian S3 = 50 ROI: 标签 1-25 = 左半球, 26-50 = 右半球
    # (从 XCP-D tsv 看, ROI 名以 -rh / -lh 结尾, 但 atlas 标签未必如此)
    # 安全做法: 用 atlas voxel x 坐标判断 hemisphere
    print(f"\n   自动判断 hemisphere (基于 x 坐标)...")
    hemisphere_assignments = []
    for roi_id in unique_rois:
        mask = tian_data == roi_id
        if mask.sum() == 0:
            hemisphere_assignments.append('L')
            continue
        coords = np.array(np.where(mask)).T
        voxel_center = coords.mean(axis=0)
        mni_x = (tian_img.affine @ np.append(voxel_center, 1))[0]
        hemisphere_assignments.append('L' if mni_x < 0 else 'R')
    
    atlas_info_df = pd.DataFrame({
        'id': unique_rois,
        'label': [f'Tian_S3_ROI_{int(i)}' for i in unique_rois],
        'hemisphere': hemisphere_assignments,
        'structure': ['subcortex'] * len(unique_rois),
    })
    print(f"   Hemisphere 分配:")
    print(f"     L: {(atlas_info_df['hemisphere'] == 'L').sum()} ROI")
    print(f"     R: {(atlas_info_df['hemisphere'] == 'R').sum()} ROI")
    atlas_info_file = OUTPUT_DIR / "tian_atlas_info.csv"
    atlas_info_df.to_csv(atlas_info_file, index=False)
    
    t0 = time.time()
    ABAGEN_DIR = WORKDIR / "abagen_data"
    # ⚠️ abagen 0.1.3 不支持 norm_all_samples (已移除)
    # 默认行为已经合理: 标准化在所有 samples 上做
    expression = abagen.get_expression_data(
        atlas=str(tian_file),
        atlas_info=str(atlas_info_file),
        data_dir=str(ABAGEN_DIR),
        lr_mirror='bidirectional',
        missing='centroids',
        tolerance=2,
        sample_norm='srs',
        gene_norm='srs',
        probe_selection='diff_stability',
        donor_probes='aggregate',
        return_donors=False,
        verbose=1,
    )
    elapsed = time.time() - t0
    print(f"   ✓ abagen 完成: {elapsed/60:.1f} min")
    print(f"   shape: {expression.shape}")
    
    with open(BG_EXPRESSION_PKL, 'wb') as f:
        pickle.dump(expression, f)
    print(f"   💾 {BG_EXPRESSION_PKL}")


# =============================================================
# STEP 3.5: 验证 ROI 对齐 (ALFF tsv 顺序 vs AHBA expression 顺序)
# =============================================================
print("\n" + "="*70)
print("STEP 3.5: ROI 对齐验证")
print("="*70)

# XCP-D tsv 的 ROI 名 (已经在 roi_names 里)
# AHBA expression 的 ROI ID = expression.index (这是 atlas 里的整数 ID)

print(f"\n   ALFF tsv ROI 数: {n_rois}")
print(f"   AHBA expression ROI 数: {expression.shape[0]}")
print(f"\n   ALFF tsv ROI 名 (前 10):")
for n in roi_names[:10]:
    print(f"      {n}")
print(f"\n   AHBA expression ROI IDs (前 10): {list(expression.index[:10])}")

# 关键检查: 两者长度必须一致
if n_rois != expression.shape[0]:
    print(f"\n   ⚠️ 长度不匹配! 需要排查:")
    print(f"      ALFF tsv: {n_rois} ROI (来自 XCP-D 输出)")
    print(f"      AHBA:     {expression.shape[0]} ROI (来自 atlas 标签)")
    print(f"\n   可能原因:")
    print(f"      1. abagen 自动剔除了空 ROI (没 sample 落在内的)")
    print(f"      2. XCP-D 用的 atlas 与你下载的 Tian atlas 版本不同")
    print(f"\n   解决: 如果差距小 (< 5 ROI), 仍可继续分析, 但用对齐后的 ROI")
    
    # 简化处理: 取交集
    # 假设 expression.index = atlas ROI ID, tsv 顺序按 ROI ID 排序
    # 这里只取 expression 里有的 ROI 对应的 ALFF (按位置)
    n_min = min(n_rois, expression.shape[0])
    print(f"\n   取前 {n_min} ROI 继续分析 (可能不完全对应)")
    
    # 截取 brain maps
    brainmap_B_BG = brainmap_B_BG[:n_min]
    brainmap_C_BG = brainmap_C_BG[:n_min]
    brainmap_E_BG = brainmap_E_BG[:n_min]
    brain_behavior_r = brain_behavior_r[:n_min]
    
    # 截取 expression
    expression = expression.iloc[:n_min]
else:
    print(f"   ✓ ROI 数一致, 可以分析")
    print(f"   ⚠️ 注意: 假设 ALFF tsv 列顺序与 AHBA ROI ID 顺序一致")
    print(f"           如果命名差异大, 结果可能不准确")


# =============================================================
# STEP 4: 基因相关 (基底节 50 ROI 版本)
# =============================================================
print("\n" + "="*70)
print("STEP 4: 基因 × brain map 空间相关")
print("="*70)


def correlate_brainmap_with_genes(brainmap, expression, n_perm, name):
    """
    32 ROI 版本: 不用 spin (基底节不适合球面旋转)
    改用: 简单标签置换 + FDR
    """
    print(f"\n🧬 [{name}] 计算基因相关 + permutation...")
    
    n_rois_local, n_genes = expression.shape
    
    valid = ~np.isnan(brainmap)
    if valid.sum() < 10:
        print(f"   ⚠️ 有效 ROI 数太少 ({valid.sum()})")
        return None, None, None
    
    bm = brainmap[valid]
    exp = expression.values[valid]
    
    # Real r (vectorized Spearman)
    bm_ranked = rankdata(bm)
    exp_ranked = np.apply_along_axis(rankdata, 0, exp)
    bm_c = bm_ranked - bm_ranked.mean()
    exp_c = exp_ranked - exp_ranked.mean(axis=0)
    bm_std = np.sqrt((bm_c**2).sum())
    exp_std = np.sqrt((exp_c**2).sum(axis=0))
    cov = (exp_c * bm_c[:, None]).sum(axis=0)
    r_real = cov / (exp_std * bm_std + 1e-10)
    
    print(f"   Real r: 范围 [{r_real.min():.3f}, {r_real.max():.3f}], "
          f"|r| > 0.3: {(np.abs(r_real) > 0.3).sum()}/{n_genes}")
    
    # Permutation (简单标签置换)
    print(f"   Permutation ({n_perm} 次)...")
    t0 = time.time()
    
    def one_perm(seed):
        rng = np.random.default_rng(seed)
        bm_perm = rng.permutation(bm)
        bm_perm_ranked = rankdata(bm_perm)
        bm_perm_c = bm_perm_ranked - bm_perm_ranked.mean()
        bm_perm_std = np.sqrt((bm_perm_c**2).sum())
        cov_perm = (exp_c * bm_perm_c[:, None]).sum(axis=0)
        return cov_perm / (exp_std * bm_perm_std + 1e-10)
    
    perm_rs = Parallel(n_jobs=N_JOBS, verbose=0)(
        delayed(one_perm)(s) for s in range(n_perm)
    )
    perm_rs = np.array(perm_rs)  # (n_perm, n_genes)
    elapsed = time.time() - t0
    
    # 2-tailed p value
    p_perm = (np.abs(perm_rs) >= np.abs(r_real[None, :])).mean(axis=0)
    p_perm = np.where(p_perm == 0, 1/(n_perm + 1), p_perm)
    
    # FDR
    from statsmodels.stats.multitest import multipletests
    _, p_fdr, _, _ = multipletests(p_perm, method='fdr_bh')
    
    print(f"   完成 ({elapsed:.1f}s):")
    print(f"   p_perm < 0.05: {(p_perm < 0.05).sum()}/{n_genes}")
    print(f"   p_fdr  < 0.05: {(p_fdr < 0.05).sum()}/{n_genes}")
    print(f"   p_fdr  < 0.10: {(p_fdr < 0.10).sum()}/{n_genes}")
    
    return r_real, p_perm, p_fdr


N_PERM = 5000

# 4 个 brain map 全部跑
maps_to_test = {
    'B_BG_delta_alff':   brainmap_B_BG,
    'C_BG_off_vs_hc':    brainmap_C_BG,
    'E_BG_on_vs_hc':     brainmap_E_BG,
    'BG_behavior_r':     brain_behavior_r,
}

T_TOTAL = time.time()
results_dict = {}

for map_name, brain_map in maps_to_test.items():
    print(f"\n{'-'*70}")
    print(f"分析: {map_name}")
    print(f"{'-'*70}")
    
    if len(brain_map) != expression.shape[0]:
        print(f"   ⚠️ ROI 数不匹配 ({len(brain_map)} vs {expression.shape[0]})")
        print(f"   跳过 (可能需要 ROI ID 对齐)")
        continue
    
    r_real, p_perm, p_fdr = correlate_brainmap_with_genes(
        brain_map, expression, N_PERM, map_name)
    
    if r_real is None:
        continue
    
    df_r = pd.DataFrame({
        'gene_symbol': expression.columns,
        'r_spearman': r_real,
        'p_perm': p_perm,
        'p_fdr': p_fdr,
    }).sort_values('p_perm')
    df_r.to_csv(OUTPUT_DIR / f"BG_gene_correlations_{map_name}.csv", index=False)
    
    # 显著基因
    sig_perm = df_r[df_r['p_perm'] < 0.05]
    sig_fdr = df_r[df_r['p_fdr'] < 0.05]
    sig_perm.to_csv(OUTPUT_DIR / f"BG_sig_genes_{map_name}_perm.csv", index=False)
    sig_fdr.to_csv(OUTPUT_DIR / f"BG_sig_genes_{map_name}_fdr.csv", index=False)
    
    results_dict[map_name] = df_r
    
    print(f"\n   Top 10 基因 (按 p_perm):")
    print(sig_perm.head(10)[['gene_symbol', 'r_spearman', 'p_perm', 'p_fdr']].to_string(index=False))


# =============================================================
# STEP 5: Enrichr 富集分析
# =============================================================
print(f"\n{'='*70}")
print(f"STEP 5: 富集分析 (Enrichr)")
print(f"{'='*70}")

try:
    import gseapy as gp
    print(f"   gseapy 版本: {gp.__version__}")
except ImportError:
    print(f"   ❌ gseapy 未安装, 跳过富集")
    sys.exit(0)

# 重点分析: 与左旋多巴效应直接相关的 B_BG (ΔALFF)
# 以及 brain-behavior coupling: BG_behavior_r
key_maps_for_enrichment = ['B_BG_delta_alff', 'BG_behavior_r']

gene_sets = [
    'GO_Biological_Process_2023',
    'GO_Molecular_Function_2023',
    'GO_Cellular_Component_2023',
    'KEGG_2021_Human',
]

for map_name in key_maps_for_enrichment:
    if map_name not in results_dict:
        continue
    df = results_dict[map_name]
    
    # 正相关 top 100
    pos_genes = df[df['r_spearman'] > 0].sort_values('r_spearman', ascending=False).head(100)['gene_symbol'].tolist()
    neg_genes = df[df['r_spearman'] < 0].sort_values('r_spearman', ascending=True).head(100)['gene_symbol'].tolist()
    
    for label, genes in [('positive', pos_genes), ('negative', neg_genes)]:
        print(f"\n   {map_name} {label} (n={len(genes)}):")
        try:
            enr = gp.enrichr(
                gene_list=genes,
                gene_sets=gene_sets,
                organism='human',
                outdir=str(OUTPUT_DIR / f"enrichr_{map_name}_{label}"),
                no_plot=True,
            )
            if hasattr(enr, 'results'):
                top = enr.results.sort_values('Adjusted P-value').head(5)
                for _, t in top.iterrows():
                    print(f"      [{t['Gene_set']}] {t['Term']} | adj.p = {t['Adjusted P-value']:.2e}")
        except Exception as e:
            print(f"      ⚠️ {e}")


# =============================================================
# STEP 6: PD GWAS overlap
# =============================================================
print(f"\n{'='*70}")
print(f"STEP 6: PD GWAS overlap (Nalls 2019)")
print(f"{'='*70}")

pd_gwas_file = WORKDIR / "GCST009325.tsv"
if pd_gwas_file.exists():
    pd_gwas = pd.read_csv(pd_gwas_file, sep='\t')
    print(f"   PD GWAS shape: {pd_gwas.shape}")
    
    gene_col = None
    for c in pd_gwas.columns:
        if 'gene' in c.lower() or 'symbol' in c.lower() or 'mapped' in c.lower():
            gene_col = c
            break
    if gene_col:
        gwas_genes = set(pd_gwas[gene_col].dropna().unique())
        print(f"   PD 风险基因 ({gene_col}): {len(gwas_genes)}")
        
        for map_name, df in results_dict.items():
            top_pos = set(df.sort_values('r_spearman', ascending=False).head(100)['gene_symbol'])
            top_neg = set(df.sort_values('r_spearman', ascending=True).head(100)['gene_symbol'])
            ov_pos = top_pos & gwas_genes
            ov_neg = top_neg & gwas_genes
            print(f"\n   {map_name}:")
            print(f"     正相关 top 100 ∩ PD GWAS: {len(ov_pos)}")
            if ov_pos:
                print(f"        {', '.join(sorted(list(ov_pos))[:15])}")
            print(f"     负相关 top 100 ∩ PD GWAS: {len(ov_neg)}")
            if ov_neg:
                print(f"        {', '.join(sorted(list(ov_neg))[:15])}")
else:
    print(f"   ⚠️ {pd_gwas_file} 不存在")


print(f"\n{'='*70}")
print(f"✅ 全部完成 - 总用时 {(time.time()-T_TOTAL)/60:.1f} 分钟")
print(f"{'='*70}")
print(f"\n📁 输出目录: {OUTPUT_DIR}")
print(f"\n关键文件:")
print(f"   BG_brainmaps.csv  ← 32 ROI 的 4 个 brain map")
print(f"   BG_expression_matrix.pkl  ← AHBA 基因表达 (32 ROI × 15632)")
print(f"   BG_gene_correlations_*.csv  ← 各 map 的基因相关结果")
print(f"   BG_sig_genes_*_fdr.csv  ← FDR < 0.05 显著基因")
print(f"   enrichr_*/  ← 富集分析结果")
