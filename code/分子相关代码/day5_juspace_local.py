"""
Day 5 终版: 分子解码 (基于 JuSpace 本地 PET)
=============================================================
完全本地化, 不依赖 neuromaps 在线下载.

PET 模板 (10 个 PD 最相关, 来自 JuSpace v2.1):
  D1_SCH23390_c11.nii            - 多巴胺 D1
  D2_RACLOPRIDE_c11.nii          - levodopa 直接靶点 ⭐
  DAT_DATSPECT.nii               - PD 退化金标准 ⭐⭐
  FDOPA_f18.nii                  - PD 临床诊断 ⭐⭐
  VMAT2_dtbz_HC76_larsen2020.nii - 多巴胺合成 ⭐
  NAT_MRB_c11.nii                - 去甲肾上腺素
  SERT_dasb_hc100_beliveau.nii   - PD 抑郁
  5HT2a_cimbi_hc29_beliveau.nii  - 认知
  VAChT_feobv_hc18_aghourian.nii - PD-MCI 胆碱能 ⭐
  mGluR5_abp_hc73_smart.nii      - 谷氨酸

输入图谱:
  Map A: PDOFF vs HC 432 ROI |t|        (疾病状态)
  Map B: PD pair 平均 |ΔFC| degree      (levodopa 效应)
  
只用前 400 ROI (Schaefer 皮层) - PET 模板皮层质量更好

方法:
  1. 把所有 PET nii 重采样到 Schaefer 400 atlas 空间
  2. 用 Schaefer atlas 把 PET 平均到 400 个 ROI
  3. Spearman 相关 + 1000 次置换
  4. Bonferroni 校正 (20 个比较)
  
输出:
  molecular_decoding/
    results_per_map.csv
    pet_maps_parcellated.pkl
    Figure5_molecular_decoding.pdf
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
from scipy import stats
from nilearn.image import resample_to_img, load_img
from pathlib import Path

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

PET_DIR = Path('E:/Challenge_Dopa/JuSpace-JuSpace_v2.1/JuSpace_v2/PETatlas')
OUTPUT_DIR = WORKDIR / "molecular_decoding"
OUTPUT_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 9,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.bbox': 'tight',
})

# ===== 10 个 PD 相关 PET 模板 =====
PET_TEMPLATES = [
    {'name': 'D1',     'file': 'D1_SCH23390_c11.nii',            'role': 'Dopamine D1 (motor)'},
    {'name': 'D2',     'file': 'D2_RACLOPRIDE_c11.nii',          'role': 'Dopamine D2 (levodopa target)'},
    {'name': 'DAT',    'file': 'DAT_DATSPECT.nii',               'role': 'Dopamine transporter (PD gold)'},
    {'name': 'FDOPA',  'file': 'FDOPA_f18.nii',                  'role': 'F-DOPA (PD diagnostic gold)'},
    {'name': 'VMAT2',  'file': 'VMAT2_dtbz_HC76_larsen2020.nii', 'role': 'VMAT2 (dopamine synthesis)'},
    {'name': 'NET',    'file': 'NAT_MRB_c11.nii',                'role': 'Norepinephrine transporter'},
    {'name': 'SERT',   'file': 'SERT_dasb_hc100_beliveau.nii',   'role': '5HT transporter (PD depression)'},
    {'name': '5HT2a',  'file': '5HT2a_cimbi_hc29_beliveau.nii',  'role': '5HT2a (cognition)'},
    {'name': 'VAChT',  'file': 'VAChT_feobv_hc18_aghourian.nii', 'role': 'Cholinergic VAChT (PD-MCI)'},
    {'name': 'mGluR5', 'file': 'mGluR5_abp_hc73_smart.nii',      'role': 'Glutamate mGluR5'},
]


# ===== Step 1: 获取 Schaefer 400 atlas (MNI volume) =====
print("="*70)
print("Day 5 终版: 分子解码 (JuSpace 本地 PET)")
print("="*70)

print("\n📂 第 1 步: 获取 Schaefer 400 MNI volume atlas...")

ATLAS_PATH = None
candidates = [
    WORKDIR / "atlas" / "Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.nii.gz",
    WORKDIR / "atlas" / "Schaefer2018_400Parcels_7Networks_order_FSLMNI152_1mm.nii.gz",
    WORKDIR / "atlas" / "Schaefer2018_400Parcels_7Networks_order.nii.gz",
]
for c in candidates:
    if c.exists():
        ATLAS_PATH = c
        print(f"   ✓ 找到本地: {c}")
        break

if ATLAS_PATH is None:
    print(f"   本地未找到, 自动从 nilearn 下载...")
    from nilearn.datasets import fetch_atlas_schaefer_2018
    sch = fetch_atlas_schaefer_2018(n_rois=400, yeo_networks=7, resolution_mm=2)
    ATLAS_PATH = Path(sch.maps)
    print(f"   ✓ 下载到: {ATLAS_PATH}")

# 加载 Schaefer atlas
atlas_img = load_img(str(ATLAS_PATH))
atlas_data = atlas_img.get_fdata().astype(int)
print(f"   Atlas shape: {atlas_data.shape}, affine voxel size: {abs(atlas_img.affine[0,0])} mm")
print(f"   ROI 范围: {atlas_data.min()}-{atlas_data.max()}")


# ===== Step 2: parcellate PET 模板 =====
print(f"\n📂 第 2 步: parcellate {len(PET_TEMPLATES)} 个 PET 模板...")

def parcellate_volume(vol_img, atlas_img, atlas_data, n_rois=400):
    """把体积图像按 atlas ROI 求均值"""
    # 重采样到 atlas 空间
    vol_resampled = resample_to_img(vol_img, atlas_img, interpolation='linear')
    vol_data = vol_resampled.get_fdata()
    
    # 处理 4D (有些 PET 是 4D, 取第一个 volume)
    if vol_data.ndim == 4:
        vol_data = vol_data[..., 0]
    
    parcel_values = np.full(n_rois, np.nan)
    for roi in range(1, n_rois + 1):
        mask = atlas_data == roi
        if mask.sum() > 0:
            vals = vol_data[mask]
            vals = vals[~np.isnan(vals)]
            if len(vals) > 0:
                parcel_values[roi - 1] = vals.mean()
    return parcel_values


pet_maps_parcellated = {}
failed = []

for pet in PET_TEMPLATES:
    pet_file = PET_DIR / pet['file']
    if not pet_file.exists():
        failed.append((pet['name'], '文件不存在'))
        print(f"   ✗ {pet['name']}: 文件不存在 ({pet['file']})")
        continue
    
    try:
        vol_img = load_img(str(pet_file))
        parcel = parcellate_volume(vol_img, atlas_img, atlas_data, n_rois=400)
        
        n_valid = (~np.isnan(parcel)).sum()
        pet_maps_parcellated[pet['name']] = parcel
        print(f"   ✓ {pet['name']:8s}: {pet['file']:50s} "
              f"n_valid={n_valid}/400, range=[{np.nanmin(parcel):.3f}, {np.nanmax(parcel):.3f}]")
    except Exception as e:
        failed.append((pet['name'], str(e)[:100]))
        print(f"   ✗ {pet['name']}: {str(e)[:80]}")

print(f"\n   成功 parcellate: {len(pet_maps_parcellated)}/{len(PET_TEMPLATES)}")

# 保存
with open(OUTPUT_DIR / "pet_maps_parcellated.pkl", 'wb') as f:
    pickle.dump(pet_maps_parcellated, f)


# ===== Step 3: 准备 brain maps =====
print(f"\n📂 第 3 步: 准备 432 ROI brain maps...")

# Map A: PDOFF vs HC 的 |t|
t_PDOFF_HC = np.load(WORKDIR / "fc_analysis_432" / "group_fc" / "PDOFF_vs_HC_t.npy")
map_A = np.abs(t_PDOFF_HC).mean(axis=1)
print(f"   Map A (PDOFF vs HC |t|): shape={map_A.shape}")

# Map B: PD pair 平均 |ΔFC| degree
master = pd.read_csv(WORKDIR / "Clinical data" / "master_clinical_imaging.csv")
pd_off = master[(master['group']=='PD') & (master['session']=='OFF')]
pd_on = master[(master['group']=='PD') & (master['session']=='ON')]
pair_ids = sorted(set(pd_off['pair_id']) & set(pd_on['pair_id']))

fc_dir = WORKDIR / "fc_analysis_432" / "fc_matrices"
delta_fc_sum = np.zeros((432, 432))
n_pairs = 0
for pid in pair_ids:
    bid_off = pd_off[pd_off['pair_id']==pid].iloc[0]['bids_id']
    bid_on = pd_on[pd_on['pair_id']==pid].iloc[0]['bids_id']
    off_f = fc_dir / f"{bid_off}_fc.npy"
    on_f = fc_dir / f"{bid_on}_fc.npy"
    if not (off_f.exists() and on_f.exists()): continue
    delta = np.load(off_f) - np.load(on_f)
    delta_fc_sum += np.abs(delta)
    n_pairs += 1
map_B = (delta_fc_sum / n_pairs).mean(axis=1)
print(f"   Map B (PD |ΔFC| degree, n={n_pairs}): shape={map_B.shape}")

# 只用前 400 ROI (Schaefer 皮层部分, 因为 PET 是皮层水平为主)
map_A_cortex = map_A[:400]
map_B_cortex = map_B[:400]

np.save(OUTPUT_DIR / "map_A_PDOFF_vs_HC_absT.npy", map_A_cortex)
np.save(OUTPUT_DIR / "map_B_PD_meanAbsDelta.npy", map_B_cortex)


# ===== Step 4: Spearman + permutation =====
print(f"\n🔬 第 4 步: 计算相关 ({len(pet_maps_parcellated)} × 2 = {len(pet_maps_parcellated)*2})...")

def compute_correlation(brain_map, pet_map, n_perms=1000):
    valid = ~(np.isnan(brain_map) | np.isnan(pet_map))
    bm = brain_map[valid]
    pm = pet_map[valid]
    if len(bm) < 50:
        return None, None, len(bm)
    
    r_real, _ = stats.spearmanr(bm, pm)
    
    np.random.seed(42)
    r_perm = []
    for _ in range(n_perms):
        pm_shuffled = np.random.permutation(pm)
        r, _ = stats.spearmanr(bm, pm_shuffled)
        r_perm.append(r)
    r_perm = np.array(r_perm)
    p_perm = (np.abs(r_perm) >= np.abs(r_real)).mean()
    
    return r_real, p_perm, len(bm)


results = []
for map_name, brain_map in [('Map_A_PDOFF_vs_HC', map_A_cortex),
                              ('Map_B_levodopa_effect', map_B_cortex)]:
    for pet_name, pet_map in pet_maps_parcellated.items():
        r, p, n = compute_correlation(brain_map, pet_map, n_perms=1000)
        if r is None: continue
        
        pet_info = next(p for p in PET_TEMPLATES if p['name']==pet_name)
        results.append({
            'brain_map': map_name,
            'pet_map': pet_name,
            'role': pet_info['role'],
            'r_spearman': r,
            'p_perm': p,
            'n_rois': n,
        })

if len(results) == 0:
    print(f"❌ 无有效相关")
    sys.exit(1)

results_df = pd.DataFrame(results).sort_values('p_perm')

# Bonferroni
n_tests = len(results_df)
results_df['p_bonf'] = np.minimum(results_df['p_perm'] * n_tests, 1.0)
results_df['sig_bonf'] = results_df['p_bonf'] < 0.05

print(f"\n{'='*70}")
print(f"全部相关 (n_tests={n_tests}, Bonferroni 阈值 p<{0.05/n_tests:.4f})")
print(f"{'='*70}")
print(results_df.to_string(index=False))

sig = results_df[results_df['sig_bonf']]
print(f"\n⭐ Bonferroni 显著: {len(sig)} 个")
if len(sig) > 0:
    print(sig[['brain_map', 'pet_map', 'r_spearman', 'p_perm', 'p_bonf', 'role']].to_string(index=False))

unc = results_df[(results_df['p_perm'] < 0.05) & (~results_df['sig_bonf'])]
print(f"\n趋势显著 (uncorr p<0.05): {len(unc)} 个")
if len(unc) > 0:
    print(unc[['brain_map', 'pet_map', 'r_spearman', 'p_perm', 'role']].to_string(index=False))


# 保存
results_df.to_csv(OUTPUT_DIR / "results_per_map.csv", index=False)
print(f"\n✓ {OUTPUT_DIR}/results_per_map.csv")


# ===== Step 5: Figure 5 =====
print(f"\n📐 第 5 步: 生成 Figure 5...")

pet_names_order = [p['name'] for p in PET_TEMPLATES if p['name'] in pet_maps_parcellated]
n_pets = len(pet_names_order)

fig, axes = plt.subplots(2, n_pets, figsize=(2.5*n_pets, 6), facecolor='white')
if n_pets == 1: axes = axes.reshape(-1, 1)

map_names = ['Map_A_PDOFF_vs_HC', 'Map_B_levodopa_effect']
map_titles = ['PD-OFF vs HC (|t|)', 'Levodopa effect |ΔFC|']
brain_maps = [map_A_cortex, map_B_cortex]

for row_idx, (map_name, title, brain_map) in enumerate(
    zip(map_names, map_titles, brain_maps)):
    for col_idx, pet_name in enumerate(pet_names_order):
        ax = axes[row_idx, col_idx]
        pet_map = pet_maps_parcellated[pet_name]
        
        valid = ~(np.isnan(brain_map) | np.isnan(pet_map))
        bm = brain_map[valid]
        pm = pet_map[valid]
        
        ax.scatter(pm, bm, s=8, alpha=0.5, color='#4682B4',
            edgecolor='black', linewidth=0.15)
        
        slope, intercept, r, p, _ = stats.linregress(pm, bm)
        x_line = np.linspace(pm.min(), pm.max(), 50)
        ax.plot(x_line, slope*x_line + intercept,
            color='#B2182B' if r > 0 else '#2166AC',
            linewidth=1.2, alpha=0.85)
        
        row_data = results_df[
            (results_df['brain_map'] == map_name) &
            (results_df['pet_map'] == pet_name)
        ]
        if len(row_data) > 0:
            p_perm = row_data.iloc[0]['p_perm']
            p_bonf = row_data.iloc[0]['p_bonf']
            sig_text = '***' if p_bonf < 0.05 else ('*' if p_perm < 0.05 else '')
        else:
            sig_text = ''; p_perm = 1.0
        
        ax.text(0.04, 0.96,
            f'{pet_name}{sig_text}\nr={r:.2f}\np={p_perm:.3f}',
            transform=ax.transAxes, va='top', ha='left', fontsize=7,
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                edgecolor='lightgray', linewidth=0.3, alpha=0.9))
        
        ax.tick_params(labelsize=6, width=0.4)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        if col_idx == 0:
            ax.set_ylabel(title, fontsize=8)
        if row_idx == 1:
            ax.set_xlabel('PET', fontsize=7)

plt.suptitle('Figure 5. Molecular decoding (Spearman + 1000 perm)',
    fontsize=11, fontweight='bold', y=1.0)
plt.tight_layout()

output = OUTPUT_DIR / "Figure5_molecular_decoding.pdf"
fig.savefig(output, dpi=300)
fig.savefig(str(output).replace('.pdf', '.png'), dpi=300)
plt.close(fig)

print(f"   ✓ {output}")

# Top 10 单独画大图
print(f"\n📐 Top 10 显著的相关单独大图...")

top_10 = results_df.head(10)
fig, axes = plt.subplots(2, 5, figsize=(15, 6), facecolor='white')
axes = axes.flatten()

for i, (_, row) in enumerate(top_10.iterrows()):
    if i >= 10: break
    ax = axes[i]
    
    if row['brain_map'] == 'Map_A_PDOFF_vs_HC':
        bm = map_A_cortex; bm_title = 'PD-OFF vs HC'
    else:
        bm = map_B_cortex; bm_title = 'Levodopa'
    pm = pet_maps_parcellated[row['pet_map']]
    
    valid = ~(np.isnan(bm) | np.isnan(pm))
    bm_v = bm[valid]; pm_v = pm[valid]
    
    ax.scatter(pm_v, bm_v, s=14, alpha=0.6, color='#4682B4',
        edgecolor='black', linewidth=0.2)
    slope, intercept, r, p, _ = stats.linregress(pm_v, bm_v)
    x_line = np.linspace(pm_v.min(), pm_v.max(), 50)
    ax.plot(x_line, slope*x_line + intercept,
        color='#B2182B' if r > 0 else '#2166AC',
        linewidth=1.5, alpha=0.85)
    
    sig_text = '***' if row['p_bonf']<0.05 else ('*' if row['p_perm']<0.05 else '')
    ax.set_title(f"{bm_title}\n×  {row['pet_map']} {sig_text}",
        fontsize=10, pad=4)
    ax.text(0.04, 0.96,
        f"r = {row['r_spearman']:.3f}\nperm p = {row['p_perm']:.3f}\nbonf p = {row['p_bonf']:.3f}",
        transform=ax.transAxes, va='top', ha='left', fontsize=8,
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
            edgecolor='lightgray', linewidth=0.3, alpha=0.92))
    
    ax.tick_params(labelsize=7, width=0.4)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

# 隐藏多余 axes
for i in range(len(top_10), 10):
    axes[i].axis('off')

plt.suptitle('Figure 5b. Top 10 brain × molecular correlations',
    fontsize=12, fontweight='bold', y=1.0)
plt.tight_layout()

output2 = OUTPUT_DIR / "Figure5b_top10.pdf"
fig.savefig(output2, dpi=300)
fig.savefig(str(output2).replace('.pdf', '.png'), dpi=300)
plt.close(fig)
print(f"   ✓ {output2}")


print(f"\n{'='*70}\n✅ Day 5 完成\n{'='*70}")
print(f"\n输出: {OUTPUT_DIR}/")
print(f"  results_per_map.csv             所有相关结果")
print(f"  pet_maps_parcellated.pkl        缓存的 PET 数据")
print(f"  Figure5_molecular_decoding.pdf  10 个 PET × 2 map 网格")
print(f"  Figure5b_top10.pdf              Top 10 大图")
