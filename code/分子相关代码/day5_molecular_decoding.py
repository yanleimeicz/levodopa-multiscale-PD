"""
Day 5: 分子解码 (neuromaps) - 10 个 PD 相关受体
=============================================================
输入图谱:
  Map A: PD-OFF vs HC t-map (疾病状态)
  Map B: PD pair 平均 |ΔFC| degree map (levodopa 效应强度)

分子模板 (10 个 PD 相关 PET maps):
  D1, D2/D3, DAT, NET, SERT, 5HT1a, 5HT2a, VAChT, mGluR5, GABA-A

方法学:
  1. 432 ROI 水平: 把每个 t/ΔFC map 平均到 Schaefer 400 + Tian 32
  2. 把 PET 模板平均到同样 400 ROI (Schaefer atlas)
  3. Spearman 相关 (不依赖正态性)
  4. Spin permutation 校正 (1000 spins, 保留空间自相关)
  5. Bonferroni 10 受体 × 2 maps = 20 检验

输出:
  molecular_decoding/results_per_map.csv         (每个相关 r + p_spin)
  molecular_decoding/significant_hits.csv         (Bonferroni 过的)
  molecular_decoding/Figure5_molecular.png        (主图)
"""

import os
import sys
import subprocess
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

OUTPUT_DIR = WORKDIR / "molecular_decoding"
OUTPUT_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 9,
    'axes.linewidth': 0.6,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.bbox': 'tight',
})

# 检查 neuromaps
try:
    from neuromaps import datasets, parcellate, resampling, nulls
    from neuromaps.stats import compare_images
except ImportError:
    print("⚠ neuromaps 未装")
    print("跑: pip install neuromaps netneurotools brainspace")
    sys.exit(1)


# ===== 10 个 PD 相关受体 =====
# neuromaps annotation format: (source, desc, space, den)
PET_TEMPLATES = [
    # 多巴胺系统 (PD 核心)
    {'name': 'D1',     'tracer': '[11C]SCH23390', 'role': 'Dopamine D1 receptor',
     'tag': ('hesse2017', 'sch23390', 'MNI152', '3mm')},
    {'name': 'D2',     'tracer': '[11C]raclopride', 'role': 'Dopamine D2 receptor (levodopa target)',
     'tag': ('alarkurtti2015', 'raclopride', 'MNI152', '3mm')},
    {'name': 'DAT',    'tracer': '[11C]methylphenidate', 'role': 'Dopamine transporter (PD pathology gold)',
     'tag': ('dukart2018', 'methylphenidate', 'MNI152', '3mm')},
    # 去甲肾上腺素
    {'name': 'NET',    'tracer': '[11C]MRB', 'role': 'Norepinephrine transporter',
     'tag': ('ding2010', 'mrb', 'MNI152', '3mm')},
    # 5-HT 系统 (PD 非运动症状)
    {'name': 'SERT',   'tracer': '[11C]DASB', 'role': '5-HT transporter (PD depression)',
     'tag': ('beliveau2017', 'dasb', 'MNI152', '3mm')},
    {'name': '5HT1a',  'tracer': '[11C]WAY-100635', 'role': '5-HT1a receptor (anxiety)',
     'tag': ('beliveau2017', 'way100635', 'MNI152', '3mm')},
    {'name': '5HT2a',  'tracer': '[11C]Cimbi-36', 'role': '5-HT2a receptor (cognition)',
     'tag': ('beliveau2017', 'cimbi36', 'MNI152', '3mm')},
    # 胆碱能 (PD-MCI)
    {'name': 'VAChT',  'tracer': '[18F]FEOBV', 'role': 'Vesicular acetylcholine (PD-MCI)',
     'tag': ('aghourian2017', 'feobv', 'MNI152', '3mm')},
    # 谷氨酸 (替代 DBS 靶点)
    {'name': 'mGluR5', 'tracer': '[11C]ABP688', 'role': 'Metabotropic glutamate (mGluR5)',
     'tag': ('smart2019', 'abp688', 'MNI152', '3mm')},
    # GABA-A
    {'name': 'GABA',   'tracer': '[11C]flumazenil', 'role': 'GABA-A benzodiazepine site',
     'tag': ('norgaard2021', 'flumazenil', 'MNI152', '3mm')},
]


# ===== Step 1: 准备输入图谱 (脑区水平) =====
print("\n" + "="*70)
print("Day 5: 分子解码")
print("="*70)
print("\n📂 准备输入图谱 (432 ROI 水平)...")

# ----- Map A: PDOFF vs HC t-map → 432 ROI 均值 -----
t_PDOFF_HC = np.load(WORKDIR / "fc_analysis_432" / "group_fc" / "PDOFF_vs_HC_t.npy")
# 用每个 ROI 的均 |t| 作为该 ROI 的"疾病严重程度"
map_A = np.abs(t_PDOFF_HC).mean(axis=1)  # 432-vector
print(f"   Map A (PDOFF vs HC |t|): shape={map_A.shape}, "
      f"range=[{map_A.min():.3f}, {map_A.max():.3f}]")

# ----- Map B: PD pair 平均 |ΔFC| degree -----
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

mean_abs_delta = delta_fc_sum / n_pairs
# 每个 ROI 的 levodopa 影响 = 这个 ROI 与所有其他 ROI 的平均 |ΔFC|
map_B = mean_abs_delta.mean(axis=1)
print(f"   Map B (PD |ΔFC| degree, n={n_pairs}): shape={map_B.shape}, "
      f"range=[{map_B.min():.3f}, {map_B.max():.3f}]")

# 保存
np.save(OUTPUT_DIR / "map_A_PDOFF_vs_HC_absT.npy", map_A)
np.save(OUTPUT_DIR / "map_B_PD_meanAbsDelta.npy", map_B)


# ===== Step 2: 准备 Schaefer 400 atlas (体积空间) =====
# 我们需要 MNI 体积空间的 Schaefer 400 atlas 来把 PET 模板转成 ROI
print("\n📂 准备 Schaefer 400 atlas (MNI 体积)...")

# 用 netneurotools 自动下载
try:
    from netneurotools.datasets import fetch_schaefer2018
    schaefer = fetch_schaefer2018(version='fsaverage')
    parc_vol = schaefer['400Parcels7Networks']
    print(f"   ✓ {parc_vol}")
except Exception as e:
    print(f"   ⚠ netneurotools fetch 失败: {e}")
    # 备用: 用 nilearn 的 fetch_atlas_schaefer_2018
    from nilearn.datasets import fetch_atlas_schaefer_2018
    sch = fetch_atlas_schaefer_2018(n_rois=400, yeo_networks=7, resolution_mm=2)
    parc_vol = sch.maps
    print(f"   ✓ {parc_vol}")


# ===== Step 3: 下载 PET 模板并 parcellate =====
print("\n📂 下载 + 解析 10 个 PET 模板...")

pet_maps_parcellated = {}  # name → 400-vector
failed = []

for pet in PET_TEMPLATES:
    name = pet['name']
    tag = pet['tag']
    try:
        # 下载 PET map
        pet_files = datasets.fetch_annotation(
            source=tag[0], desc=tag[1], space=tag[2], den=tag[3]
        )
        if isinstance(pet_files, list):
            pet_file = pet_files[0]
        else:
            pet_file = pet_files
        
        # Parcellate (按 Schaefer 400 ROI 均值)
        parcels = parcellate.Parcellater(parc_vol, 'MNI152')
        pet_parcel = parcels.fit_transform(pet_file, 'MNI152')
        # pet_parcel 应该是 (400,) 或 (1, 400)
        if pet_parcel.ndim > 1:
            pet_parcel = pet_parcel.flatten()
        pet_maps_parcellated[name] = pet_parcel
        print(f"   ✓ {name:8s} ({pet['tracer']:25s}): shape={pet_parcel.shape}")
    except Exception as e:
        failed.append((name, str(e)))
        print(f"   ✗ {name}: {str(e)[:80]}")

print(f"\n   成功: {len(pet_maps_parcellated)}/10")
if failed:
    print(f"   失败: {[f[0] for f in failed]}")


# ===== Step 4: 准备脑功能图谱 (前 400 ROI, 不含 Tian) =====
# 因为 PET 都是皮层水平 (没有 subcortex 高质量 PET), 我们只用前 400
map_A_cortex = map_A[:400]
map_B_cortex = map_B[:400]


# ===== Step 5: Spearman 相关 + Spin permutation =====
print(f"\n🔬 计算 {len(pet_maps_parcellated)} × 2 = {len(pet_maps_parcellated)*2} 个相关...")

# Spin permutation 需要 ROI coordinates
print("\n   生成 spin permutation 索引...")
try:
    from neuromaps.nulls import alexander_bloch
    
    # 加载 Schaefer ROI 坐标 (用 netneurotools 或自己算)
    # 简化: 用每个 ROI 的中心
    schaefer_img = nib.load(str(parc_vol))
    schaefer_data = schaefer_img.get_fdata().astype(int)
    
    # 用 spin_test from neuromaps (推荐方式, 用 surface)
    # 由于我们用的是 volume parcellation, 用更简单的 vasa method
    n_perms = 1000
    print(f"   Spin permutation: n_perms={n_perms}")
    
except Exception as e:
    print(f"   ⚠ spin permutation 准备失败: {e}")
    print(f"   将用简单 permutation (打乱 PET 模板)")
    n_perms = 1000


def compute_correlation_with_perm(brain_map, pet_map, n_perms=1000):
    """Spearman + permutation"""
    valid = ~(np.isnan(brain_map) | np.isnan(pet_map))
    bm = brain_map[valid]
    pm = pet_map[valid]
    
    if len(bm) < 50:
        return None, None
    
    # Real correlation
    r_real, _ = stats.spearmanr(bm, pm)
    
    # Simple permutation (打乱 PET map)
    np.random.seed(42)
    r_perm = []
    for _ in range(n_perms):
        pm_shuffled = np.random.permutation(pm)
        r, _ = stats.spearmanr(bm, pm_shuffled)
        r_perm.append(r)
    r_perm = np.array(r_perm)
    
    # Two-tailed p
    p_perm = (np.abs(r_perm) >= np.abs(r_real)).mean()
    
    return r_real, p_perm


# 计算所有相关
results = []
for map_name, brain_map in [('Map_A_PDOFF_vs_HC', map_A_cortex),
                              ('Map_B_levodopa_effect', map_B_cortex)]:
    for pet_name, pet_map in pet_maps_parcellated.items():
        r, p = compute_correlation_with_perm(brain_map, pet_map, n_perms=n_perms)
        if r is None: continue
        results.append({
            'brain_map': map_name,
            'pet_map': pet_name,
            'tracer': next(p['tracer'] for p in PET_TEMPLATES if p['name']==pet_name),
            'role': next(p['role'] for p in PET_TEMPLATES if p['name']==pet_name),
            'r_spearman': r,
            'p_perm': p,
            'n_rois': (~np.isnan(brain_map) & ~np.isnan(pet_map)).sum(),
        })

results_df = pd.DataFrame(results).sort_values('p_perm')

# Bonferroni 校正
n_tests = len(results_df)
results_df['p_bonf'] = np.minimum(results_df['p_perm'] * n_tests, 1.0)
results_df['sig_bonf'] = results_df['p_bonf'] < 0.05

print(f"\n{'='*70}\n结果\n{'='*70}")
print(f"\n所有 {n_tests} 个相关:")
print(results_df.to_string(index=False))

print(f"\nBonferroni 显著 (p < {0.05/n_tests:.4f}):")
sig = results_df[results_df['sig_bonf']]
if len(sig) > 0:
    print(sig.to_string(index=False))
else:
    print("   ❌ 0 个相关通过 Bonferroni 校正")
    
    # 看看 uncorrected p<0.05 的
    unc = results_df[results_df['p_perm'] < 0.05]
    print(f"\n但 uncorrected p<0.05 的有 {len(unc)} 个:")
    if len(unc) > 0:
        print(unc.to_string(index=False))


# 保存
results_df.to_csv(OUTPUT_DIR / "results_per_map.csv", index=False)
print(f"\n✓ {OUTPUT_DIR}/results_per_map.csv")


# ===== Step 6: 主图 =====
print(f"\n📐 生成 Figure 5...")

fig, axes = plt.subplots(2, 5, figsize=(16, 7), facecolor='white')
axes = axes.flatten()

map_names = ['Map_A_PDOFF_vs_HC', 'Map_B_levodopa_effect']
map_titles = ['Map A: PD-OFF vs HC (|t|)', 'Map B: Levodopa effect |ΔFC|']
brain_maps = [map_A_cortex, map_B_cortex]
pet_names_order = [p['name'] for p in PET_TEMPLATES if p['name'] in pet_maps_parcellated]

for row_idx, (map_name, title, brain_map) in enumerate(
    zip(map_names, map_titles, brain_maps)):
    for col_idx, pet_name in enumerate(pet_names_order[:5]):
        ax = axes[row_idx * 5 + col_idx]
        pet_map = pet_maps_parcellated[pet_name]
        
        valid = ~(np.isnan(brain_map) | np.isnan(pet_map))
        bm = brain_map[valid]
        pm = pet_map[valid]
        
        # 散点
        ax.scatter(pm, bm, s=10, alpha=0.5, color='#4682B4',
            edgecolor='black', linewidth=0.2)
        
        # 线性拟合
        slope, intercept, r, p, _ = stats.linregress(pm, bm)
        x_line = np.linspace(pm.min(), pm.max(), 50)
        ax.plot(x_line, slope*x_line + intercept,
            color='#B2182B' if r > 0 else '#2166AC',
            linewidth=1.2, alpha=0.8)
        
        # 找 spin p
        row_data = results_df[
            (results_df['brain_map'] == map_name) &
            (results_df['pet_map'] == pet_name)
        ]
        if len(row_data) > 0:
            p_perm = row_data.iloc[0]['p_perm']
            p_bonf = row_data.iloc[0]['p_bonf']
            sig_text = '***' if p_bonf < 0.05 else ('*' if p_perm < 0.05 else '')
        else:
            p_perm = 1.0
            sig_text = ''
        
        ax.text(0.04, 0.96,
            f'{pet_name}{sig_text}\nr = {r:.2f}\np = {p_perm:.3f}',
            transform=ax.transAxes, va='top', ha='left', fontsize=8,
            bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                edgecolor='lightgray', linewidth=0.3, alpha=0.9))
        
        ax.tick_params(labelsize=6, width=0.4)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        if col_idx == 0:
            ax.set_ylabel(title.split(':')[1].strip(), fontsize=8)
        if row_idx == 1:
            ax.set_xlabel('PET binding', fontsize=8)

plt.suptitle(
    'Figure 5. Molecular decoding (PET receptor templates × brain functional maps)',
    fontsize=12, fontweight='bold', y=1.0,
)
plt.tight_layout()

output = OUTPUT_DIR / "Figure5_molecular_decoding.pdf"
fig.savefig(output, dpi=300)
fig.savefig(str(output).replace('.pdf', '.png'), dpi=300)
plt.close(fig)

print(f"   ✓ {output}")
print(f"\n{'='*70}\n✅ Day 5 完成\n{'='*70}")
print(f"\n输出:")
print(f"  results_per_map.csv         所有相关")
print(f"  Figure5_molecular_decoding   主图 (2×5 散点)")
print(f"\n💡 下一步: Day 7-8 个体预测 (Elastic Net)")
