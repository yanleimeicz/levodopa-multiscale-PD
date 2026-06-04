"""
Day 5 JuSpace 风格: per-subject 分子解码
=============================================================
完全复刻 JuSpace 原文 (Dukart et al. 2021 HBM) Figure 3 风格:

工作流 (per-subject):
  1. 每个 subject 一个 ALFF map → parcellate 到 400 ROI
  2. 每个 subject × 每个 PET → 一个 Spearman r → Fisher's z
  3. 三个对比 (PD-OFF vs HC, PD-ON vs HC, PD-ON vs OFF) × 10 PET → t 检验
  4. Bar + scatter 图 (Fisher's z, 95% CI, *** 显著)

输出:
  per_subject_pet_correlations.csv
  juspace_style_t_tests.csv
  Figure5_juspace_style.pdf
  Figure5b_PET_crosscorr.pdf
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from pathlib import Path

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

OUTPUT_DIR = WORKDIR / "molecular_decoding"
OUTPUT_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 9,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.bbox': 'tight',
})

PET_COLORS = {
    'D1':     '#3CAEA3', 'D2':     '#20639B',
    'DAT':    '#173F5F', 'FDOPA':  '#5D9CEC',
    'VMAT2':  '#F6D55C', 'NET':    '#9B59B6',
    'SERT':   '#ED553B', '5HT2a':  '#E74C3C',
    'VAChT':  '#27AE60', 'mGluR5': '#F39C12',
}


# ===== Step 1: 加载 PET 缓存 =====
print("="*70)
print("Day 5 JuSpace 风格: per-subject 分子解码")
print("="*70)

cache_file = OUTPUT_DIR / "pet_maps_parcellated.pkl"
if not cache_file.exists():
    print(f"❌ {cache_file} 不存在")
    print(f"   先跑 day5_juspace_local.py 生成 PET 缓存")
    sys.exit(1)

with open(cache_file, 'rb') as f:
    pet_maps = pickle.load(f)
print(f"\n✓ 加载 {len(pet_maps)} 个 PET 模板")
pet_names = list(pet_maps.keys())


# ===== Step 2: 加载 Schaefer 64k atlas (用于 cifti ALFF parcellation) =====
SCHAEFER_64K = WORKDIR / "atlas" / "Schaefer2018_400Parcels_7Networks_order_64k.dlabel.nii"
sch_64k_img = nib.load(str(SCHAEFER_64K))
sch_64k_data = sch_64k_img.get_fdata().squeeze().astype(int)
print(f"\n✓ Schaefer 64k atlas: {sch_64k_data.shape}, ROI 范围 {sch_64k_data.min()}-{sch_64k_data.max()}")


# ===== Step 3: 提取每个 subject ALFF → 400 ROI =====
print("\n📂 提取每个 subject 的 ALFF...")

master = pd.read_csv(WORKDIR / "Clinical data" / "master_clinical_imaging.csv")
if 'mean_FD' in master.columns:
    master = master[master['mean_FD'] < 0.5].copy()
print(f"   被试: {len(master)}")

ALFF_DIR = WORKDIR / "normalized_metrics_lenient" / "alff_z"
print(f"   ALFF 来源: {ALFF_DIR}")
print(f"   存在: {ALFF_DIR.exists()}")


def parcellate_cifti(alff_file, sch_64k_data, n_rois=400):
    """从 cifti dscalar 提取 400 ROI"""
    img = nib.load(str(alff_file))
    data = img.get_fdata().squeeze()
    if data.ndim > 1:
        data = data.flatten()
    
    # cifti 数据和 atlas 应该长度一致 (都是 91k 或都是 64k)
    n_min = min(len(data), len(sch_64k_data))
    data = data[:n_min]
    sch = sch_64k_data[:n_min]
    
    parcel = np.full(n_rois, np.nan)
    for roi in range(1, n_rois + 1):
        mask = sch == roi
        if mask.sum() > 0:
            vals = data[mask]
            vals = vals[~np.isnan(vals)]
            if len(vals) > 0:
                parcel[roi - 1] = vals.mean()
    return parcel


subj_alff = {}
missing = []
for _, row in master.iterrows():
    bids_id = row['bids_id']
    alff_file = ALFF_DIR / f"{bids_id}_alff_z.dscalar.nii"
    if not alff_file.exists():
        missing.append(bids_id)
        continue
    try:
        parcel = parcellate_cifti(alff_file, sch_64k_data)
        n_valid = (~np.isnan(parcel)).sum()
        if n_valid < 50:
            missing.append(bids_id)
            continue
        subj_alff[bids_id] = parcel
    except Exception as e:
        missing.append(bids_id)

print(f"   ✓ 成功提取: {len(subj_alff)}/{len(master)}")
if missing:
    print(f"   缺失/失败: {len(missing)} ({missing[:3]}...)")


# ===== Step 4: 每个 subject × 每个 PET 计算 Spearman =====
print("\n🔬 计算 per-subject Spearman 相关...")

records = []
for bids_id, alff_parcel in subj_alff.items():
    row = master[master['bids_id'] == bids_id].iloc[0]
    rec = {
        'bids_id': bids_id,
        'group': row['group'],
        'session': row.get('session', ''),
        'pair_id': row.get('pair_id', None),
    }
    
    for pet_name, pet_parcel in pet_maps.items():
        valid = ~(np.isnan(alff_parcel) | np.isnan(pet_parcel))
        if valid.sum() < 50:
            rec[f'r_{pet_name}'] = np.nan
            rec[f'z_{pet_name}'] = np.nan
            continue
        r, _ = stats.spearmanr(alff_parcel[valid], pet_parcel[valid])
        r_clip = np.clip(r, -0.999, 0.999)
        z = np.arctanh(r_clip)
        rec[f'r_{pet_name}'] = r
        rec[f'z_{pet_name}'] = z
    records.append(rec)

df = pd.DataFrame(records)
print(f"   ✓ {len(df)} subject × {len(pet_names)} PET = {len(df) * len(pet_names)} 相关")
df.to_csv(OUTPUT_DIR / "per_subject_pet_correlations.csv", index=False)


# ===== Step 5: 三个对比 t 检验 =====
print("\n🔬 三个对比 t 检验...")

contrasts = [
    {'name': 'PD-OFF vs HC',
     'a_filter': (df['group']=='PD') & (df['session']=='OFF'),
     'b_filter': (df['group']=='HC'),
     'paired': False},
    {'name': 'PD-ON vs HC',
     'a_filter': (df['group']=='PD') & (df['session']=='ON'),
     'b_filter': (df['group']=='HC'),
     'paired': False},
    {'name': 'PD-ON vs OFF',
     'a_filter': (df['group']=='PD') & (df['session']=='ON'),
     'b_filter': (df['group']=='PD') & (df['session']=='OFF'),
     'paired': True},
]

results_t = []
for c in contrasts:
    a_data = df[c['a_filter']].copy()
    b_data = df[c['b_filter']].copy()
    
    if c['paired']:
        common_pids = sorted(set(a_data['pair_id'].dropna()) & set(b_data['pair_id'].dropna()))
        a_data = a_data[a_data['pair_id'].isin(common_pids)].sort_values('pair_id')
        b_data = b_data[b_data['pair_id'].isin(common_pids)].sort_values('pair_id')
    
    print(f"\n   {c['name']}: A={len(a_data)}, B={len(b_data)}")
    
    for pet_name in pet_names:
        a_z = a_data[f'z_{pet_name}'].values
        b_z = b_data[f'z_{pet_name}'].values
        
        a_z_valid = a_z[~np.isnan(a_z)]
        b_z_valid = b_z[~np.isnan(b_z)]
        
        if len(a_z_valid) < 3 or len(b_z_valid) < 3:
            continue
        
        if c['paired']:
            # 严格配对: a 和 b 长度一样, NaN 同步去掉
            n_min = min(len(a_z), len(b_z))
            a_pair = a_z[:n_min]
            b_pair = b_z[:n_min]
            mask = ~(np.isnan(a_pair) | np.isnan(b_pair))
            t, p = stats.ttest_rel(a_pair[mask], b_pair[mask])
            n = mask.sum()
        else:
            t, p = stats.ttest_ind(a_z_valid, b_z_valid)
            n = len(a_z_valid) + len(b_z_valid)
        
        diff = a_z_valid.mean() - b_z_valid.mean()
        se = np.sqrt(a_z_valid.var(ddof=1)/len(a_z_valid) + b_z_valid.var(ddof=1)/len(b_z_valid))
        ci = 1.96 * se
        
        results_t.append({
            'contrast': c['name'],
            'pet_map': pet_name,
            't': t, 'p': p,
            'mean_a': a_z_valid.mean(),
            'mean_b': b_z_valid.mean(),
            'diff': diff,
            'ci_low': diff - ci, 'ci_high': diff + ci,
            'n': n,
            'paired': c['paired'],
        })

results_t_df = pd.DataFrame(results_t)

# Bonferroni 每个 contrast 内 10 比较
def bonf(group):
    g = group.copy()
    n = len(g)
    g['p_bonf'] = np.minimum(g['p'] * n, 1.0)
    g['sig_bonf'] = g['p_bonf'] < 0.05
    return g

results_t_df = results_t_df.groupby('contrast', group_keys=False).apply(bonf)

print(f"\n{'='*70}\nT 检验结果 (Bonferroni 每 contrast 10 比较)\n{'='*70}")
print(results_t_df.to_string(index=False))
results_t_df.to_csv(OUTPUT_DIR / "juspace_style_t_tests.csv", index=False)


# ===== Step 6: Figure 5 - JuSpace 风格 Bar + Scatter =====
print("\n📐 生成 Figure 5 (JuSpace 风格)...")

fig = plt.figure(figsize=(13, 11), facecolor='white')
gs = GridSpec(
    nrows=3, ncols=1,
    hspace=0.45,
    figure=fig,
    left=0.08, right=0.96, top=0.94, bottom=0.06,
)

contrast_letters = ['a', 'b', 'c']
np.random.seed(42)

for i, c in enumerate(contrasts):
    ax = fig.add_subplot(gs[i])
    
    a_data = df[c['a_filter']].copy()
    b_data = df[c['b_filter']].copy()
    if c['paired']:
        common_pids = sorted(set(a_data['pair_id'].dropna()) & set(b_data['pair_id'].dropna()))
        a_data = a_data[a_data['pair_id'].isin(common_pids)].sort_values('pair_id')
        b_data = b_data[b_data['pair_id'].isin(common_pids)].sort_values('pair_id')
    
    x_positions = np.arange(len(pet_names))
    
    for j, pet_name in enumerate(pet_names):
        a_z = a_data[f'z_{pet_name}'].values
        b_z = b_data[f'z_{pet_name}'].values
        
        if c['paired']:
            n_min = min(len(a_z), len(b_z))
            values = a_z[:n_min] - b_z[:n_min]
            values = values[~np.isnan(values)]
            ylabel_panel = "Fisher's z difference\n(ON − OFF)"
        else:
            values = a_z[~np.isnan(a_z)]
            ylabel_panel = "Fisher's z (Spearman rho)"
        
        if len(values) == 0:
            continue
        
        color = PET_COLORS.get(pet_name, '#888888')
        
        mean_val = values.mean()
        ci = 1.96 * values.std(ddof=1) / np.sqrt(len(values))
        
        # bar
        ax.bar(x_positions[j], mean_val, width=0.7,
            color=color, alpha=0.85,
            edgecolor='black', linewidth=0.5, zorder=2)
        
        # error bar
        ax.errorbar(x_positions[j], mean_val, yerr=ci,
            color='black', capsize=4, linewidth=1, zorder=3)
        
        # scatter
        jitter = np.random.normal(0, 0.08, size=len(values))
        ax.scatter(x_positions[j] + jitter, values,
            s=18, color=color, alpha=0.65,
            edgecolor='black', linewidth=0.3, zorder=5)
        
        # 显著性
        t_row = results_t_df[
            (results_t_df['contrast'] == c['name']) &
            (results_t_df['pet_map'] == pet_name)
        ]
        if len(t_row) > 0:
            p = t_row.iloc[0]['p']
            p_bonf = t_row.iloc[0]['p_bonf']
            
            if p_bonf < 0.001: stars = '***'
            elif p_bonf < 0.01: stars = '**'
            elif p_bonf < 0.05: stars = '*'
            elif p < 0.05: stars = '†'
            else: stars = ''
            
            if stars:
                # 位置: error bar 之上
                y_top = mean_val + ci if mean_val >= 0 else mean_val - ci
                offset = (np.abs(values).max() * 0.10) if mean_val >= 0 else -(np.abs(values).max() * 0.10)
                ax.text(x_positions[j], y_top + offset, stars,
                    ha='center', va='bottom' if mean_val >= 0 else 'top',
                    fontsize=11, fontweight='bold')
    
    ax.set_xticks(x_positions)
    ax.set_xticklabels(pet_names, fontsize=10)
    ax.set_ylabel(ylabel_panel, fontsize=10)
    ax.axhline(0, color='black', linewidth=0.5, alpha=0.5)
    
    ax.set_title(f'({contrast_letters[i]}) {c["name"]}',
        fontsize=12, fontweight='bold', loc='left', pad=8)
    
    ax.tick_params(labelsize=9, width=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(0.6)
    ax.spines['bottom'].set_linewidth(0.6)
    ax.grid(axis='y', linestyle=':', linewidth=0.3, alpha=0.5)
    ax.set_axisbelow(True)
    
    ax.text(0.99, 0.97, 'Error bars: 95% CI',
        transform=ax.transAxes, ha='right', va='top', fontsize=7,
        color='dimgray', style='italic')

plt.suptitle(
    'Figure 5. Spatial correlation between ALFF and PET-derived neurotransmitter maps',
    fontsize=13, fontweight='bold', y=0.99,
)

fig.text(0.5, 0.015,
    '† p<0.05 (uncorrected)   * p<0.05 (Bonferroni)   ** p<0.01   *** p<0.001',
    ha='center', fontsize=8, color='dimgray',
)

output_pdf = OUTPUT_DIR / "Figure5_juspace_style.pdf"
output_png = OUTPUT_DIR / "Figure5_juspace_style.png"
fig.savefig(output_pdf, dpi=300, facecolor='white', bbox_inches='tight')
fig.savefig(output_png, dpi=200, facecolor='white', bbox_inches='tight')
plt.close(fig)
print(f"   ✓ {output_pdf}")


# ===== Step 7: PET 互相关矩阵 (原文 Figure 2 风格) =====
print("\n📐 PET 互相关矩阵...")

pet_corr_matrix = np.zeros((len(pet_names), len(pet_names)))
for i, p1 in enumerate(pet_names):
    for j, p2 in enumerate(pet_names):
        v1 = pet_maps[p1]
        v2 = pet_maps[p2]
        valid = ~(np.isnan(v1) | np.isnan(v2))
        if valid.sum() < 50:
            pet_corr_matrix[i, j] = np.nan
        else:
            r, _ = stats.spearmanr(v1[valid], v2[valid])
            pet_corr_matrix[i, j] = r

fig, ax = plt.subplots(figsize=(8, 7), facecolor='white')

mask = np.triu(np.ones_like(pet_corr_matrix, dtype=bool), k=0)
plot_data = pet_corr_matrix.copy()
plot_data[mask] = np.nan

cmap = LinearSegmentedColormap.from_list(
    'PuOr', [(0.0, '#B2182B'), (0.5, '#F7F7F7'), (1.0, '#2166AC')],
)
cmap.set_bad('white')

im = ax.imshow(plot_data, cmap=cmap, vmin=-1, vmax=1, aspect='equal')

for i in range(len(pet_names)):
    for j in range(len(pet_names)):
        if i > j:
            val = pet_corr_matrix[i, j]
            if not np.isnan(val):
                color = 'white' if abs(val) > 0.55 else 'black'
                ax.text(j, i, f'{val:.2f}',
                    ha='center', va='center',
                    fontsize=9, color=color)

ax.set_xticks(range(len(pet_names)))
ax.set_yticks(range(len(pet_names)))
ax.set_xticklabels(pet_names, rotation=45, ha='right', fontsize=10)
ax.set_yticklabels(pet_names, fontsize=10)
ax.tick_params(length=0)

cbar = plt.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
cbar.set_label('Spearman correlation', fontsize=10)
cbar.ax.tick_params(labelsize=8)

ax.set_title('PET map cross-correlation matrix',
    fontsize=12, fontweight='bold', pad=10)

plt.tight_layout()
output = OUTPUT_DIR / "Figure5b_PET_crosscorr.pdf"
fig.savefig(output, dpi=300)
fig.savefig(str(output).replace('.pdf', '.png'), dpi=300)
plt.close(fig)
print(f"   ✓ {output}")


print(f"\n{'='*70}\n✅ 完成\n{'='*70}")
print(f"\n📁 输出 ({OUTPUT_DIR}):")
print(f"  per_subject_pet_correlations.csv  每个 subject × PET 的 r/z")
print(f"  juspace_style_t_tests.csv          T 检验全表")
print(f"  Figure5_juspace_style.pdf          主图 (3 panel)")
print(f"  Figure5b_PET_crosscorr.pdf         PET 互相关矩阵")
