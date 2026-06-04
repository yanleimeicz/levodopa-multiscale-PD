"""
Figure 5 v4: 最终修复
=============================================================
修复 v3 的两个问题:
  1. 主图: 显著性 * 被散点遮挡 → 把 y_max 用 scatter+CI 最大值算, 星号往上抬
  2. 相关矩阵: 椭圆和数字分开 → 改成下三角合一 (椭圆作背景, 数字叠加)
                                    上三角空白 (匹配 JuSpace 原文)
"""

import os
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Ellipse
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from scipy import stats
from pathlib import Path

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

OUTPUT_DIR = WORKDIR / "molecular_decoding"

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

pet_names = ['D1', 'D2', 'DAT', 'FDOPA', 'VMAT2', 'NET', 'SERT', '5HT2a', 'VAChT', 'mGluR5']

df = pd.read_csv(OUTPUT_DIR / "per_subject_pet_correlations.csv")
t_df = pd.read_csv(OUTPUT_DIR / "juspace_style_t_tests.csv")

with open(OUTPUT_DIR / "pet_maps_parcellated.pkl", 'rb') as f:
    pet_maps = pickle.load(f)


# =============================================================
# Figure 5 主图: bar + scatter, 星号上抬避免遮挡
# =============================================================
print(f"\n📐 Figure 5 主图 v4...")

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

fig = plt.figure(figsize=(13, 12), facecolor='white')
gs = GridSpec(
    nrows=3, ncols=1,
    hspace=0.45,
    figure=fig,
    left=0.07, right=0.97, top=0.94, bottom=0.06,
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
    
    # Step 1: 收集所有数据
    bar_data_list = []
    
    for j, pet_name in enumerate(pet_names):
        a_z = a_data[f'z_{pet_name}'].values
        b_z = b_data[f'z_{pet_name}'].values
        
        if c['paired']:
            n_min = min(len(a_z), len(b_z))
            values = a_z[:n_min] - b_z[:n_min]
            values = values[~np.isnan(values)]
        else:
            values = a_z[~np.isnan(a_z)]
        
        if len(values) == 0:
            bar_data_list.append(None); continue
        
        mean_val = values.mean()
        ci = 1.96 * values.std(ddof=1) / np.sqrt(len(values))
        bar_data_list.append({
            'pet': pet_name, 'mean': mean_val, 'ci': ci,
            'values': values, 'color': PET_COLORS[pet_name],
            'scatter_max': values.max(), 'scatter_min': values.min(),
        })
    
    # 全局 y 范围 (包括 scatter 最值)
    all_max = max(bd['scatter_max'] for bd in bar_data_list if bd is not None)
    all_min = min(bd['scatter_min'] for bd in bar_data_list if bd is not None)
    y_range_global = all_max - all_min
    
    # ===== 显著性 y 位置: 远高于 scatter (统一高度, 错落避让) =====
    # 整个 panel 的统一星号 y 位置
    y_star_baseline = all_max + y_range_global * 0.08
    
    # Step 2: 画 bar + scatter
    for j, bd in enumerate(bar_data_list):
        if bd is None: continue
        
        ax.bar(x_positions[j], bd['mean'], width=0.7,
            color=bd['color'], alpha=0.85,
            edgecolor='black', linewidth=0.5, zorder=2)
        
        ax.errorbar(x_positions[j], bd['mean'], yerr=bd['ci'],
            color='black', capsize=4, linewidth=1, zorder=3)
        
        jitter = np.random.normal(0, 0.07, size=len(bd['values']))
        ax.scatter(x_positions[j] + jitter, bd['values'],
            s=18, color=bd['color'], alpha=0.6,
            edgecolor='black', linewidth=0.3, zorder=5)
    
    # Step 3: 显著性标记 (统一高度, 高于所有散点)
    for j, bd in enumerate(bar_data_list):
        if bd is None: continue
        
        t_row = t_df[(t_df['contrast'] == c['name']) & (t_df['pet_map'] == bd['pet'])]
        if len(t_row) == 0: continue
        
        p_unc = t_row.iloc[0]['p']
        p_bonf = t_row.iloc[0]['p_bonf']
        
        if p_bonf < 0.001:    stars = '***'
        elif p_bonf < 0.01:    stars = '**'
        elif p_bonf < 0.05:    stars = '*'
        elif p_unc < 0.05:     stars = '†'
        else:                  stars = ''
        
        if not stars: continue
        
        # 星号位置: 统一在 y_star_baseline
        ax.text(x_positions[j], y_star_baseline, stars,
            ha='center', va='bottom',
            fontsize=14, fontweight='bold', color='black', zorder=10)
    
    # Step 4: 轴
    ax.set_xticks(x_positions)
    ax.set_xticklabels(pet_names, fontsize=10)
    
    if c['paired']:
        ax.set_ylabel("Fisher's z difference\n(ON − OFF)", fontsize=10)
    else:
        ax.set_ylabel("Fisher's z (Spearman ρ)", fontsize=10)
    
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
    
    # ⭐ 关键修复: y 范围明确包含 y_star_baseline + buffer
    ax.set_ylim(all_min - y_range_global*0.05, 
                y_star_baseline + y_range_global*0.06)
    
    # CI note (放右上, 避开星号区)
    ax.text(0.99, 0.97, 'Error bars represent 95% confidence interval',
        transform=ax.transAxes, ha='right', va='top', fontsize=7,
        color='dimgray', style='italic')

plt.suptitle(
    'Figure 5. Spatial correlation between ALFF and PET neurotransmitter maps',
    fontsize=13, fontweight='bold', y=0.98,
)

fig.text(0.5, 0.015,
    '† p<0.05 (uncorrected)   * p<0.05 (Bonferroni)   ** p<0.01 (Bonferroni)   *** p<0.001 (Bonferroni)',
    ha='center', fontsize=9, color='dimgray',
)

output_pdf = OUTPUT_DIR / "Figure5_juspace_v4.pdf"
output_png = OUTPUT_DIR / "Figure5_juspace_v4.png"
fig.savefig(output_pdf, dpi=300, facecolor='white', bbox_inches='tight')
fig.savefig(output_png, dpi=200, facecolor='white', bbox_inches='tight')
plt.close(fig)
print(f"  ✓ {output_png}")


# =============================================================
# Figure 5b: 椭圆+数字合一 (严格 JuSpace 原文风格)
# =============================================================
print(f"\n📐 Figure 5b v4 (椭圆+数字同 cell)...")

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

fig, ax = plt.subplots(figsize=(10, 9), facecolor='white')

cmap = LinearSegmentedColormap.from_list(
    'JuSpace_div',
    [(0.0, '#B2182B'),
     (0.25, '#EF8A62'),
     (0.5, '#F7F7F7'),
     (0.75, '#67A9CF'),
     (1.0, '#2166AC')],
)
norm = Normalize(vmin=-1, vmax=1)

n = len(pet_names)

# ⭐ 关键修复: 椭圆 + 数字 在同一个 cell (下三角 i > j)
for i in range(n):
    for j in range(n):
        if i > j:  # 严格下三角 (不含对角线)
            r = pet_corr_matrix[i, j]
            if np.isnan(r): continue
            
            # 椭圆 (作背景)
            width_e = 0.85
            height_e = 0.85 * np.sqrt(1 - r**2)
            angle = 45 if r >= 0 else -45
            color = cmap(norm(r))
            
            ellipse = Ellipse(
                (j, i),
                width=width_e, height=height_e,
                angle=angle,
                facecolor=color, edgecolor='none',
                alpha=0.85,
                zorder=2,
            )
            ax.add_patch(ellipse)
            
            # 数字 (叠加在椭圆上)
            text_color = 'white' if abs(r) > 0.55 else 'black'
            font_weight = 'bold' if abs(r) > 0.5 else 'normal'
            ax.text(j, i, f'{r:.2f}',
                ha='center', va='center',
                fontsize=10, color=text_color,
                fontweight=font_weight,
                zorder=4)

# 对角线 (cell 内显示 PET 名字, 类似 corrplot 包)
for i in range(n):
    # 浅色 cell 背景
    ax.add_patch(plt.Rectangle((i-0.5, i-0.5), 1, 1,
        facecolor='#F5F5F5', edgecolor='none', zorder=1))
    ax.text(i, i, pet_names[i],
        ha='center', va='center',
        fontsize=11, fontweight='bold',
        color='black', zorder=3)

# 上三角留空 (匹配 JuSpace 原文)
# 不画任何东西

# 网格
for k in range(n + 1):
    ax.axhline(k - 0.5, color='lightgray', linewidth=0.4, zorder=1)
    ax.axvline(k - 0.5, color='lightgray', linewidth=0.4, zorder=1)

ax.set_xlim(-0.5, n - 0.5)
ax.set_ylim(n - 0.5, -0.5)

# 不要 tick label (因为对角线已经写 PET 名字)
ax.set_xticks([])
ax.set_yticks([])
ax.set_aspect('equal')

for spine in ax.spines.values():
    spine.set_visible(False)

# Colorbar
sm = ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax, fraction=0.04, pad=0.02, shrink=0.85)
cbar.set_label('Spearman correlation', fontsize=11)
cbar.ax.tick_params(labelsize=9, width=0.5)
cbar.outline.set_linewidth(0.5)
cbar.set_ticks([-1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1])

# Title (放标题区, 不挤占图)
fig.text(0.5, 0.96,
    'Figure 5b. PET neurotransmitter map cross-correlation matrix',
    fontsize=13, fontweight='bold', ha='center',
)

# Caption (底部)
fig.text(0.5, 0.02,
    'Ellipses: width represents |correlation|; tilt: right=positive, left=negative; '
    'color: blue=positive, red=negative.',
    fontsize=8.5, ha='center', color='dimgray', style='italic',
)

plt.tight_layout(rect=[0.02, 0.04, 0.95, 0.94])

output = OUTPUT_DIR / "Figure5b_PET_crosscorr_v4.pdf"
fig.savefig(output, dpi=300, facecolor='white', bbox_inches='tight')
fig.savefig(str(output).replace('.pdf', '.png'), dpi=200, facecolor='white', bbox_inches='tight')
plt.close(fig)
print(f"  ✓ {output}")


print(f"\n{'='*70}\n✅ v4 完成\n{'='*70}")
print(f"\n输出:")
print(f"  Figure5_juspace_v4.png         主图 (星号统一上抬, 无遮挡)")
print(f"  Figure5b_PET_crosscorr_v4.png  椭圆矩阵 (椭圆+数字同 cell)")
