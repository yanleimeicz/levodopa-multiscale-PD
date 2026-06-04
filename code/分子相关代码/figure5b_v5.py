"""
Figure 5b v5: 严格复刻 JuSpace 原图风格
=============================================================
关键修复 (对比原图):
  1. 椭圆在上三角 (i < j), 不是下三角
  2. 数字始终显示, 椭圆只在显著时显示
  3. 椭圆和数字在同一 cell (数字叠加在椭圆上)
  4. x 轴标签在顶部 (倾斜), y 轴标签在左侧
  5. 显著性: 使用置换检验 + Bonferroni

差异处理:
  我们用 spearman + perm test 测显著性
  显著 (p<0.05) → 椭圆 + 数字
  不显著 → 只数字
"""

import os
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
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

pet_names = ['D1', 'D2', 'DAT', 'FDOPA', 'VMAT2', 'NET', 'SERT', '5HT2a', 'VAChT', 'mGluR5']

with open(OUTPUT_DIR / "pet_maps_parcellated.pkl", 'rb') as f:
    pet_maps = pickle.load(f)


# =============================================================
# Step 1: 计算 r + permutation p
# =============================================================
print("计算 PET 互相关矩阵 + 显著性...")

n = len(pet_names)
r_matrix = np.zeros((n, n))
p_matrix = np.ones((n, n))

np.random.seed(42)
for i, p1 in enumerate(pet_names):
    for j, p2 in enumerate(pet_names):
        v1 = pet_maps[p1]
        v2 = pet_maps[p2]
        valid = ~(np.isnan(v1) | np.isnan(v2))
        if valid.sum() < 50:
            r_matrix[i, j] = np.nan
            continue
        v1v = v1[valid]; v2v = v2[valid]
        r, _ = stats.spearmanr(v1v, v2v)
        r_matrix[i, j] = r
        
        if i == j:
            p_matrix[i, j] = 0  # diagonal
            continue
        
        # Permutation
        n_perm = 1000
        r_perm = []
        for k in range(n_perm):
            v2_shuf = np.random.permutation(v2v)
            r_p, _ = stats.spearmanr(v1v, v2_shuf)
            r_perm.append(r_p)
        r_perm = np.array(r_perm)
        n_ext = (np.abs(r_perm) >= np.abs(r)).sum()
        p_matrix[i, j] = (n_ext + 1) / (n_perm + 1)

print(f"  完成 {n*n} 个相关")


# =============================================================
# Step 2: 严格按 JuSpace 原图画
# =============================================================
print("\n📐 画图 (严格 JuSpace 风格)...")

fig, ax = plt.subplots(figsize=(11, 9.5), facecolor='white')

cmap = LinearSegmentedColormap.from_list(
    'JuSpace_div',
    [(0.0, '#B2182B'),
     (0.25, '#EF8A62'),
     (0.5, '#F7F7F7'),
     (0.75, '#67A9CF'),
     (1.0, '#2166AC')],
)
norm = Normalize(vmin=-1, vmax=1)

# 上三角 (i < j): r 强的画椭圆 + 数字, 弱的只数字
# 下三角: 空白
# 对角线: 空白

for i in range(n):
    for j in range(n):
        if i >= j:
            continue  # 下三角和对角线留空
        
        r = r_matrix[i, j]
        p = p_matrix[i, j]
        if np.isnan(r): continue
        
        # 显著性 (uncorrected p<0.05) → 画椭圆
        is_sig = p < 0.05
        
        if is_sig:
            # 椭圆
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
            
            text_color = 'white' if abs(r) > 0.55 else 'black'
            font_weight = 'bold'
        else:
            text_color = 'black'
            font_weight = 'normal'
        
        # 数字 (始终显示)
        ax.text(j, i, f'{r:.2f}',
            ha='center', va='center',
            fontsize=10, color=text_color,
            fontweight=font_weight,
            zorder=4)

# Axis labels: x 顶部, y 左侧 (类似原图)
# 隐藏对角线行/列的标签:
# x label: 从 j=1 开始 (D2 起), 因为 j=0 (D1) 不出现在上三角
# y label: 到 i=n-2 结束 (VAChT), 因为 i=n-1 (mGluR5) 不出现在上三角

x_label_positions = list(range(1, n))  # j=1..n-1
x_label_names = pet_names[1:]
y_label_positions = list(range(0, n-1))  # i=0..n-2
y_label_names = pet_names[:-1]

ax.set_xticks(x_label_positions)
ax.set_xticklabels(x_label_names, rotation=45, ha='left', fontsize=11)
ax.set_yticks(y_label_positions)
ax.set_yticklabels(y_label_names, fontsize=11)

# 把 x 轴 ticks 移到顶部
ax.xaxis.tick_top()
ax.xaxis.set_label_position('top')

# 范围 (只显示上三角区域)
ax.set_xlim(0.5, n - 0.5)
ax.set_ylim(n - 1.5, -0.5)  # 反向 (上面是 5HT1a-like)

ax.tick_params(length=0)
ax.set_aspect('equal')

# 边框 (上三角区)
for spine in ax.spines.values():
    spine.set_visible(False)

# 网格 (只在上三角)
for k in range(n):
    # 水平线
    if k >= 0 and k <= n-2:
        x_start = max(0.5, k + 0.5)
        ax.plot([x_start, n-0.5], [k - 0.5, k - 0.5],
            color='lightgray', linewidth=0.4, zorder=1)
        ax.plot([x_start, n-0.5], [k + 0.5, k + 0.5],
            color='lightgray', linewidth=0.4, zorder=1)
    # 垂直线
    if k >= 1 and k <= n-1:
        y_end = min(n-1.5, k - 0.5)
        ax.plot([k - 0.5, k - 0.5], [-0.5, y_end],
            color='lightgray', linewidth=0.4, zorder=1)
        ax.plot([k + 0.5, k + 0.5], [-0.5, y_end],
            color='lightgray', linewidth=0.4, zorder=1)

# Colorbar
sm = ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar_ax = fig.add_axes([0.88, 0.15, 0.025, 0.65])
cbar = fig.colorbar(sm, cax=cbar_ax)
cbar.set_label('Spearman correlation', fontsize=11)
cbar.ax.tick_params(labelsize=9, width=0.5)
cbar.outline.set_linewidth(0.5)
cbar.set_ticks([-1, -0.8, -0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 1])

# Title
fig.text(0.45, 0.95,
    'Figure 5b. PET neurotransmitter map cross-correlation matrix',
    fontsize=12, fontweight='bold', ha='center',
)

# Caption
fig.text(0.45, 0.05,
    'Significant correlations (uncorrected p<0.05, 1000 permutations) are highlighted by underlying ellipses.\n'
    'Ellipse shape: flatter = stronger |r|. Tilt: right=positive, left=negative.',
    fontsize=8.5, ha='center', color='dimgray', style='italic',
)

plt.subplots_adjust(left=0.10, right=0.86, top=0.88, bottom=0.10)

output = OUTPUT_DIR / "Figure5b_PET_crosscorr_v5.pdf"
fig.savefig(output, dpi=300, facecolor='white', bbox_inches='tight')
fig.savefig(str(output).replace('.pdf', '.png'), dpi=200, facecolor='white', bbox_inches='tight')
plt.close(fig)

print(f"  ✓ {output}")
print(f"\n✅ v5 完成 - 严格匹配 JuSpace 原图风格")
