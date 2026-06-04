"""
Figure 7b v3: 火山图 (严格按参考图风格)
=============================================================
参考: 经典 Brain/Nat Med volcano plot

关键改进:
  1. 不显著点 (NS): 浅灰, size 小, alpha 高, 数量密
  2. 显著点: 暖色 (Up=橙红, Down=钢蓝)
  3. 基因标签: 白底 + 对应颜色边框
  4. 双阈值线 (横: p=0.05, 竖: |r|=0.1)
  5. 完全无网格, 极简轴
  6. 图例: NS / Up / Down 三色
  7. 字体粗细分明
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from pathlib import Path

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

OUTPUT_DIR = WORKDIR / "ahba_results"
FIG_DIR = OUTPUT_DIR / "figures_v2"
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.bbox': 'tight',
    'savefig.dpi': 300,
    'axes.linewidth': 0.8,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# ===== 加载 =====
gene_corr = {}
for letter in ['B', 'C', 'E']:
    gene_corr[letter] = pd.read_csv(OUTPUT_DIR / f"gene_correlations_{letter}.csv")


# ===== 颜色 (参考图风格: 暖橙 + 钢蓝 + 浅灰) =====
COLOR_UP = '#E76F51'      # 温暖橙红 (正相关)
COLOR_DOWN = '#4A90B8'    # 钢蓝 (负相关)
COLOR_NS = '#BDBDBD'      # 浅灰 (不显著)

# 阈值
P_THRESH = 0.05
R_THRESH = 0.1  # 显示绝对值阈值线


# ===== 单图函数 =====
def plot_volcano(ax, df, title_letter, title_text):
    r = df['r_spearman'].values
    p = df['p_spin'].values
    neg_log_p = -np.log10(np.maximum(p, 1e-5))
    
    # 三类
    sig_up = (p < P_THRESH) & (r > 0)
    sig_down = (p < P_THRESH) & (r < 0)
    ns_mask = ~(sig_up | sig_down)
    
    # 不显著: 浅灰小点, 密集
    ax.scatter(r[ns_mask], neg_log_p[ns_mask],
        s=8, color=COLOR_NS, alpha=0.5,
        edgecolor='none', zorder=1, rasterized=True)
    
    # 负相关: 钢蓝
    ax.scatter(r[sig_down], neg_log_p[sig_down],
        s=14, color=COLOR_DOWN, alpha=0.75,
        edgecolor='none', zorder=2, rasterized=True)
    
    # 正相关: 暖橙
    ax.scatter(r[sig_up], neg_log_p[sig_up],
        s=14, color=COLOR_UP, alpha=0.75,
        edgecolor='none', zorder=2, rasterized=True)
    
    # 阈值线 (横: p=0.05; 竖: r=±0.1)
    ax.axhline(-np.log10(P_THRESH), color='#666666',
        linewidth=0.7, linestyle='--', alpha=0.5, zorder=0)
    ax.axvline(R_THRESH, color='#666666',
        linewidth=0.7, linestyle='--', alpha=0.5, zorder=0)
    ax.axvline(-R_THRESH, color='#666666',
        linewidth=0.7, linestyle='--', alpha=0.5, zorder=0)
    ax.axvline(0, color='#888888', linewidth=0.4, alpha=0.4)
    
    # 标注 top genes (每方向 top 3, 过滤 LINC/AS1 等不直观的)
    def is_proper_gene(name):
        if 'LINC' in name: return False
        if name.endswith('-AS1') or name.endswith('-AS2'): return False
        if name.startswith('LOC'): return False
        if name.startswith('MIR'): return False
        return True
    
    df_sig = df[p < P_THRESH].copy()
    df_sig['abs_r'] = df_sig['r_spearman'].abs()
    df_sig['neg_log_p'] = -np.log10(np.maximum(df_sig['p_spin'], 1e-5))
    
    df_up = df_sig[df_sig['r_spearman'] > 0].copy()
    df_up = df_up[df_up['gene_symbol'].apply(is_proper_gene)]
    df_up_top = df_up.nlargest(3, 'abs_r')
    
    df_down = df_sig[df_sig['r_spearman'] < 0].copy()
    df_down = df_down[df_down['gene_symbol'].apply(is_proper_gene)]
    df_down_top = df_down.nlargest(3, 'abs_r')
    
    # 标注 up genes (橙边框)
    for i, (_, row) in enumerate(df_up_top.iterrows()):
        ax.annotate(row['gene_symbol'],
            xy=(row['r_spearman'], row['neg_log_p']),
            xytext=(12, -8 + i*16),
            textcoords='offset points',
            fontsize=9, fontweight='bold',
            color=COLOR_UP,
            arrowprops=dict(arrowstyle='-', color=COLOR_UP,
                linewidth=0.6, alpha=0.7,
                connectionstyle='arc3,rad=0.1'),
            bbox=dict(boxstyle='round,pad=0.3',
                facecolor='white', edgecolor=COLOR_UP,
                linewidth=0.8, alpha=0.95),
        )
    
    # 标注 down genes (蓝边框)
    for i, (_, row) in enumerate(df_down_top.iterrows()):
        ax.annotate(row['gene_symbol'],
            xy=(row['r_spearman'], row['neg_log_p']),
            xytext=(-12, -8 + i*16),
            textcoords='offset points',
            fontsize=9, fontweight='bold',
            color=COLOR_DOWN, ha='right',
            arrowprops=dict(arrowstyle='-', color=COLOR_DOWN,
                linewidth=0.6, alpha=0.7,
                connectionstyle='arc3,rad=-0.1'),
            bbox=dict(boxstyle='round,pad=0.3',
                facecolor='white', edgecolor=COLOR_DOWN,
                linewidth=0.8, alpha=0.95),
        )
    
    # 轴
    ax.set_xlabel(f'Spearman $r$ ({title_text})', fontsize=11.5)
    ax.set_ylabel('$-\\log_{10}$(spin $p$)', fontsize=11.5)
    ax.set_title(f'({title_letter}) Map {title_letter.upper()}',
        fontsize=13, fontweight='bold', loc='left', x=-0.08, y=1.02)
    
    # 图例 (NS / Down / Up)
    n_up = sig_up.sum()
    n_down = sig_down.sum()
    n_ns = ns_mask.sum()
    
    legend_handles = [
        Line2D([0], [0], marker='o', color='w',
            markerfacecolor=COLOR_UP, markersize=8,
            label=f'Up ($r > 0$, $n$={n_up:,})'),
        Line2D([0], [0], marker='o', color='w',
            markerfacecolor=COLOR_DOWN, markersize=8,
            label=f'Down ($r < 0$, $n$={n_down:,})'),
        Line2D([0], [0], marker='o', color='w',
            markerfacecolor=COLOR_NS, markersize=8,
            label=f'NS ($n$={n_ns:,})'),
    ]
    ax.legend(handles=legend_handles, loc='upper right',
        frameon=False, fontsize=9)
    
    ax.set_xlim(-0.45, 0.45)
    ax.set_ylim(-0.1, 4.5)


# ===== 跑 3 个脑图 =====
print("\n📐 Figure 7b v3: 火山图 (参考图风格)...")

fig, axes = plt.subplots(1, 3, figsize=(16, 5.8), facecolor='white')

PHENO_LABELS = {
    'B': '$\\Delta$FC degree',
    'C': 'NBS subnetwork node degree',
    'E': 'Brain–behavior coupling',
}

for ax_idx, key in enumerate(['B', 'C', 'E']):
    plot_volcano(axes[ax_idx], gene_corr[key],
        'abc'[ax_idx], PHENO_LABELS[key])

plt.tight_layout()
output = FIG_DIR / "Figure7b_gene_volcano_v3.pdf"
fig.savefig(output, dpi=300, facecolor='white')
fig.savefig(str(output).replace('.pdf', '.png'), dpi=300, facecolor='white')
plt.close(fig)
print(f"   ✓ {output}")


# ===== 也单独导出每个 panel =====
print("\n📐 单独导出每个 panel...")
for key in ['B', 'C', 'E']:
    fig, ax = plt.subplots(1, 1, figsize=(6.5, 6), facecolor='white')
    plot_volcano(ax, gene_corr[key], 'a', PHENO_LABELS[key])
    # 重置 title (单图不需要 panel 标记)
    ax.set_title(f'Map {key}: {PHENO_LABELS[key]}',
        fontsize=12, fontweight='bold', loc='left', x=0, y=1.02)
    plt.tight_layout()
    output = FIG_DIR / f"Figure7b_volcano_{key}_v3.pdf"
    fig.savefig(output, dpi=300, facecolor='white')
    fig.savefig(str(output).replace('.pdf', '.png'), dpi=300, facecolor='white')
    plt.close(fig)
    print(f"   ✓ {output}")

print(f"\n{'='*70}")
print("✅ Figure 7b v3 完成")
print(f"{'='*70}\n")
print(f"输出 ({FIG_DIR}):")
print(f"  Figure7b_gene_volcano_v3.pdf       (3 panel 合并)")
print(f"  Figure7b_volcano_B_v3.pdf          单独 B")
print(f"  Figure7b_volcano_C_v3.pdf          单独 C")
print(f"  Figure7b_volcano_E_v3.pdf          单独 E")
