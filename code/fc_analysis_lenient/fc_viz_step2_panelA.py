"""
FC 网络可视化 - 步骤 2: Panel A
=============================================================
FC 改变矩阵热图 (Nat Med 风格)
  - 400×400 t 值矩阵
  - ROI 按 Yeo 7 网络重新排序
  - 网络分块用配色边框区分
  - 红=正 (PD-OFF > PD-ON, FC 增加), 蓝=负 (PD-ON > PD-OFF, FC 减少)
  - 旁边的网络色带表示行/列对应的网络
  - 论文规格: 300 DPI, Arial, 矢量 PDF

为 3 个对比各画一张:
  PDOFF_vs_PDON / PDOFF_vs_HC / PDON_vs_HC
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

VIZ_DIR  = WORKDIR / "fc_visualization"
SHARED_DIR = VIZ_DIR / "shared"
FC_DIR   = WORKDIR / "fc_analysis_lenient" / "group_fc"

# ===== 论文级 matplotlib 设置 =====
plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 8,
    'axes.linewidth': 0.6,
    'axes.labelsize': 9,
    'axes.titlesize': 10,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
    'pdf.fonttype': 42,   # 矢量字体（投稿要求）
    'ps.fonttype': 42,
})

# ===== 加载元数据 =====
roi_meta = pd.read_csv(SHARED_DIR / "roi_metadata.csv")
network_colors = pd.read_csv(SHARED_DIR / "network_colors.csv")
NETWORK_ORDER = network_colors.sort_values('order')['network'].tolist()
NETWORK_COLORS = dict(zip(network_colors['network'], network_colors['color']))

print(f"✓ 加载 {len(roi_meta)} 个 ROI 元数据")

# ===== 计算重排序索引 =====
# 先按网络 (network_code 升序), 再按半球 (L 在前), 再按 roi_id
roi_meta_sorted = roi_meta.sort_values(['network_code', 'hemi', 'roi_id']).reset_index()
sort_idx = roi_meta_sorted['index'].values  # 原 ID -> 新位置

print(f"\n网络分块 (按排序后位置):")
network_bounds = {}  # 每个网络在排序后的起止位置
for net in NETWORK_ORDER:
    rows = roi_meta_sorted[roi_meta_sorted['network'] == net]
    if len(rows) > 0:
        start = rows.index.min()
        end = rows.index.max()
        network_bounds[net] = (start, end + 1)
        print(f"  {net:14s}: [{start:3d}, {end:3d}]  n={len(rows)}")

# ===== 三个对比 =====
contrasts = [
    {'name': 'PDOFF_vs_PDON', 'title': 'PD-OFF vs PD-ON (Levodopa effect)', 'paired': True},
    {'name': 'PDOFF_vs_HC',   'title': 'PD-OFF vs HC',                     'paired': False},
    {'name': 'PDON_vs_HC',    'title': 'PD-ON vs HC',                      'paired': False},
]

# ===== 自定义 RdBu 色板 (略压缩两端饱和度，更柔和) =====
def make_paper_cmap():
    return LinearSegmentedColormap.from_list(
        'paper_RdBu_r',
        [
            (0.0,  '#2166AC'),   # 深蓝
            (0.25, '#67A9CF'),
            (0.45, '#D1E5F0'),
            (0.5,  '#FFFFFF'),   # 白 (无差异)
            (0.55, '#FDDBC7'),
            (0.75, '#EF8A62'),
            (1.0,  '#B2182B'),   # 深红
        ],
    )

CMAP = make_paper_cmap()

# ===== 主绘图函数 =====
def plot_panel_A(contrast_name, title, output_pdf, p_threshold=0.05):
    """
    contrast_name: 'PDOFF_vs_PDON' 等
    output_pdf: PDF 输出路径
    p_threshold: 显著性阈值 (FDR)
    """
    # 加载 t/p 矩阵
    t_file = FC_DIR / f"{contrast_name}_t.npy"
    p_fdr_file = FC_DIR / f"{contrast_name}_p_fdr.npy"
    
    if not t_file.exists() or not p_fdr_file.exists():
        print(f"  ⚠ 缺失: {t_file.name} 或 {p_fdr_file.name}")
        return
    
    t_mat = np.load(t_file)
    p_fdr = np.load(p_fdr_file)
    
    # 应用 FDR mask: 不显著的设为 0 (白色)
    t_masked = t_mat.copy()
    t_masked[p_fdr >= p_threshold] = 0
    
    n_sig = ((p_fdr < p_threshold) & (np.triu(np.ones_like(p_fdr), k=1).astype(bool))).sum()
    n_total = (np.triu(np.ones_like(p_fdr), k=1).astype(bool)).sum()
    print(f"  显著边数 (FDR<{p_threshold}): {n_sig}/{n_total} ({100*n_sig/n_total:.2f}%)")
    
    # 重排序
    t_sorted = t_masked[np.ix_(sort_idx, sort_idx)]
    
    # ===== 图形布局 =====
    # 主热图 + 上方网络色带 + 左方网络色带 + 右方 colorbar
    fig = plt.figure(figsize=(5.5, 5.5))
    
    # 用 GridSpec 控制位置精确
    gs = fig.add_gridspec(
        2, 3,
        width_ratios=[0.05, 1, 0.04],
        height_ratios=[0.05, 1],
        hspace=0.02, wspace=0.02,
        left=0.06, right=0.92, top=0.93, bottom=0.06,
    )
    
    ax_top = fig.add_subplot(gs[0, 1])      # 上方网络色带
    ax_left = fig.add_subplot(gs[1, 0])     # 左方网络色带
    ax_main = fig.add_subplot(gs[1, 1])     # 主热图
    ax_cbar = fig.add_subplot(gs[1, 2])     # colorbar
    
    # 对称色阶 (max-abs 给一点 margin)
    vmax = np.percentile(np.abs(t_sorted[t_sorted != 0]), 99) if (t_sorted != 0).any() else 1
    vmin = -vmax
    
    # ===== 主热图 =====
    im = ax_main.imshow(
        t_sorted, cmap=CMAP, vmin=vmin, vmax=vmax,
        aspect='equal', interpolation='nearest',
    )
    
    # 网络分块边框
    for net, (start, end) in network_bounds.items():
        rect = mpatches.Rectangle(
            (start - 0.5, start - 0.5),
            end - start, end - start,
            linewidth=0.8, edgecolor='black', facecolor='none',
        )
        ax_main.add_patch(rect)
    
    ax_main.set_xticks([])
    ax_main.set_yticks([])
    
    # ===== 上方网络色带 =====
    network_band = np.zeros((1, len(roi_meta_sorted), 4))
    for i, row in roi_meta_sorted.iterrows():
        if row['network'] in NETWORK_COLORS:
            from matplotlib.colors import to_rgba
            network_band[0, i] = to_rgba(NETWORK_COLORS[row['network']])
    ax_top.imshow(network_band, aspect='auto', interpolation='nearest')
    ax_top.set_xticks([])
    ax_top.set_yticks([])
    
    # 网络名标签
    for net, (start, end) in network_bounds.items():
        mid = (start + end) / 2
        ax_top.text(mid, -1.5, net, ha='center', va='bottom',
                    fontsize=6.5, color='black', rotation=0)
    
    # ===== 左方网络色带 =====
    ax_left.imshow(network_band.transpose(1, 0, 2), aspect='auto', interpolation='nearest')
    ax_left.set_xticks([])
    ax_left.set_yticks([])
    
    # ===== Colorbar =====
    cbar = plt.colorbar(im, cax=ax_cbar)
    cbar.set_label('t-value', fontsize=8, labelpad=4)
    cbar.ax.tick_params(labelsize=6.5, width=0.4)
    cbar.outline.set_linewidth(0.5)
    
    # ===== 标题 =====
    fig.suptitle(title, y=0.98, fontsize=10, fontweight='normal')
    
    # 标注 (FDR-corrected, n significant edges)
    ax_main.text(
        0.99, 0.01,
        f'FDR-corrected, p<{p_threshold}\n{n_sig} significant edges ({100*n_sig/n_total:.1f}%)',
        transform=ax_main.transAxes, ha='right', va='bottom',
        fontsize=6, color='dimgray',
    )
    
    # ===== 保存 =====
    fig.savefig(output_pdf, dpi=300, bbox_inches='tight')
    fig.savefig(str(output_pdf).replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✓ {output_pdf.name}")

# ===== 主流程 =====
print(f"\n{'='*60}")
print("Panel A: FC 改变矩阵热图")
print(f"{'='*60}\n")

for c in contrasts:
    print(f"📊 {c['name']}: {c['title']}")
    
    out_dir = VIZ_DIR / f"figure_{c['name']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    output = out_dir / f"panelA_matrix_{c['name']}.pdf"
    plot_panel_A(c['name'], c['title'], output, p_threshold=0.05)
    print()

print(f"✅ Panel A 全部完成")
print(f"输出位置: {VIZ_DIR}/figure_*/panelA_matrix_*.pdf")
