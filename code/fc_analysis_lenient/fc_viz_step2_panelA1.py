"""
FC 网络可视化 - 步骤 2 v2: Panel A
=============================================================
每个对比生成两张图:
  A1 (主图):  全部 t 值 (无阈值), 展示系统性梯度模式
  A2 (补充):  FDR 校正后的稀疏矩阵, 严格统计阈值

修复 v1 的问题:
  - 标题和网络名标签重叠
  - 全白图无信息量
  - 主图改为不阈值化, 让数据自然显示
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from pathlib import Path

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

VIZ_DIR    = WORKDIR / "fc_visualization"
SHARED_DIR = VIZ_DIR / "shared"
FC_DIR     = WORKDIR / "fc_analysis_lenient" / "group_fc"

# ===== 论文级 matplotlib =====
plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 8,
    'axes.linewidth': 0.6,
    'axes.labelsize': 9,
    'axes.titlesize': 10,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

# ===== 加载元数据 =====
roi_meta = pd.read_csv(SHARED_DIR / "roi_metadata.csv")
network_colors = pd.read_csv(SHARED_DIR / "network_colors.csv")
NETWORK_ORDER = network_colors.sort_values('order')['network'].tolist()
NETWORK_COLORS = dict(zip(network_colors['network'], network_colors['color']))

print(f"✓ 加载 {len(roi_meta)} 个 ROI 元数据")

# 排序：先按 network_code，再按 hemi (L 在前)，再按 roi_id
roi_meta_sorted = roi_meta.sort_values(['network_code', 'hemi', 'roi_id']).reset_index()
sort_idx = roi_meta_sorted['index'].values

# 网络分块边界
network_bounds = {}
for net in NETWORK_ORDER:
    rows = roi_meta_sorted[roi_meta_sorted['network'] == net]
    if len(rows) > 0:
        network_bounds[net] = (rows.index.min(), rows.index.max() + 1)

# 用于色带的网络颜色数组
network_band = np.zeros((1, len(roi_meta_sorted), 4))
for i, row in roi_meta_sorted.iterrows():
    if row['network'] in NETWORK_COLORS:
        network_band[0, i] = to_rgba(NETWORK_COLORS[row['network']])

contrasts = [
    {'name': 'PDOFF_vs_PDON', 'title': 'PD-OFF vs PD-ON\n(Levodopa effect)'},
    {'name': 'PDOFF_vs_HC',   'title': 'PD-OFF vs HC\n(Disease state)'},
    {'name': 'PDON_vs_HC',    'title': 'PD-ON vs HC\n(Treated state)'},
]

# ===== 配色 =====
def make_paper_cmap():
    return LinearSegmentedColormap.from_list(
        'paper_RdBu_r',
        [
            (0.0,  '#2166AC'),
            (0.25, '#67A9CF'),
            (0.45, '#D1E5F0'),
            (0.5,  '#F7F7F7'),  # 浅灰而非纯白 (避免和背景混淆)
            (0.55, '#FDDBC7'),
            (0.75, '#EF8A62'),
            (1.0,  '#B2182B'),
        ],
    )

CMAP = make_paper_cmap()


def plot_matrix(data, title, output_pdf, vmax=None, sub_caption='',
                show_network_names=True):
    """通用 FC 矩阵热图绘制函数"""
    
    if vmax is None:
        nonzero = data[data != 0]
        if len(nonzero) > 0:
            vmax = np.percentile(np.abs(nonzero), 99)
        else:
            vmax = 1
    
    # ===== 图形布局 =====
    fig = plt.figure(figsize=(5.8, 5.8))
    
    gs = fig.add_gridspec(
        2, 3,
        width_ratios=[0.04, 1, 0.04],
        height_ratios=[0.04, 1],
        hspace=0.025, wspace=0.025,
        left=0.06, right=0.93, top=0.86, bottom=0.07,  # top 留更多空间给标题
    )
    
    ax_top  = fig.add_subplot(gs[0, 1])
    ax_left = fig.add_subplot(gs[1, 0])
    ax_main = fig.add_subplot(gs[1, 1])
    ax_cbar = fig.add_subplot(gs[1, 2])
    
    # 重排序数据
    data_sorted = data[np.ix_(sort_idx, sort_idx)]
    
    # ===== 主热图 =====
    im = ax_main.imshow(
        data_sorted, cmap=CMAP, vmin=-vmax, vmax=vmax,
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
    ax_top.imshow(network_band, aspect='auto', interpolation='nearest')
    ax_top.set_xticks([])
    ax_top.set_yticks([])
    
    # 网络名标签 (放在色带上方, 用引导线避免重叠)
    if show_network_names:
        for net, (start, end) in network_bounds.items():
            mid = (start + end) / 2
            # 缩短的标签 (避免重叠)
            short_name = {
                'Visual': 'Vis', 'SomMot': 'SM', 'DorsAttn': 'DA',
                'SalVentAttn': 'VA', 'Limbic': 'Lim', 'Cont': 'FP',
                'Default': 'DM',
            }.get(net, net[:3])
            ax_top.text(
                mid, -0.5, short_name, ha='center', va='bottom',
                fontsize=7.5, color='black', clip_on=False,
            )
    
    # ===== 左方网络色带 =====
    ax_left.imshow(network_band.transpose(1, 0, 2), aspect='auto', interpolation='nearest')
    ax_left.set_xticks([])
    ax_left.set_yticks([])
    
    # ===== Colorbar =====
    cbar = plt.colorbar(im, cax=ax_cbar)
    cbar.set_label('t-value', fontsize=8, labelpad=3)
    cbar.ax.tick_params(labelsize=6.5, width=0.4, length=2)
    cbar.outline.set_linewidth(0.5)
    
    # ===== 标题 =====
    fig.text(0.49, 0.96, title, ha='center', va='top',
             fontsize=10, linespacing=1.3)
    
    # 副标题 (sub_caption: 例如 "FDR-corrected, p<0.05")
    if sub_caption:
        ax_main.text(
            0.99, 0.01, sub_caption,
            transform=ax_main.transAxes, ha='right', va='bottom',
            fontsize=6, color='dimgray',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                      edgecolor='none', alpha=0.7),
        )
    
    fig.savefig(output_pdf, dpi=300, bbox_inches='tight')
    fig.savefig(str(output_pdf).replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


# ===== 主流程 =====
print(f"\n{'='*60}")
print("Panel A v2: FC 矩阵热图 (双图策略)")
print(f"{'='*60}\n")

for c in contrasts:
    print(f"📊 {c['name']}")
    
    out_dir = VIZ_DIR / f"figure_{c['name']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    t_file = FC_DIR / f"{c['name']}_t.npy"
    p_fdr_file = FC_DIR / f"{c['name']}_p_fdr.npy"
    p_unc_file = FC_DIR / f"{c['name']}_p.npy"
    
    if not all(f.exists() for f in [t_file, p_fdr_file, p_unc_file]):
        print(f"  ⚠ 数据文件缺失，跳过")
        continue
    
    t_mat = np.load(t_file)
    p_fdr = np.load(p_fdr_file)
    p_unc = np.load(p_unc_file)
    
    # 全矩阵的 t 值统计
    triu_mask = np.triu(np.ones_like(t_mat), k=1).astype(bool)
    t_vals = t_mat[triu_mask]
    n_total = len(t_vals)
    
    n_sig_fdr = (p_fdr[triu_mask] < 0.05).sum()
    n_sig_unc = (p_unc[triu_mask] < 0.001).sum()
    n_sig_unc_005 = (p_unc[triu_mask] < 0.005).sum()
    
    print(f"  t 范围:        [{t_vals.min():.2f}, {t_vals.max():.2f}]")
    print(f"  uncorrected p<0.001: {n_sig_unc}/{n_total} ({100*n_sig_unc/n_total:.2f}%)")
    print(f"  uncorrected p<0.005: {n_sig_unc_005}/{n_total} ({100*n_sig_unc_005/n_total:.2f}%)")
    print(f"  FDR p<0.05:    {n_sig_fdr}/{n_total} ({100*n_sig_fdr/n_total:.2f}%)")
    
    # 用 t 值的 99 百分位做色阶 (主图和 FDR 图共用一个色阶, 便于比较)
    vmax_main = np.percentile(np.abs(t_vals), 99)
    
    # ===== A1: 主图——全部 t 值 (不阈值化) =====
    output_A1 = out_dir / f"panelA1_matrix_full_{c['name']}.pdf"
    plot_matrix(
        t_mat,
        c['title'],
        output_A1,
        vmax=vmax_main,
        sub_caption=f'All edges (unthresholded)\nt range: [{t_vals.min():.2f}, {t_vals.max():.2f}]',
    )
    print(f"  ✓ {output_A1.name}")
    
    # ===== A2: 补充——uncorrected p<0.005 (展示明显趋势) =====
    t_unc = t_mat.copy()
    t_unc[p_unc >= 0.005] = 0
    output_A2 = out_dir / f"panelA2_matrix_punc_{c['name']}.pdf"
    plot_matrix(
        t_unc,
        c['title'],
        output_A2,
        vmax=vmax_main,
        sub_caption=f'Uncorrected p<0.005\n{n_sig_unc_005} edges ({100*n_sig_unc_005/n_total:.1f}%)',
    )
    print(f"  ✓ {output_A2.name}")
    
    # ===== A3: 严格——FDR 校正 =====
    if n_sig_fdr > 0:
        t_fdr = t_mat.copy()
        t_fdr[p_fdr >= 0.05] = 0
        output_A3 = out_dir / f"panelA3_matrix_fdr_{c['name']}.pdf"
        plot_matrix(
            t_fdr,
            c['title'],
            output_A3,
            vmax=vmax_main,
            sub_caption=f'FDR-corrected p<0.05\n{n_sig_fdr} edges ({100*n_sig_fdr/n_total:.1f}%)',
        )
        print(f"  ✓ {output_A3.name}")
    else:
        print(f"  ⏭  跳过 FDR 图 (0 显著边)")
    
    print()

print(f"✅ Panel A 全部完成")
print(f"输出位置: {VIZ_DIR}/figure_*/panelA*_matrix_*.pdf")
print(f"\n💡 说明:")
print(f"   A1 主图: 不阈值化, 展示全局 FC 改变模式 (Nat Med 主图风格)")
print(f"   A2 中度阈值: uncorrected p<0.005, 看明显的网络模式")
print(f"   A3 严格: FDR<0.05, 仅做严格统计验证 (放补充)")
