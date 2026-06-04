"""
FC 网络可视化 - 步骤 4 v2: Panel C
=============================================================
玻璃脑显著连接 (Nat Med 主图风格 - 优化版)

v2 改进:
  - 只显示**参与显著连接的节点**, 其他节点不画
  - 节点大小差异更明显 (10-80 范围)
  - 在主图旁加 7 网络图例
  - 边线更粗、更醒目
  - Top 50 而非 Top 100 (更清爽)
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import to_rgba
from pathlib import Path
from nilearn import plotting

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

VIZ_DIR    = WORKDIR / "fc_visualization"
SHARED_DIR = VIZ_DIR / "shared"
FC_DIR     = WORKDIR / "fc_analysis_lenient" / "group_fc"

plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 8,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

# ===== 加载元数据 =====
roi_meta = pd.read_csv(SHARED_DIR / "roi_metadata.csv")
roi_meta = roi_meta.sort_values('roi_id').reset_index(drop=True)
network_colors = pd.read_csv(SHARED_DIR / "network_colors.csv")
NETWORK_ORDER = network_colors.sort_values('order')['network'].tolist()
NETWORK_COLORS = dict(zip(network_colors['network'], network_colors['color']))

SHORT_NAMES = {
    'Visual': 'Vis', 'SomMot': 'SM', 'DorsAttn': 'DA',
    'SalVentAttn': 'VA', 'Limbic': 'Lim', 'Cont': 'FP', 'Default': 'DM',
}

coords = roi_meta[['mni_x', 'mni_y', 'mni_z']].values
n_rois = len(coords)
node_colors_full = np.array([
    to_rgba(NETWORK_COLORS.get(net, '#888888'))
    for net in roi_meta['network']
])

print(f"✓ 加载 {n_rois} 个 ROI 坐标")

contrasts = [
    {'name': 'PDOFF_vs_PDON', 'title': 'PD-OFF vs PD-ON (Levodopa effect)'},
    {'name': 'PDOFF_vs_HC',   'title': 'PD-OFF vs HC (Disease state)'},
    {'name': 'PDON_vs_HC',    'title': 'PD-ON vs HC (Treated state)'},
]


def select_top_edges(t_mat, n_top):
    """选 Top N 条边 (按 |t|)"""
    triu = np.triu(np.ones_like(t_mat), k=1).astype(bool)
    abs_t = np.abs(t_mat) * triu
    
    if triu.sum() < n_top:
        n_top = triu.sum()
    
    threshold = np.sort(abs_t.flatten())[-n_top]
    mask = (abs_t >= threshold) & triu
    
    adj = np.zeros_like(t_mat)
    adj[mask] = t_mat[mask]
    adj = (adj + adj.T) / 2
    return adj, mask


def plot_optimized_glassbrain(adj, t_mat, title, output_pdf, vmax=None):
    """
    优化的玻璃脑:
      - 只显示参与连接的节点
      - 节点大小 = 该节点参与的连接数
      - 颜色 = 网络
    """
    if vmax is None:
        nz = adj[adj != 0]
        vmax = np.percentile(np.abs(nz), 99) if len(nz) > 0 else 1
    
    # 哪些节点参与了显著连接
    involved = (np.abs(adj).sum(axis=1) > 0)
    n_involved = involved.sum()
    n_edges = (np.abs(adj) > 0).sum() // 2
    
    if n_edges == 0:
        print(f"    ⚠ 没有边可显示")
        return
    
    # 节点 strength = 参与的边数
    node_strength = (np.abs(adj) > 0).sum(axis=1)
    
    # 只对 involved 节点画
    coords_show = coords[involved]
    colors_show = node_colors_full[involved]
    strength_show = node_strength[involved]
    
    # 节点大小: 10-80 (更明显的差异)
    if strength_show.max() > 0:
        size_show = 10 + 70 * (strength_show / strength_show.max())
    else:
        size_show = np.ones(n_involved) * 15
    
    # 创建只含 involved 节点的子矩阵
    adj_sub = adj[np.ix_(involved, involved)]
    
    print(f"    显示 {n_involved}/{n_rois} 节点, {n_edges} 条边")
    
    # 画图
    fig = plt.figure(figsize=(15, 4.5))
    display = plotting.plot_connectome(
        adj_sub,
        coords_show,
        node_color=colors_show,
        node_size=size_show.tolist(),
        edge_cmap=plt.cm.RdBu_r,
        edge_vmin=-vmax,
        edge_vmax=vmax,
        edge_threshold=None,
        edge_kwargs={'linewidth': 1.0, 'alpha': 0.85},
        node_kwargs={'edgecolors': 'black', 'linewidths': 0.4},
        display_mode='lzry',
        title=f'{title}  |  {n_edges} edges, {n_involved} nodes',
        figure=fig,
        colorbar=True,
    )
    
    # 添加 7 网络图例
    fig_obj = display.frame_axes.figure
    legend_elements = [
        mpatches.Patch(facecolor=NETWORK_COLORS[n], edgecolor='black',
                       linewidth=0.3, label=f'{SHORT_NAMES[n]} - {n}')
        for n in NETWORK_ORDER
    ]
    fig_obj.legend(
        handles=legend_elements,
        loc='lower center',
        ncol=7,
        fontsize=7,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    
    display.savefig(str(output_pdf), dpi=300)
    display.savefig(str(output_pdf).replace('.pdf', '.png'), dpi=300)
    display.close()


# ===== 主流程 =====
print(f"\n{'='*60}")
print("Panel C v2: 优化玻璃脑")
print(f"{'='*60}\n")

for c in contrasts:
    print(f"📊 {c['name']}")
    
    out_dir = VIZ_DIR / f"figure_{c['name']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    t_file = FC_DIR / f"{c['name']}_t.npy"
    p_unc_file = FC_DIR / f"{c['name']}_p.npy"
    
    if not all(f.exists() for f in [t_file, p_unc_file]):
        print(f"  ⚠ 数据缺失，跳过")
        continue
    
    t_mat = np.load(t_file)
    p_unc = np.load(p_unc_file)
    
    triu = np.triu(np.ones_like(t_mat), k=1).astype(bool)
    vmax = np.percentile(np.abs(t_mat[triu]), 99)
    
    # ===== C1: Top 50 (主图首选) =====
    print(f"  C1: Top 50 边")
    adj_50, _ = select_top_edges(t_mat, 50)
    output_C1 = out_dir / f"panelC1_glassbrain_top50_{c['name']}.pdf"
    plot_optimized_glassbrain(adj_50, t_mat, c['title'], output_C1, vmax=vmax)
    print(f"  ✓ {output_C1.name}")
    
    # ===== C1b: Top 100 (备选) =====
    print(f"  C1b: Top 100 边")
    adj_100, _ = select_top_edges(t_mat, 100)
    output_C1b = out_dir / f"panelC1b_glassbrain_top100_{c['name']}.pdf"
    plot_optimized_glassbrain(adj_100, t_mat, c['title'], output_C1b, vmax=vmax)
    print(f"  ✓ {output_C1b.name}")
    
    # ===== C2: uncorrected p<0.005 =====
    mask_unc = (p_unc < 0.005) & triu
    n_unc = mask_unc.sum()
    print(f"  C2: uncorrected p<0.005 ({n_unc} edges)")
    
    if n_unc > 0:
        adj_unc = np.zeros_like(t_mat)
        full_mask = mask_unc | mask_unc.T
        adj_unc[full_mask] = t_mat[full_mask]
        # 如果太多 (>200), 限制
        if n_unc > 200:
            adj_unc, _ = select_top_edges(adj_unc, 200)
        
        output_C2 = out_dir / f"panelC2_glassbrain_punc005_{c['name']}.pdf"
        plot_optimized_glassbrain(adj_unc, t_mat, c['title'], output_C2, vmax=vmax)
        print(f"  ✓ {output_C2.name}")
    
    # ===== C3: 节点 hub 度数 =====
    mask_hub = (p_unc < 0.05)
    np.fill_diagonal(mask_hub, False)
    degree = mask_hub.sum(axis=1)
    pos_degree = (mask_hub & (t_mat > 0)).sum(axis=1)
    neg_degree = (mask_hub & (t_mat < 0)).sum(axis=1)
    
    print(f"  C3: Hub 度数")
    print(f"     最大度数: {degree.max()} (ROI {degree.argmax()+1})")
    
    # 只画 top 30 hub 节点
    top_hub_idx = np.argsort(degree)[::-1][:30]
    coords_hub = coords[top_hub_idx]
    colors_hub = node_colors_full[top_hub_idx]
    size_hub = 15 + 65 * (degree[top_hub_idx] / max(degree.max(), 1))
    
    fig = plt.figure(figsize=(15, 4.5))
    display = plotting.plot_markers(
        node_values=degree[top_hub_idx],
        node_coords=coords_hub,
        node_size=size_hub.tolist(),
        node_cmap=plt.cm.YlOrRd,
        display_mode='lzry',
        title=f'{c["title"]}  |  Top 30 hubs (p<0.05 uncorr)',
        figure=fig,
    )
    output_C3 = out_dir / f"panelC3_top30hubs_{c['name']}.pdf"
    display.savefig(str(output_C3), dpi=300)
    display.savefig(str(output_C3).replace('.pdf', '.png'), dpi=300)
    display.close()
    print(f"  ✓ {output_C3.name}")
    
    # 保存 hub 表
    hub_df = roi_meta.copy()
    hub_df['degree_total'] = degree
    hub_df['degree_pos'] = pos_degree
    hub_df['degree_neg'] = neg_degree
    hub_df = hub_df.sort_values('degree_total', ascending=False)
    hub_df.to_csv(out_dir / f"hub_degree_{c['name']}.csv", index=False)
    
    print(f"     Top 5 hubs:")
    for _, row in hub_df.head().iterrows():
        print(f"       {row['label']:35s}  degree={row['degree_total']}  ({row['network']})")
    
    print()

print(f"✅ Panel C v2 全部完成")
print(f"\n💡 推荐主图: panelC1_glassbrain_top50_*.pdf (干净, Nat Med 风格)")
