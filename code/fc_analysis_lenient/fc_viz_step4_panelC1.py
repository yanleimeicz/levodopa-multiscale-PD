"""
FC 网络可视化 - 步骤 4: Panel C
=============================================================
玻璃脑显著连接 (Nat Med 主图风格)
  C1: Top 100 边 (t 绝对值最大的)
  C2: uncorrected p<0.005 边
  C3: 节点 hub 度数 (每 ROI 的显著连接数)

每张图同时输出 4 个视角:
  Sagittal (左/右), Axial (顶), Coronal (前)

颜色:
  红色边 = group A > group B (FC 增加)
  蓝色边 = group A < group B (FC 减少)
  节点颜色 = 所属网络 (Yeo 7 网络配色)
  节点大小 = 显著连接数
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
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

# ROI 节点坐标 (n_rois × 3)
coords = roi_meta[['mni_x', 'mni_y', 'mni_z']].values
n_rois = len(coords)

# ROI 网络颜色 (n_rois × 4 RGBA)
node_colors = np.array([
    to_rgba(NETWORK_COLORS.get(net, '#888888'))
    for net in roi_meta['network']
])

print(f"✓ 加载 {n_rois} 个 ROI 坐标")
print(f"  X 范围: [{coords[:,0].min():.0f}, {coords[:,0].max():.0f}]")
print(f"  Y 范围: [{coords[:,1].min():.0f}, {coords[:,1].max():.0f}]")
print(f"  Z 范围: [{coords[:,2].min():.0f}, {coords[:,2].max():.0f}]")

# ===== 三个对比 =====
contrasts = [
    {'name': 'PDOFF_vs_PDON', 'title': 'PD-OFF vs PD-ON (Levodopa effect)'},
    {'name': 'PDOFF_vs_HC',   'title': 'PD-OFF vs HC (Disease state)'},
    {'name': 'PDON_vs_HC',    'title': 'PD-ON vs HC (Treated state)'},
]


def make_edge_matrix(t_mat, edge_mask, max_edges=None):
    """
    生成 plot_connectome 期望的 n×n 邻接矩阵
    edge_mask: bool 矩阵, True 表示这条边要显示
    max_edges: 限制最多显示多少条 (按 |t| 排序取前 N)
    """
    adj = np.zeros_like(t_mat)
    
    if max_edges is not None:
        # 取上三角 + 满足 mask
        triu = np.triu(np.ones_like(t_mat), k=1).astype(bool)
        valid_mask = edge_mask & triu
        valid_t = np.where(valid_mask, np.abs(t_mat), 0)
        
        # 取最大的 max_edges 条
        if valid_mask.sum() > max_edges:
            threshold = np.sort(valid_t.flatten())[-max_edges]
            edge_mask = valid_mask & (valid_t >= threshold)
        else:
            edge_mask = valid_mask
    
    adj[edge_mask] = t_mat[edge_mask]
    # 对称化
    adj = (adj + adj.T) / 2
    return adj


def compute_node_strength(adj_mat):
    """
    每个节点的连接强度 (绝对值之和)
    """
    return np.abs(adj_mat).sum(axis=1)


def plot_glass_brain(adj_mat, node_strength, title, output_pdf, vmax=None):
    """
    用 nilearn 的 plot_connectome 画玻璃脑
    """
    if vmax is None:
        nonzero = adj_mat[adj_mat != 0]
        vmax = np.percentile(np.abs(nonzero), 99) if len(nonzero) > 0 else 1
    
    n_edges = (np.abs(adj_mat) > 0).sum() // 2
    
    if n_edges == 0:
        print(f"    ⚠ 没有边可显示，跳过")
        return
    
    # 节点大小: 按 strength 缩放, 但最小要可见
    if node_strength.max() > 0:
        node_size = 8 + 60 * (node_strength / node_strength.max())
    else:
        node_size = np.ones(n_rois) * 8
    
    # 用 plot_connectome (4 视角组合)
    display = plotting.plot_connectome(
        adj_mat,
        coords,
        node_color=node_colors,
        node_size=node_size,
        edge_cmap=plt.cm.RdBu_r,
        edge_vmin=-vmax,
        edge_vmax=vmax,
        edge_threshold=None,  # 我们已经预先 threshold 过了
        edge_kwargs={'linewidth': 0.7, 'alpha': 0.85},
        node_kwargs={'edgecolors': 'black', 'linewidths': 0.3},
        display_mode='lzry',  # 4 视角: 左/顶/右/前
        title=f'{title}  |  {n_edges} edges',
        figure=plt.figure(figsize=(13, 4)),
        colorbar=True,
    )
    
    display.savefig(str(output_pdf), dpi=300)
    display.savefig(str(output_pdf).replace('.pdf', '.png'), dpi=300)
    display.close()


# ===== 主流程 =====
print(f"\n{'='*60}")
print("Panel C: 玻璃脑显著连接")
print(f"{'='*60}\n")

for c in contrasts:
    print(f"📊 {c['name']}")
    
    out_dir = VIZ_DIR / f"figure_{c['name']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    t_file = FC_DIR / f"{c['name']}_t.npy"
    p_unc_file = FC_DIR / f"{c['name']}_p.npy"
    p_fdr_file = FC_DIR / f"{c['name']}_p_fdr.npy"
    
    if not all(f.exists() for f in [t_file, p_unc_file, p_fdr_file]):
        print(f"  ⚠ 数据缺失，跳过")
        continue
    
    t_mat = np.load(t_file)
    p_unc = np.load(p_unc_file)
    p_fdr = np.load(p_fdr_file)
    
    triu = np.triu(np.ones_like(t_mat), k=1).astype(bool)
    
    # 用全矩阵的 t 值 99 百分位定 vmax
    vmax = np.percentile(np.abs(t_mat[triu]), 99)
    print(f"  vmax (99th percentile): {vmax:.2f}")
    
    # ===== C1: Top 100 边 =====
    print(f"  C1: Top 100 边 (按 |t|)")
    all_mask = np.ones_like(t_mat, dtype=bool)  # 全部边都候选
    np.fill_diagonal(all_mask, False)
    
    adj_top100 = make_edge_matrix(t_mat, all_mask, max_edges=100)
    strength_top100 = compute_node_strength(adj_top100)
    
    output_C1 = out_dir / f"panelC1_glassbrain_top100_{c['name']}.pdf"
    plot_glass_brain(adj_top100, strength_top100, c['title'], output_C1, vmax=vmax)
    print(f"  ✓ {output_C1.name}")
    
    # ===== C2: uncorrected p<0.005 =====
    print(f"  C2: uncorrected p<0.005")
    mask_unc = (p_unc < 0.005)
    n_unc = (mask_unc & triu).sum()
    print(f"     uncorrected p<0.005: {n_unc} edges")
    
    if n_unc > 0:
        # 如果太多 (>500), 取前 500
        max_show = 500 if n_unc > 500 else None
        adj_unc = make_edge_matrix(t_mat, mask_unc, max_edges=max_show)
        strength_unc = compute_node_strength(adj_unc)
        
        output_C2 = out_dir / f"panelC2_glassbrain_punc005_{c['name']}.pdf"
        plot_glass_brain(adj_unc, strength_unc, c['title'], output_C2, vmax=vmax)
        print(f"  ✓ {output_C2.name}")
    else:
        print(f"     ⏭ 跳过 (0 边)")
    
    # ===== C3: 节点 hub 度数图 =====
    # 每个节点在 uncorrected p<0.05 的连接数 (degree)
    print(f"  C3: 节点 hub 度数")
    mask_hub = (p_unc < 0.05) & triu
    
    # 度数 = 该节点显著连接数
    # 上三角对称化处理
    full_mask = mask_hub | mask_hub.T
    degree = full_mask.sum(axis=1)
    
    # 按 t 值正负分别统计
    pos_mask = full_mask & (t_mat > 0)
    neg_mask = full_mask & (t_mat < 0)
    pos_degree = pos_mask.sum(axis=1)
    neg_degree = neg_mask.sum(axis=1)
    
    print(f"     最大度数: {degree.max()} (node {degree.argmax()+1}: {roi_meta.iloc[degree.argmax()]['label']})")
    
    # 画 hub 度数玻璃脑 (没有边, 只有节点)
    if degree.max() > 0:
        # 节点大小按度数, 颜色按所属网络
        node_size_hub = 5 + 40 * (degree / max(degree.max(), 1))
        
        fig = plt.figure(figsize=(13, 4))
        display = plotting.plot_markers(
            node_values=degree,
            node_coords=coords,
            node_size=node_size_hub.tolist(),
            node_cmap=plt.cm.YlOrRd,
            display_mode='lzry',
            title=f'{c["title"]}  |  Hub degree (p<0.05 uncorr)',
            figure=fig,
        )
        output_C3 = out_dir / f"panelC3_hubdegree_{c['name']}.pdf"
        display.savefig(str(output_C3), dpi=300)
        display.savefig(str(output_C3).replace('.pdf', '.png'), dpi=300)
        display.close()
        print(f"  ✓ {output_C3.name}")
    
    # ===== 保存 hub 表 (供后续 panel D 用) =====
    hub_df = roi_meta.copy()
    hub_df['degree_total'] = degree
    hub_df['degree_pos'] = pos_degree
    hub_df['degree_neg'] = neg_degree
    hub_df = hub_df.sort_values('degree_total', ascending=False)
    hub_df.to_csv(out_dir / f"hub_degree_{c['name']}.csv", index=False)
    print(f"  ✓ hub_degree_{c['name']}.csv")
    
    print(f"     Top 5 hubs:")
    for _, row in hub_df.head().iterrows():
        print(f"       {row['label']:35s}  degree={row['degree_total']}  ({row['network']})")
    
    print()

print(f"✅ Panel C 全部完成")
print(f"输出位置: {VIZ_DIR}/figure_*/panelC*_*.pdf")
print(f"\n💡 三个版本说明:")
print(f"   C1 Top 100:   按 |t| 选前 100 条边 → 论文主图")
print(f"   C2 p<0.005:   中度阈值边 → 备选/补充")
print(f"   C3 Hub 度数:  节点显著连接数 → 论文主图 (展示 hub 区域)")
