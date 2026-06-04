"""
FC 网络可视化 - 步骤 5: Panel D
=============================================================
弦图 (Chord Diagram) - Nat Med 风格
  - 外圈: 7 个网络的色弧, 弧长 = 该网络在显著连接中参与的次数
  - 内弦: 显著连接, 颜色按 t 值正负 (红=增加, 蓝=减少)
  - 弦的粗细按 |t| 缩放
  - 抽象、突出网络层面的关系

输出 3 个版本 / 对比:
  - D1: Top 50 边
  - D2: uncorrected p<0.005
  - D3: 网络对水平 (基于 7×7 矩阵)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import to_rgba, LinearSegmentedColormap
from pathlib import Path
from scipy.special import binom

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

n_rois = len(roi_meta)
n_net = len(NETWORK_ORDER)

# 每个 ROI 的网络归属 (按 roi_id 排序)
roi_networks = roi_meta['network'].values

# 每个网络在圆周上的位置
net_to_idx = {n: i for i, n in enumerate(NETWORK_ORDER)}


def bezier_curve(p0, p1, p2, n_points=50):
    """二次贝塞尔曲线"""
    t = np.linspace(0, 1, n_points).reshape(-1, 1)
    p0, p1, p2 = np.array(p0), np.array(p1), np.array(p2)
    points = (1 - t)**2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2
    return points[:, 0], points[:, 1]


def plot_chord_diagram(t_mat, edge_mask, title, output_pdf, vmax=None,
                       n_top=None, level='roi'):
    """
    画弦图
    
    edge_mask: bool 矩阵, True 表示这条边要画
    n_top: 限制最多画多少条 (按 |t|)
    level: 'roi' (400×400) 或 'network' (7×7 网络对水平)
    """
    if vmax is None:
        nz = t_mat[edge_mask]
        if len(nz) > 0:
            vmax = np.percentile(np.abs(nz), 99)
        else:
            vmax = 1
    
    # 选边
    triu = np.triu(np.ones_like(t_mat), k=1).astype(bool)
    valid = edge_mask & triu
    
    if n_top is not None and valid.sum() > n_top:
        abs_t = np.abs(t_mat) * valid
        threshold = np.sort(abs_t.flatten())[-n_top]
        valid = valid & (abs_t >= threshold)
    
    n_edges = valid.sum()
    if n_edges == 0:
        print(f"    ⚠ 没有边可画")
        return
    
    # 提取边: (i, j, t)
    ii, jj = np.where(valid)
    edges = [(i, j, t_mat[i, j]) for i, j in zip(ii, jj)]
    
    # ===== 计算每个 ROI 在圆周上的位置 =====
    # 按网络分组排列, 网络之间留 gap
    radius = 1.0
    gap_angle = 0.04  # 网络之间的间隙
    total_gap = gap_angle * n_net
    available_arc = 2 * np.pi - total_gap
    
    # 每个网络在圆周上的角度范围
    network_arcs = {}  # net -> (start_angle, end_angle)
    cur_angle = np.pi / 2  # 从顶部开始
    
    if level == 'roi':
        # 按 ROI 数量分配弧长
        for net in NETWORK_ORDER:
            n_in_net = (roi_networks == net).sum()
            arc_len = available_arc * n_in_net / n_rois
            network_arcs[net] = (cur_angle, cur_angle - arc_len)
            cur_angle -= arc_len + gap_angle
        
        # 每个 ROI 的角度
        roi_angles = np.zeros(n_rois)
        for net in NETWORK_ORDER:
            in_net_idx = np.where(roi_networks == net)[0]
            net_start, net_end = network_arcs[net]
            angles = np.linspace(net_start, net_end, len(in_net_idx) + 2)[1:-1]
            roi_angles[in_net_idx] = angles
    else:
        # network level: 7 个 sector, 等分
        sector_size = available_arc / n_net
        for i, net in enumerate(NETWORK_ORDER):
            net_start = cur_angle
            net_end = cur_angle - sector_size
            network_arcs[net] = (net_start, net_end)
            cur_angle = net_end - gap_angle
    
    # ===== 绘图 =====
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-1.4, 1.4)
    ax.set_aspect('equal')
    ax.axis('off')
    
    # 画外圈 (网络色弧)
    arc_thickness = 0.06
    for net, (start_angle, end_angle) in network_arcs.items():
        # 弧形 polygon
        n_pts = 80
        angles = np.linspace(start_angle, end_angle, n_pts)
        outer_x = (radius + arc_thickness) * np.cos(angles)
        outer_y = (radius + arc_thickness) * np.sin(angles)
        inner_x = radius * np.cos(angles[::-1])
        inner_y = radius * np.sin(angles[::-1])
        
        x = np.concatenate([outer_x, inner_x])
        y = np.concatenate([outer_y, inner_y])
        
        ax.fill(x, y, color=NETWORK_COLORS[net], edgecolor='black', linewidth=0.4)
        
        # 网络名标签
        mid_angle = (start_angle + end_angle) / 2
        label_r = radius + arc_thickness + 0.07
        label_x = label_r * np.cos(mid_angle)
        label_y = label_r * np.sin(mid_angle)
        
        # 文字旋转角度
        rot = np.degrees(mid_angle)
        if -90 < rot < 90:
            ha = 'left' if np.cos(mid_angle) > 0 else 'right'
        else:
            ha = 'right' if np.cos(mid_angle) > 0 else 'left'
        
        ax.text(label_x, label_y, SHORT_NAMES[net],
                ha='center', va='center', fontsize=11, fontweight='bold',
                color=NETWORK_COLORS[net])
    
    # 画弦 (内部贝塞尔曲线)
    edges.sort(key=lambda e: abs(e[2]))  # 弱的先画, 强的后画 (在上层)
    
    for i, j, t_val in edges:
        if level == 'roi':
            angle_i = roi_angles[i]
            angle_j = roi_angles[j]
        else:
            # network level: i, j 是网络索引
            net_i = NETWORK_ORDER[i]
            net_j = NETWORK_ORDER[j]
            mid_i = sum(network_arcs[net_i]) / 2
            mid_j = sum(network_arcs[net_j]) / 2
            angle_i, angle_j = mid_i, mid_j
        
        x_i = radius * np.cos(angle_i)
        y_i = radius * np.sin(angle_i)
        x_j = radius * np.cos(angle_j)
        y_j = radius * np.sin(angle_j)
        
        # 控制点: 略向圆心方向
        cx = (x_i + x_j) / 4  # 偏向圆心
        cy = (y_i + y_j) / 4
        
        bx, by = bezier_curve([x_i, y_i], [cx, cy], [x_j, y_j])
        
        # 颜色: 红 = 正, 蓝 = 负
        ratio = min(abs(t_val) / vmax, 1.0)  # 限制在 [0, 1]
        if t_val > 0:
            color = plt.cm.Reds(ratio)
        else:
            color = plt.cm.Blues(ratio)
        
        # 粗细
        lw = 0.3 + 1.5 * ratio
        alpha = min(0.4 + 0.5 * ratio, 0.95)
        
        ax.plot(bx, by, color=color, linewidth=lw, alpha=alpha,
                solid_capstyle='round')
    
    # 标题
    ax.set_title(f'{title}\n{n_edges} edges',
                 fontsize=10, pad=14)
    
    # Colorbar (双向)
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    cmap_div = plt.cm.RdBu_r
    norm = Normalize(vmin=-vmax, vmax=vmax)
    sm = ScalarMappable(cmap=cmap_div, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.02, shrink=0.6)
    cbar.set_label('t-value', fontsize=8)
    cbar.ax.tick_params(labelsize=7, width=0.4, length=2)
    cbar.outline.set_linewidth(0.5)
    
    plt.tight_layout()
    fig.savefig(output_pdf, dpi=300, bbox_inches='tight')
    fig.savefig(str(output_pdf).replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def aggregate_to_network(t_mat, p_mat=None):
    """聚合 400×400 到 7×7"""
    n_net = len(NETWORK_ORDER)
    mean_t = np.zeros((n_net, n_net))
    mean_p = np.ones((n_net, n_net))
    
    for i, net_a in enumerate(NETWORK_ORDER):
        for j, net_b in enumerate(NETWORK_ORDER):
            mask_a = (roi_networks == net_a)
            mask_b = (roi_networks == net_b)
            sub = t_mat[np.ix_(mask_a, mask_b)]
            if i == j:
                iu = np.triu_indices(sub.shape[0], k=1)
                vals = sub[iu]
            else:
                vals = sub.flatten()
            mean_t[i, j] = vals.mean()
    
    return mean_t


# ===== 主流程 =====
contrasts = [
    {'name': 'PDOFF_vs_PDON', 'title': 'PD-OFF vs PD-ON (Levodopa effect)'},
    {'name': 'PDOFF_vs_HC',   'title': 'PD-OFF vs HC (Disease state)'},
    {'name': 'PDON_vs_HC',    'title': 'PD-ON vs HC (Treated state)'},
]

print(f"\n{'='*60}")
print("Panel D: 弦图")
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
    
    # ===== D1: Top 50 (主图首选) =====
    print(f"  D1: Top 50 (ROI level)")
    all_mask = np.ones_like(t_mat, dtype=bool)
    np.fill_diagonal(all_mask, False)
    output_D1 = out_dir / f"panelD1_chord_top50_{c['name']}.pdf"
    plot_chord_diagram(t_mat, all_mask, c['title'], output_D1,
                       vmax=vmax, n_top=50, level='roi')
    print(f"  ✓ {output_D1.name}")
    
    # ===== D2: Top 100 =====
    output_D2 = out_dir / f"panelD2_chord_top100_{c['name']}.pdf"
    plot_chord_diagram(t_mat, all_mask, c['title'], output_D2,
                       vmax=vmax, n_top=100, level='roi')
    print(f"  ✓ {output_D2.name}")
    
    # ===== D3: 网络对水平 (基于 Panel B 的 7×7) =====
    print(f"  D3: 网络对水平 (7×7)")
    t_net = aggregate_to_network(t_mat)
    
    # 7×7 网络的弦图: 用网络间均值 t 值作为弦
    net_mask = np.abs(t_net) > 0.5  # 只画 |t|>0.5 的网络对
    np.fill_diagonal(net_mask, False)
    
    output_D3 = out_dir / f"panelD3_chord_network_{c['name']}.pdf"
    plot_chord_diagram(t_net, net_mask, c['title'], output_D3,
                       vmax=np.abs(t_net).max(), level='network')
    print(f"  ✓ {output_D3.name}")
    
    print()

print(f"✅ Panel D 全部完成")
print(f"\n💡 推荐主图: panelD1_chord_top50_*.pdf (干净, Nat Med 风格)")
print(f"💡 也可以用: panelD3_chord_network_*.pdf (网络层面, 抽象简洁)")
