"""
Brain 期刊投稿级单页布局 (直接 matplotlib 合成)
=============================================================
对每个对比生成一张紧凑大图:

  ┌──────────────────────┬──────────────────────────────┐
  │  A: 8×8 网络矩阵     │  B: 网络弦图                 │
  ├──────────────────────┴──────────────────────────────┤
  │   C: 玻璃脑 4 视角横排 (Top 50 边)                  │
  ├─────────────────────────┬───────────────────────────┤
  │   D1: 散点 1            │  D2: 散点 2               │
  │   (DA ↔ VA 网络)        │  (DM ↔ FP)                │
  └─────────────────────────┴───────────────────────────┘

只对 PDOFF_vs_PDON 加散点 (因为相关分析是 levodopa 效应专属)
对 PDOFF_vs_HC, PDON_vs_HC 不加散点 (跨组比较没有同样的临床相关)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgba
from matplotlib.cm import ScalarMappable
from scipy import stats
from statsmodels.stats.multitest import multipletests
from pathlib import Path
from nilearn import plotting

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

VIZ_DIR = WORKDIR / "fc_visualization_450"
SHARED_DIR = WORKDIR / "fc_visualization" / "shared"
FC_DIR = WORKDIR / "fc_analysis_450" / "group_fc"          # t 矩阵将现算并缓存于此
FC_MATRICES = WORKDIR / "fc_analysis_450" / "fc_matrices"
FC_DIR.mkdir(parents=True, exist_ok=True)

FINAL_DIR = VIZ_DIR / "FINAL_brain_style"
FINAL_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 8,
    'axes.linewidth': 0.6,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.bbox': 'tight',
})

# ===== 加载 450 元数据 (皮层 400 + Tian S3 50) =====
meta = pd.read_csv(SHARED_DIR / "roi_metadata_450.csv")
meta = meta.sort_values('roi_id').reset_index(drop=True)


# ===== 全局配色 =====
NETWORK_ORDER = ['Visual', 'SomMot', 'DorsAttn', 'SalVentAttn', 'Limbic',
                 'Cont', 'Default', 'Subcortex']
NETWORK_COLORS = {
    'Visual': '#781286', 'SomMot': '#4682B4', 'DorsAttn': '#00760E',
    'SalVentAttn': '#C43AFA', 'Limbic': '#DCF8A4', 'Cont': '#E69422',
    'Default': '#CD3E4E', 'Subcortex': '#8B4513',
}
SHORT_NAMES = {
    'Visual': 'Vis', 'SomMot': 'SM', 'DorsAttn': 'DA',
    'SalVentAttn': 'VA', 'Limbic': 'Lim', 'Cont': 'FP',
    'Default': 'DM', 'Subcortex': 'Sub',
}
n_net = len(NETWORK_ORDER)
n_rois = 450

CMAP = LinearSegmentedColormap.from_list(
    'paper_RdBu_r',
    [(0.0,'#2166AC'),(0.25,'#67A9CF'),(0.5,'#F7F7F7'),
     (0.75,'#EF8A62'),(1.0,'#B2182B')],
)

coords = meta[['mni_x', 'mni_y', 'mni_z']].values
node_colors_full = np.array([
    to_rgba(NETWORK_COLORS.get(n, '#888888')) for n in meta['network']
])
roi_networks = meta['network'].values

# 网络索引 (用于 8×8 + 散点)
net_idx = {net: meta[meta['network']==net].index.tolist() for net in NETWORK_ORDER}

# 临床数据
master = pd.read_csv(WORKDIR / "Clinical data" / "master_clinical_imaging.csv")
master_wide = pd.read_csv(WORKDIR / "Clinical data" / "master_clinical_wide.csv")
pd_off = master[(master['group']=='PD') & (master['session']=='OFF')]
pd_on = master[(master['group']=='PD') & (master['session']=='ON')]
pair_ids = sorted(set(pd_off['pair_id']) & set(pd_on['pair_id']))


# ============================================================
# 工具: 加载 group FC 矩阵
# ============================================================
def load_group_fcs(rows):
    fcs = []
    for _, r in rows.iterrows():
        f = FC_MATRICES / f"{r['bids_id']}_fc.npy"
        if f.exists():
            fcs.append(np.load(f))
    return np.stack(fcs) if fcs else None


def subj_network_mean(fc_mat):
    out = np.zeros((n_net, n_net))
    for i, net_a in enumerate(NETWORK_ORDER):
        for j, net_b in enumerate(NETWORK_ORDER):
            mask_a = (roi_networks == net_a)
            mask_b = (roi_networks == net_b)
            if not (mask_a.any() and mask_b.any()): continue
            sub = fc_mat[np.ix_(mask_a, mask_b)]
            if i == j:
                iu = np.triu_indices(sub.shape[0], k=1)
                out[i, j] = sub[iu].mean()
            else:
                out[i, j] = sub.mean()
    return out


# ============================================================
# Panel A: 8×8 网络矩阵 (下三角带显著性)
# ============================================================
def draw_panel_A(ax, contrast):
    rows_a = contrast['a_filter'](master)
    rows_b = contrast['b_filter'](master)
    fcs_a = load_group_fcs(rows_a)
    fcs_b = load_group_fcs(rows_b)
    if fcs_a is None or fcs_b is None: return None
    
    network_a = np.stack([subj_network_mean(fc) for fc in fcs_a])
    network_b = np.stack([subj_network_mean(fc) for fc in fcs_b])
    
    if contrast['paired']:
        n_min = min(len(network_a), len(network_b))
        diff = network_a[:n_min] - network_b[:n_min]
        t_real, _ = stats.ttest_1samp(diff, 0)
    else:
        t_real, _ = stats.ttest_ind(network_a, network_b)
    
    # 置换检验
    np.random.seed(42)
    n_perm = 5000
    t_null = np.zeros((n_perm, n_net, n_net))
    if contrast['paired']:
        n_min = min(len(network_a), len(network_b))
        diff = network_a[:n_min] - network_b[:n_min]
        for k in range(n_perm):
            signs = np.random.choice([-1, 1], size=n_min).reshape(-1, 1, 1)
            t_null[k], _ = stats.ttest_1samp(diff * signs, 0)
    else:
        combined = np.concatenate([network_a, network_b])
        n_a = len(network_a)
        for k in range(n_perm):
            perm = np.random.permutation(combined)
            t_null[k], _ = stats.ttest_ind(perm[:n_a], perm[n_a:])
    
    p_real = (np.abs(t_null) >= np.abs(t_real)).mean(axis=0)
    
    # FDR
    iu = np.triu_indices(n_net, k=0)
    p_flat = p_real[iu]
    _, p_fdr_flat, _, _ = multipletests(p_flat, alpha=0.05, method='fdr_bh')
    p_fdr_net = np.ones((n_net, n_net))
    p_fdr_net[iu] = p_fdr_flat
    p_fdr_net[(iu[1], iu[0])] = p_fdr_flat
    
    vmax = max(np.abs(t_real).max(), 0.5)
    
    # 显示下三角 (含对角线), 上三角 mask
    t_display = t_real.copy().astype(float)
    mask_upper = np.triu(np.ones_like(t_display), k=1).astype(bool)
    t_display[mask_upper] = np.nan
    
    cmap_with_nan = CMAP.copy()
    cmap_with_nan.set_bad('white')
    
    im = ax.imshow(t_display, cmap=cmap_with_nan, vmin=-vmax, vmax=vmax,
                   aspect='equal', interpolation='nearest')
    
    # 网格
    for i in range(n_net + 1):
        ax.axhline(i - 0.5, color='white', linewidth=0.8)
        ax.axvline(i - 0.5, color='white', linewidth=0.8)
    
    # 标注
    for i in range(n_net):
        for j in range(n_net):
            if j > i: continue
            t_val = t_real[i, j]
            p_unc = p_real[i, j]
            p_fdr = p_fdr_net[i, j]
            
            txt_color = 'white' if abs(t_val) > vmax * 0.55 else 'black'
            
            if p_fdr < 0.05: stars = '**'
            elif p_unc < 0.05: stars = '*'
            else: stars = ''
            
            ax.text(j, i - 0.10, f'{t_val:.2f}', ha='center', va='center',
                fontsize=6.5, color=txt_color)
            if stars:
                ax.text(j, i + 0.22, stars, ha='center', va='center',
                    fontsize=8.5, color=txt_color, fontweight='bold')
    
    short_names = [SHORT_NAMES[n] for n in NETWORK_ORDER]
    ax.set_xticks(range(n_net))
    ax.set_yticks(range(n_net))
    ax.set_xticklabels(short_names, fontsize=8)
    ax.set_yticklabels(short_names, fontsize=8)
    
    for i, net in enumerate(NETWORK_ORDER):
        ax.get_xticklabels()[i].set_color(NETWORK_COLORS[net])
        ax.get_xticklabels()[i].set_fontweight('bold')
        ax.get_yticklabels()[i].set_color(NETWORK_COLORS[net])
        ax.get_yticklabels()[i].set_fontweight('bold')
    
    ax.tick_params(length=0, pad=2)
    
    # Colorbar
    cax = ax.inset_axes([1.04, 0.15, 0.04, 0.7])
    cbar = plt.colorbar(im, cax=cax)
    cbar.set_label('Mean t-value', fontsize=7)
    cbar.ax.tick_params(labelsize=6, width=0.4)
    cbar.outline.set_linewidth(0.4)
    
    return {'t': t_real, 'p': p_real, 'p_fdr': p_fdr_net}


# ============================================================
# Panel B: 8 sector 弦图
# ============================================================
def bezier_curve(p0, p1, p2, n_points=80):
    t = np.linspace(0, 1, n_points).reshape(-1, 1)
    p0, p1, p2 = np.array(p0), np.array(p1), np.array(p2)
    points = (1 - t)**2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2
    return points[:, 0], points[:, 1]


def draw_panel_B(ax, panel_A_result):
    if panel_A_result is None: return
    t_net = panel_A_result['t']
    p_net = panel_A_result['p']
    p_fdr_net = panel_A_result['p_fdr']
    
    edges = []
    for i in range(n_net):
        for j in range(i+1, n_net):
            t_val = t_net[i, j]
            if abs(t_val) < 0.3: continue
            edges.append((i, j, t_val, p_net[i, j], p_fdr_net[i, j]))
    
    if not edges: return
    
    radius = 1.0
    gap_angle = 0.04
    available_arc = 2 * np.pi - gap_angle * n_net
    sector_size = available_arc / n_net
    
    network_arcs = {}
    cur_angle = np.pi / 2
    for net in NETWORK_ORDER:
        net_start = cur_angle
        net_end = cur_angle - sector_size
        network_arcs[net] = (net_start, net_end)
        cur_angle = net_end - gap_angle
    
    ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.6, 1.6)
    ax.set_aspect('equal'); ax.axis('off')
    
    arc_thickness = 0.07
    for net, (start_angle, end_angle) in network_arcs.items():
        n_pts = 80
        angles = np.linspace(start_angle, end_angle, n_pts)
        outer_x = (radius + arc_thickness) * np.cos(angles)
        outer_y = (radius + arc_thickness) * np.sin(angles)
        inner_x = radius * np.cos(angles[::-1])
        inner_y = radius * np.sin(angles[::-1])
        x = np.concatenate([outer_x, inner_x])
        y = np.concatenate([outer_y, inner_y])
        ax.fill(x, y, color=NETWORK_COLORS[net], edgecolor='black', linewidth=0.4)
        
        mid_angle = (start_angle + end_angle) / 2
        label_r = radius + arc_thickness + 0.10
        label_x = label_r * np.cos(mid_angle)
        label_y = label_r * np.sin(mid_angle)
        ax.text(label_x, label_y, SHORT_NAMES[net],
            ha='center', va='center', fontsize=10, fontweight='bold',
            color=NETWORK_COLORS[net])
    
    edges.sort(key=lambda e: abs(e[2]))
    vmax = max(np.abs(t_net).max(), 0.5)
    
    for i, j, t_val, p_unc, p_fdr in edges:
        net_i = NETWORK_ORDER[i]
        net_j = NETWORK_ORDER[j]
        mid_i = sum(network_arcs[net_i]) / 2
        mid_j = sum(network_arcs[net_j]) / 2
        
        x_i = radius * np.cos(mid_i); y_i = radius * np.sin(mid_i)
        x_j = radius * np.cos(mid_j); y_j = radius * np.sin(mid_j)
        cx = (x_i + x_j) / 4; cy = (y_i + y_j) / 4
        bx, by = bezier_curve([x_i, y_i], [cx, cy], [x_j, y_j])
        
        ratio = min(abs(t_val) / vmax, 1.0)
        color = plt.cm.Reds(0.4 + 0.5*ratio) if t_val > 0 else plt.cm.Blues(0.4 + 0.5*ratio)
        
        if p_fdr < 0.05:
            lw = 2.2; alpha = 0.95
        elif p_unc < 0.05:
            lw = 1.5; alpha = 0.80
        else:
            lw = 0.5; alpha = 0.35
        
        ax.plot(bx, by, color=color, linewidth=lw, alpha=alpha,
                solid_capstyle='round')
    
    # Colorbar
    norm = Normalize(vmin=-vmax, vmax=vmax)
    sm = ScalarMappable(cmap=plt.cm.RdBu_r, norm=norm)
    sm.set_array([])
    cax = ax.inset_axes([0.92, 0.22, 0.03, 0.55])
    cbar = plt.colorbar(sm, cax=cax)
    cbar.set_label('t-value', fontsize=7)
    cbar.ax.tick_params(labelsize=6, width=0.4)
    cbar.outline.set_linewidth(0.4)


# ============================================================
# Panel C: 玻璃脑 4 视角 (Top 50)
# ============================================================
def draw_panel_C(fig, gs_slot, t_mat, contrast_label):
    triu_mask = np.triu(np.ones_like(t_mat), k=1).astype(bool)
    abs_t = np.abs(t_mat) * triu_mask
    threshold = np.sort(abs_t.flatten())[-50]
    mask = (abs_t >= threshold) & triu_mask
    adj = np.zeros_like(t_mat)
    adj[mask] = t_mat[mask]
    adj = (adj + adj.T) / 2
    
    strength = np.abs(adj).sum(axis=1)
    involved = (strength > 0)
    n_inv = involved.sum()
    n_edges = (np.abs(adj) > 0).sum() // 2
    n_sub = involved[400:].sum()
    
    coords_show = coords[involved]
    colors_show = node_colors_full[involved]
    strength_show = strength[involved]
    size_show = (8 + 50 * (strength_show / max(strength_show.max(), 1))).tolist()
    adj_show = adj[np.ix_(involved, involved)]
    vmax = max(np.percentile(np.abs(t_mat[triu_mask]), 99), 1.0)
    
    # 在指定 gs_slot 内画
    sub_ax = fig.add_subplot(gs_slot)
    sub_ax.axis('off')
    
    # nilearn plot_connectome 需要它自己的 figure / axes
    # 用 inset_axes 的方法不工作; 改成临时 figure 渲染再贴回
    import tempfile
    
    tmp_dir = Path(tempfile.gettempdir())
    tmp_png = tmp_dir / f"panelC_temp_{contrast_label}.png"
    
    fig_tmp = plt.figure(figsize=(13, 3.2))
    display = plotting.plot_connectome(
        adj_show, coords_show,
        node_color=colors_show, node_size=size_show,
        edge_cmap=plt.cm.RdBu_r, edge_vmin=-vmax, edge_vmax=vmax,
        edge_kwargs={'linewidth': 0.9, 'alpha': 0.85},
        node_kwargs={'edgecolors': 'black', 'linewidths': 0.3},
        display_mode='lzry', figure=fig_tmp, colorbar=True,
        annotate=True,
    )
    display.savefig(str(tmp_png), dpi=200)
    display.close()
    plt.close(fig_tmp)
    
    # 把 PNG 贴回主图
    import matplotlib.image as mpimg
    img = mpimg.imread(str(tmp_png))
    sub_ax.imshow(img)
    sub_ax.set_title(
        f'{n_edges} edges, {n_inv} nodes ({n_sub} subcortex)',
        fontsize=9, pad=2, loc='left')
    
    return sub_ax


# ============================================================
# Panel D: 散点图 (仅 PDOFF_vs_PDON)
# ============================================================
def edge_delta(fc_off, fc_on, i, j):
    return fc_off[i, j] - fc_on[i, j]


def network_delta(fc_off, fc_on, idx_a, idx_b):
    return fc_off[np.ix_(idx_a, idx_b)].mean() - fc_on[np.ix_(idx_a, idx_b)].mean()


def compute_correlations():
    """返回 PD pair 的 ΔFC + 临床表"""
    records = []
    for pid in pair_ids:
        bid_off = pd_off[pd_off['pair_id']==pid].iloc[0]['bids_id']
        bid_on = pd_on[pd_on['pair_id']==pid].iloc[0]['bids_id']
        off_f = FC_MATRICES / f"{bid_off}_fc.npy"
        on_f = FC_MATRICES / f"{bid_on}_fc.npy"
        if not (off_f.exists() and on_f.exists()): continue
        fc_off = np.load(off_f)
        fc_on = np.load(on_f)
        
        rec = {'pair_id': pid}
        # D1: DA-VA 网络层面
        rec['DA_VA'] = network_delta(fc_off, fc_on, net_idx['DorsAttn'], net_idx['SalVentAttn'])
        # D2: DM_Temp_10 (158) ↔ Cont_Par_2 (333) 边水平
        rec['DM_FP'] = edge_delta(fc_off, fc_on, 157, 332)  # 0-indexed
        # D3: DorsAttn_Post_12 (282) ↔ aPUT-lh (429) 皮层-皮层下
        rec['DA_aPUT'] = edge_delta(fc_off, fc_on, 281, 428)  # 0-indexed
        records.append(rec)
    df = pd.DataFrame(records).merge(master_wide, on='pair_id', how='left')
    return df


def draw_scatter(ax, x, y, title, color):
    mask = ~(np.isnan(x) | np.isnan(y))
    x = np.array(x)[mask]; y = np.array(y)[mask]
    
    ax.scatter(x, y, s=22, color=color, alpha=0.65,
        edgecolor='black', linewidth=0.3, zorder=3)
    
    slope, intercept, r, p, se = stats.linregress(x, y)
    x_line = np.linspace(x.min(), x.max(), 100)
    y_line = slope * x_line + intercept
    n_pts = len(x); x_mean = x.mean()
    se_pred = se * np.sqrt(1/n_pts + (x_line - x_mean)**2 / np.sum((x - x_mean)**2))
    
    line_color = '#B2182B' if r > 0 else '#2166AC'
    ax.plot(x_line, y_line, color=line_color, linewidth=1.4, zorder=2)
    ax.fill_between(x_line, y_line - 1.96*se_pred, y_line + 1.96*se_pred,
        color=line_color, alpha=0.18, zorder=1, edgecolor='none')
    
    if p < 0.001: sig = '***'; p_str = 'p < 0.001'
    elif p < 0.01: sig = '**'; p_str = f'p = {p:.3f}'
    elif p < 0.05: sig = '*'; p_str = f'p = {p:.3f}'
    else: sig = ''; p_str = f'p = {p:.3f}'
    
    ax.text(0.04, 0.96, f'r = {r:.3f}{sig}\n{p_str}\nn = {len(x)}',
        transform=ax.transAxes, va='top', ha='left', fontsize=7.5,
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
            edgecolor='lightgray', linewidth=0.3, alpha=0.92))
    
    ax.set_title(title, fontsize=9, pad=4)
    ax.set_xlabel('UPDRS-III improvement rate', fontsize=7.5)
    ax.tick_params(labelsize=7, width=0.4, length=2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(0.5)
    ax.spines['bottom'].set_linewidth(0.5)


# ============================================================
# 主流程: 一张大图 = 一个对比
# ============================================================
def make_figure(contrast, scatter_df=None):
    name = contrast['name']
    title = contrast['title']
    figno = contrast['figno']
    has_scatter = (name == 'PDOFF_vs_PDON' and scatter_df is not None)
    
    print(f"\n{'='*60}\n{name}\n{'='*60}")
    
    # 现算 450×450 边级 t 矩阵 (panel C 用)，并缓存
    t_cache = FC_DIR / f"{name}_t.npy"
    if t_cache.exists():
        t_mat = np.load(t_cache)
    else:
        fcs_a = load_group_fcs(contrast['a_filter'](master))
        fcs_b = load_group_fcs(contrast['b_filter'](master))
        if contrast['paired']:
            nm = min(len(fcs_a), len(fcs_b))
            t_mat, _ = stats.ttest_1samp(fcs_a[:nm] - fcs_b[:nm], 0, axis=0)
        else:
            t_mat, _ = stats.ttest_ind(fcs_a, fcs_b, axis=0)
        t_mat = np.nan_to_num(t_mat)
        np.fill_diagonal(t_mat, 0)
        np.save(t_cache, t_mat)
    
    # 创建大图: 14 × 14 inch
    if has_scatter:
        fig = plt.figure(figsize=(13, 14))
        gs = GridSpec(
            nrows=4, ncols=2,
            height_ratios=[0.45, 4.5, 4.5, 3.5],
            hspace=0.35, wspace=0.30,
            figure=fig,
            left=0.06, right=0.96, top=0.97, bottom=0.05,
        )
        # row 0: 标题占 2 列
        # row 1: A | B
        # row 2: C 占 2 列
        # row 3: D1 | D2
    else:
        fig = plt.figure(figsize=(13, 11))
        gs = GridSpec(
            nrows=3, ncols=2,
            height_ratios=[0.45, 4.5, 4.5],
            hspace=0.35, wspace=0.30,
            figure=fig,
            left=0.06, right=0.96, top=0.96, bottom=0.05,
        )
    
    # ----- 标题 -----
    ax_title = fig.add_subplot(gs[0, :])
    ax_title.axis('off')
    ax_title.text(0.5, 0.6, title,
        ha='center', va='center', fontsize=13, fontweight='bold',
        transform=ax_title.transAxes)
    ax_title.text(0.5, 0.05,
        '450-ROI parcellation (Schaefer-400 + Tian S3-50)',
        ha='center', va='center', fontsize=8.5, color='black', style='italic',
        transform=ax_title.transAxes)
    
    # ----- Panel A: 8×8 矩阵 -----
    ax_A = fig.add_subplot(gs[1, 0])
    panel_A_result = draw_panel_A(ax_A, contrast)
    ax_A.text(-0.10, 1.05, 'i', transform=ax_A.transAxes,
        fontsize=13, fontweight='bold', va='top', ha='left', color='black')
    ax_A.text(0.5, -0.15,
        '* p<0.05 (uncorr)   ** p<0.05 (FDR)',
        ha='center', fontsize=7, color='black',
        transform=ax_A.transAxes)
    
    # ----- Panel B: 弦图 -----
    ax_B = fig.add_subplot(gs[1, 1])
    draw_panel_B(ax_B, panel_A_result)
    ax_B.text(-0.05, 1.05, 'ii', transform=ax_B.transAxes,
        fontsize=13, fontweight='bold', va='top', ha='left', color='black')
    
    # ----- Panel C: 玻璃脑 -----
    sub_ax = draw_panel_C(fig, gs[2, :], t_mat, name)
    sub_ax.text(0.0, 1.04, 'iii', transform=sub_ax.transAxes,
        fontsize=13, fontweight='bold', va='top', ha='left', color='black')
    
    # ----- Panel D: 散点 (仅 PDOFF vs PDON) -----
    if has_scatter:
        ax_D1 = fig.add_subplot(gs[3, 0])
        x = scatter_df['UPDRS_III_improvement_rate'].values
        y = scatter_df['DA_VA'].values
        draw_scatter(ax_D1, x, y, 'Inter-attention coupling (DA ↔ VA)', '#1D9E75')
        ax_D1.set_ylabel('ΔFC: DA ↔ VA\n(PD-OFF − PD-ON)', fontsize=7.5)
        ax_D1.text(-0.18, 1.05, 'iv', transform=ax_D1.transAxes,
            fontsize=13, fontweight='bold', va='top', ha='left', color='black')
        
        ax_D2 = fig.add_subplot(gs[3, 1])
        y2 = scatter_df['DM_FP'].values
        draw_scatter(ax_D2, x, y2, 'DM_Temp_10 ↔ FP_Par_2 (strongest edge)', '#CD3E4E')
        ax_D2.set_ylabel('ΔFC: DM ↔ FP edge\n(PD-OFF − PD-ON)', fontsize=7.5)
    
    output_pdf = FINAL_DIR / f"Figure{figno}_{name}.pdf"
    output_png = FINAL_DIR / f"Figure{figno}_{name}.png"
    fig.savefig(output_pdf, dpi=300)
    fig.savefig(output_png, dpi=200)
    plt.close(fig)
    
    print(f"  ✓ {output_pdf.name}")


contrasts = [
    {'name': 'PDOFF_vs_PDON',
     'title': 'PD-OFF vs PD-ON  (Levodopa effect, paired)',
     'figno': 3, 'paired': True,
     'a_filter': lambda df: df[(df['group']=='PD') & (df['session']=='OFF')].sort_values('pair_id'),
     'b_filter': lambda df: df[(df['group']=='PD') & (df['session']=='ON')].sort_values('pair_id')},
    {'name': 'PDOFF_vs_HC',
     'title': 'PD-OFF vs HC  (Disease state)',
     'figno': 4, 'paired': False,
     'a_filter': lambda df: df[(df['group']=='PD') & (df['session']=='OFF')],
     'b_filter': lambda df: df[df['group']=='HC']},
    {'name': 'PDON_vs_HC',
     'title': 'PD-ON vs HC  (Treated state)',
     'figno': 5, 'paired': False,
     'a_filter': lambda df: df[(df['group']=='PD') & (df['session']=='ON')],
     'b_filter': lambda df: df[df['group']=='HC']},
]


print("="*70)
print("Brain 期刊投稿级单页 figure (含散点图)")
print("="*70)

# 算散点数据 (一次)
print("\n📊 计算 PD pair 的 ΔFC...")
scatter_df = compute_correlations()
print(f"  N = {len(scatter_df)}")

for c in contrasts:
    make_figure(c, scatter_df=None)  # S2: drug contrast no longer embeds brain-behaviour scatters (those live in Suppl Fig S1)

print(f"\n{'='*70}\n✅ 完成\n{'='*70}")
print(f"\n输出: {FINAL_DIR}/")
print(f"\n主图:")
print(f"  Figure3_PDOFF_vs_PDON.pdf  ⭐ 含 a-d 4 panel + 2 散点图")
print(f"  Figure4_PDOFF_vs_HC.pdf       仅 a-c 3 panel")
print(f"  Figure5_PDON_vs_HC.pdf        仅 a-c 3 panel")
