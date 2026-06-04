"""
FC 网络可视化 - 步骤 3: Panel B
=============================================================
7×7 网络间均值 t 值矩阵 (Nat Med 风格)
  - 把 400×400 矩阵聚合到 7×7 网络层面
  - 每个 cell 显示该网络对所有连接的均值 t 值
  - 单元格内显示数值
  - 用置换检验做网络对水平的统计 (绕过 79800 次比较的 FDR 困境)

为何这是核心图:
  - 读者一眼看出哪些网络间有变化
  - 7×7 = 28 个比较, FDR 阈值合理
  - Brain / Nat Med / Mov Disord 标配
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from statsmodels.stats.multitest import multipletests
from pathlib import Path

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

VIZ_DIR    = WORKDIR / "fc_visualization"
SHARED_DIR = VIZ_DIR / "shared"
FC_DIR     = WORKDIR / "fc_analysis_lenient" / "group_fc"
FC_MATRICES = WORKDIR / "fc_analysis_lenient" / "fc_matrices"

plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 8,
    'axes.linewidth': 0.6,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

# ===== 加载元数据 =====
roi_meta = pd.read_csv(SHARED_DIR / "roi_metadata.csv")
network_colors = pd.read_csv(SHARED_DIR / "network_colors.csv")
NETWORK_ORDER = network_colors.sort_values('order')['network'].tolist()
NETWORK_COLORS = dict(zip(network_colors['network'], network_colors['color']))

# 短名 (用于显示)
SHORT_NAMES = {
    'Visual': 'Vis', 'SomMot': 'SM', 'DorsAttn': 'DA',
    'SalVentAttn': 'VA', 'Limbic': 'Lim', 'Cont': 'FP', 'Default': 'DM',
}

# 每个 ROI 的网络归属 (按 roi_id 排序，索引 0-399 对应 ROI 1-400)
roi_to_network = roi_meta.set_index('roi_id')['network']
n_rois = len(roi_meta)

# 加载临床数据
master_clean = pd.read_csv(WORKDIR / "Clinical data" / "master_clinical_imaging.csv")

print(f"✓ 加载元数据: {n_rois} 个 ROI")

CMAP = LinearSegmentedColormap.from_list(
    'paper_RdBu_r',
    [
        (0.0,  '#2166AC'),
        (0.25, '#67A9CF'),
        (0.5,  '#F7F7F7'),
        (0.75, '#EF8A62'),
        (1.0,  '#B2182B'),
    ],
)


def compute_network_matrix(t_mat, p_mat=None):
    """
    把 400×400 矩阵聚合成 7×7
    返回 (mean_t, mean_p, n_edges) 三个 7×7 矩阵
    """
    n_net = len(NETWORK_ORDER)
    mean_t = np.zeros((n_net, n_net))
    mean_p = np.ones((n_net, n_net))
    n_edges = np.zeros((n_net, n_net), dtype=int)
    
    # ROI 在哪个网络 (按 0-indexed)
    roi_networks = roi_meta.sort_values('roi_id')['network'].values
    
    for i, net_a in enumerate(NETWORK_ORDER):
        for j, net_b in enumerate(NETWORK_ORDER):
            mask_a = (roi_networks == net_a)
            mask_b = (roi_networks == net_b)
            if not (mask_a.any() and mask_b.any()):
                continue
            
            sub = t_mat[np.ix_(mask_a, mask_b)]
            if i == j:
                # 网络内：取上三角，避免重复计数
                iu = np.triu_indices(sub.shape[0], k=1)
                vals = sub[iu]
            else:
                vals = sub.flatten()
            
            mean_t[i, j] = vals.mean()
            n_edges[i, j] = len(vals)
            
            if p_mat is not None:
                sub_p = p_mat[np.ix_(mask_a, mask_b)]
                if i == j:
                    p_vals = sub_p[iu]
                else:
                    p_vals = sub_p.flatten()
                # 用费舍尔合并 p 值（粗略），网络层面更严格的会用置换
                mean_p[i, j] = stats.combine_pvalues(p_vals)[1]
    
    return mean_t, mean_p, n_edges


def network_permutation_test(group_a_fcs, group_b_fcs, paired=False, n_perm=5000, seed=42):
    """
    在网络对水平做置换检验
    返回 7×7 的 t 矩阵和 p 矩阵
    """
    np.random.seed(seed)
    n_net = len(NETWORK_ORDER)
    roi_networks = roi_meta.sort_values('roi_id')['network'].values
    
    # 计算每个被试每个网络对的均值 FC
    def subj_network_mean(fc_mat):
        out = np.zeros((n_net, n_net))
        for i, net_a in enumerate(NETWORK_ORDER):
            for j, net_b in enumerate(NETWORK_ORDER):
                mask_a = (roi_networks == net_a)
                mask_b = (roi_networks == net_b)
                sub = fc_mat[np.ix_(mask_a, mask_b)]
                if i == j:
                    iu = np.triu_indices(sub.shape[0], k=1)
                    out[i, j] = sub[iu].mean()
                else:
                    out[i, j] = sub.mean()
        return out
    
    print(f"  计算每个被试的网络对均值 FC...")
    network_a = np.stack([subj_network_mean(fc) for fc in group_a_fcs])
    network_b = np.stack([subj_network_mean(fc) for fc in group_b_fcs])
    
    # 真实 t 值
    if paired:
        n = min(len(network_a), len(network_b))
        diff = network_a[:n] - network_b[:n]
        t_real, _ = stats.ttest_1samp(diff, 0)
    else:
        t_real, _ = stats.ttest_ind(network_a, network_b)
    
    # 置换分布
    print(f"  进行 {n_perm} 次置换检验...")
    t_null = np.zeros((n_perm, n_net, n_net))
    
    if paired:
        n = min(len(network_a), len(network_b))
        diff = network_a[:n] - network_b[:n]
        for k in range(n_perm):
            signs = np.random.choice([-1, 1], size=n).reshape(-1, 1, 1)
            t_null[k], _ = stats.ttest_1samp(diff * signs, 0)
    else:
        combined = np.concatenate([network_a, network_b])
        n_a = len(network_a)
        for k in range(n_perm):
            perm = np.random.permutation(combined)
            t_null[k], _ = stats.ttest_ind(perm[:n_a], perm[n_a:])
    
    # 双尾 p 值
    p_real = (np.abs(t_null) >= np.abs(t_real)).mean(axis=0)
    
    return t_real, p_real


def load_group_fcs(rows):
    """加载一组被试的 FC 矩阵"""
    fcs = []
    for _, r in rows.iterrows():
        f = FC_MATRICES / f"{r['bids_id']}_fc.npy"
        if f.exists():
            fcs.append(np.load(f))
    return np.stack(fcs) if fcs else None


# ===== 主流程 =====
contrasts = [
    {
        'name': 'PDOFF_vs_PDON',
        'title': 'PD-OFF vs PD-ON\n(Levodopa effect)',
        'paired': True,
        'a_filter': lambda df: df[(df['group']=='PD') & (df['session']=='OFF')].sort_values('pair_id'),
        'b_filter': lambda df: df[(df['group']=='PD') & (df['session']=='ON')].sort_values('pair_id'),
    },
    {
        'name': 'PDOFF_vs_HC',
        'title': 'PD-OFF vs HC\n(Disease state)',
        'paired': False,
        'a_filter': lambda df: df[(df['group']=='PD') & (df['session']=='OFF')],
        'b_filter': lambda df: df[df['group']=='HC'],
    },
    {
        'name': 'PDON_vs_HC',
        'title': 'PD-ON vs HC\n(Treated state)',
        'paired': False,
        'a_filter': lambda df: df[(df['group']=='PD') & (df['session']=='ON')],
        'b_filter': lambda df: df[df['group']=='HC'],
    },
]

print(f"\n{'='*60}")
print("Panel B: 7×7 网络间均值矩阵")
print(f"{'='*60}\n")

n_net = len(NETWORK_ORDER)

for c in contrasts:
    print(f"📊 {c['name']}")
    
    out_dir = VIZ_DIR / f"figure_{c['name']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载被试 FC
    rows_a = c['a_filter'](master_clean)
    rows_b = c['b_filter'](master_clean)
    fcs_a = load_group_fcs(rows_a)
    fcs_b = load_group_fcs(rows_b)
    
    if fcs_a is None or fcs_b is None:
        print(f"  ⚠ 数据缺失，跳过")
        continue
    print(f"  Group A: {fcs_a.shape}, Group B: {fcs_b.shape}")
    
    # 网络层面置换检验
    t_net, p_net = network_permutation_test(
        fcs_a, fcs_b, paired=c['paired'], n_perm=5000,
    )
    
    # 上三角 + 对角线做 FDR (28 个比较)
    iu = np.triu_indices(n_net, k=0)  # 包含对角线
    p_flat = p_net[iu]
    _, p_fdr_flat, _, _ = multipletests(p_flat, alpha=0.05, method='fdr_bh')
    p_fdr_net = np.ones((n_net, n_net))
    p_fdr_net[iu] = p_fdr_flat
    p_fdr_net[(iu[1], iu[0])] = p_fdr_flat
    
    n_sig_unc = (p_flat < 0.05).sum()
    n_sig_fdr = (p_fdr_flat < 0.05).sum()
    
    print(f"  网络对总数: 28 (上三角+对角线)")
    print(f"  uncorrected p<0.05: {n_sig_unc}/28")
    print(f"  FDR p<0.05:         {n_sig_fdr}/28")
    
    # ===== 绘图 =====
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    
    vmax = max(np.abs(t_net).max(), 0.1)
    
    # ⭐ 关键：左下三角 mask 掉 (设为 NaN, 显示为白色)
    t_display = t_net.copy().astype(float)
    mask_lower = np.tril(np.ones_like(t_display), k=-1).astype(bool)
    t_display[mask_lower] = np.nan
    
    # 自定义 cmap, NaN 显示为白色
    import matplotlib as mpl
    cmap_with_nan = mpl.colormaps.get_cmap('RdBu_r').copy() if hasattr(mpl, 'colormaps') else plt.cm.get_cmap('RdBu_r').copy()
    cmap_with_nan = CMAP.copy()
    cmap_with_nan.set_bad('white')
    
    im = ax.imshow(t_display, cmap=cmap_with_nan, vmin=-vmax, vmax=vmax,
                   aspect='equal', interpolation='nearest')
    
    # 网格线 (只画上三角的)
    for i in range(n_net + 1):
        ax.axhline(i - 0.5, color='white', linewidth=1.5)
        ax.axvline(i - 0.5, color='white', linewidth=1.5)
    
    # cell 数值 + 显著性 (只在上三角)
    for i in range(n_net):
        for j in range(n_net):
            if j < i:
                continue
            t_val = t_net[i, j]
            p_unc = p_net[i, j]
            p_fdr_val = p_fdr_net[i, j]
            
            txt_color = 'white' if abs(t_val) > vmax * 0.6 else 'black'
            
            # 显著性标记 (更醒目)
            if p_fdr_val < 0.05:
                stars = '**'
                fw = 'bold'
            elif p_unc < 0.05:
                stars = '*'
                fw = 'bold'
            else:
                stars = ''
                fw = 'normal'
            
            text = f'{t_val:.2f}'
            ax.text(j, i - 0.10, text, ha='center', va='center',
                    fontsize=8, color=txt_color, fontweight='normal')
            if stars:
                ax.text(j, i + 0.22, stars, ha='center', va='center',
                        fontsize=11, color=txt_color, fontweight='bold')
    
    # 网络色带 (上方+左方)
    short_names = [SHORT_NAMES[n] for n in NETWORK_ORDER]
    full_names = NETWORK_ORDER
    
    ax.set_xticks(range(n_net))
    ax.set_yticks(range(n_net))
    ax.set_xticklabels(short_names, fontsize=8)
    ax.set_yticklabels(short_names, fontsize=8)
    
    # 给 tick label 加色块
    for i, net in enumerate(NETWORK_ORDER):
        ax.get_xticklabels()[i].set_color(NETWORK_COLORS[net])
        ax.get_xticklabels()[i].set_fontweight('bold')
        ax.get_yticklabels()[i].set_color(NETWORK_COLORS[net])
        ax.get_yticklabels()[i].set_fontweight('bold')
    
    ax.tick_params(length=0, pad=4)
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    cbar.set_label('Mean t-value', fontsize=8)
    cbar.ax.tick_params(labelsize=6.5, width=0.4)
    cbar.outline.set_linewidth(0.5)
    
    # 标题
    ax.set_title(c['title'], fontsize=10, pad=12)
    
    # 图例 (* / **)
    fig.text(
        0.5, 0.02,
        '* p < 0.05 (uncorrected)   ** p < 0.05 (FDR)',
        ha='center', fontsize=7, color='dimgray',
    )
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.10)
    
    output = out_dir / f"panelB_network7x7_{c['name']}.pdf"
    fig.savefig(output, dpi=300, bbox_inches='tight')
    fig.savefig(str(output).replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    # 保存数值表 (论文 supplementary table 用)
    df_out = pd.DataFrame(t_net, index=NETWORK_ORDER, columns=NETWORK_ORDER)
    df_out.to_csv(out_dir / f"panelB_network7x7_t_{c['name']}.csv")
    df_p = pd.DataFrame(p_net, index=NETWORK_ORDER, columns=NETWORK_ORDER)
    df_p.to_csv(out_dir / f"panelB_network7x7_p_{c['name']}.csv")
    df_pfdr = pd.DataFrame(p_fdr_net, index=NETWORK_ORDER, columns=NETWORK_ORDER)
    df_pfdr.to_csv(out_dir / f"panelB_network7x7_pfdr_{c['name']}.csv")
    
    print(f"  ✓ {output.name}")
    print(f"  ✓ 数值表: panelB_network7x7_t/p/pfdr_{c['name']}.csv")
    print()

print(f"✅ Panel B 全部完成")
print(f"输出位置: {VIZ_DIR}/figure_*/panelB_network7x7_*.pdf")
print(f"\n💡 这张图展示哪些网络对之间有变化:")
print(f"   红色 = group A > group B (FC 增加)")
print(f"   蓝色 = group A < group B (FC 减少)")
print(f"   * = uncorrected p<0.05, ** = FDR-corrected p<0.05")
