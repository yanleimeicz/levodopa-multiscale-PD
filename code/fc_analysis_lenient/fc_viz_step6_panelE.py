"""
FC 网络可视化 - 步骤 6: Panel E
=============================================================
临床相关性散点图 (Nat Med 主图灵魂)
  - 对每个 PD 患者计算: ΔFC (PD-OFF - PD-ON) for 关键网络对
  - X 轴: UPDRS-III 改善率 / 子分量改善率
  - Y 轴: ΔFC (Fisher Z 转换后)
  - 拟合直线 + 95% CI
  - Pearson r + p 值

关键网络对 (基于 Panel B 的显著结果):
  E1: DA-VA  (t=+2.58, * 显著)
  E2: VA-DM  (t=-2.34, * 显著)
  
此外还画与 5 个症状子分量的相关 (网格图)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats
from pathlib import Path

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

VIZ_DIR     = WORKDIR / "fc_visualization"
SHARED_DIR  = VIZ_DIR / "shared"
FC_MATRICES = WORKDIR / "fc_analysis_lenient" / "fc_matrices"

plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 8,
    'axes.linewidth': 0.6,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

# ===== 加载元数据 =====
roi_meta = pd.read_csv(SHARED_DIR / "roi_metadata.csv").sort_values('roi_id').reset_index(drop=True)
network_colors = pd.read_csv(SHARED_DIR / "network_colors.csv")
NETWORK_ORDER = network_colors.sort_values('order')['network'].tolist()
NETWORK_COLORS = dict(zip(network_colors['network'], network_colors['color']))

roi_networks = roi_meta['network'].values

# ===== 加载临床数据 (宽表, 含每个症状的改善率) =====
WIDE = WORKDIR / "Clinical data" / "master_clinical_wide.csv"
master_wide = pd.read_csv(WIDE)
master_clean_long = pd.read_csv(WORKDIR / "Clinical data" / "master_clinical_imaging.csv")

print(f"✓ 加载宽表 {len(master_wide)} 例患者")

# ===== 计算每个 PD 患者的 ΔFC (OFF - ON, 网络对水平) =====
def compute_subject_network_fc(fc_mat):
    """单个被试的 7×7 网络间均值 FC"""
    n_net = len(NETWORK_ORDER)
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

print(f"\n📊 计算每个 PD 患者的 ΔFC (网络对水平)...")

# PD-OFF / PD-ON 数据
pd_off = master_clean_long[(master_clean_long['group']=='PD') & (master_clean_long['session']=='OFF')]
pd_on  = master_clean_long[(master_clean_long['group']=='PD') & (master_clean_long['session']=='ON')]

# 配对患者
pair_ids = sorted(set(pd_off['pair_id']) & set(pd_on['pair_id']))
print(f"   配对患者: {len(pair_ids)} 对")

records = []
for pid in pair_ids:
    bid_off = pd_off[pd_off['pair_id'] == pid].iloc[0]['bids_id']
    bid_on  = pd_on[pd_on['pair_id'] == pid].iloc[0]['bids_id']
    
    fc_off_file = FC_MATRICES / f"{bid_off}_fc.npy"
    fc_on_file  = FC_MATRICES / f"{bid_on}_fc.npy"
    
    if not (fc_off_file.exists() and fc_on_file.exists()):
        continue
    
    fc_off = np.load(fc_off_file)
    fc_on  = np.load(fc_on_file)
    
    net_off = compute_subject_network_fc(fc_off)
    net_on  = compute_subject_network_fc(fc_on)
    delta   = net_off - net_on  # 与组水平 t 检验同向
    
    records.append({
        'pair_id': pid,
        'bids_off': bid_off,
        'bids_on': bid_on,
        'delta_DA_VA': delta[NETWORK_ORDER.index('DorsAttn'),    NETWORK_ORDER.index('SalVentAttn')],
        'delta_VA_DM': delta[NETWORK_ORDER.index('SalVentAttn'), NETWORK_ORDER.index('Default')],
        'delta_DA_DM': delta[NETWORK_ORDER.index('DorsAttn'),    NETWORK_ORDER.index('Default')],
        'delta_FP_DM': delta[NETWORK_ORDER.index('Cont'),        NETWORK_ORDER.index('Default')],
        'delta_SM_DM': delta[NETWORK_ORDER.index('SomMot'),      NETWORK_ORDER.index('Default')],
    })

df_fc = pd.DataFrame(records)
print(f"   有效 ΔFC: {len(df_fc)} 例")

# 合并临床数据
df = df_fc.merge(master_wide, on='pair_id', how='left')
print(f"   合并临床数据后: {len(df)} 例")

# ===== 散点图绘制函数 =====
def scatter_with_fit(ax, x, y, xlabel, ylabel, color='#2166AC', annotate_n=True):
    """
    单个散点图: 点 + 拟合线 + 95% CI + 统计标注
    """
    # 去除 NaN
    mask = ~(np.isnan(x) | np.isnan(y))
    x = np.array(x)[mask]
    y = np.array(y)[mask]
    n = len(x)
    
    if n < 5:
        ax.text(0.5, 0.5, f'n={n}\nInsufficient data',
                transform=ax.transAxes, ha='center', va='center',
                fontsize=10, color='gray')
        return None, None
    
    # 散点
    ax.scatter(x, y, s=28, color=color, alpha=0.65,
               edgecolor='black', linewidth=0.4, zorder=3)
    
    # 线性拟合
    slope, intercept, r, p, se = stats.linregress(x, y)
    
    # 拟合线 + 95% CI
    x_line = np.linspace(x.min(), x.max(), 100)
    y_line = slope * x_line + intercept
    
    # 95% CI (delta method 近似)
    n_pts = len(x)
    x_mean = x.mean()
    se_pred = se * np.sqrt(1/n_pts + (x_line - x_mean)**2 / np.sum((x - x_mean)**2))
    y_upper = y_line + 1.96 * se_pred
    y_lower = y_line - 1.96 * se_pred
    
    line_color = '#B2182B' if r > 0 else '#2166AC'
    ax.plot(x_line, y_line, color=line_color, linewidth=1.5, zorder=2)
    ax.fill_between(x_line, y_lower, y_upper, color=line_color,
                    alpha=0.15, zorder=1, edgecolor='none')
    
    # 标注 r, p, n
    p_str = f'p = {p:.3f}' if p >= 0.001 else f'p < 0.001'
    sig_marker = '*' if p < 0.05 else ''
    if p < 0.01: sig_marker = '**'
    if p < 0.001: sig_marker = '***'
    
    annotation = f'r = {r:.3f}{sig_marker}\n{p_str}'
    if annotate_n:
        annotation += f'\nn = {n}'
    
    ax.text(
        0.04, 0.96, annotation,
        transform=ax.transAxes, va='top', ha='left',
        fontsize=8, fontweight='normal',
        bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                  edgecolor='lightgray', linewidth=0.3, alpha=0.92),
    )
    
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=7, width=0.5, length=2.5)
    
    # 美化边框
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(0.6)
    ax.spines['bottom'].set_linewidth(0.6)
    
    return r, p


# ===== Panel E1: 总分改善率 vs 关键 ΔFC =====
print(f"\n{'='*60}")
print("Panel E1: UPDRS-III 总改善率 vs 网络对 ΔFC")
print(f"{'='*60}\n")

out_dir = VIZ_DIR / "figure_PDOFF_vs_PDON"

# 主图: 2 个核心网络对 (DA-VA, VA-DM)
fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))

if 'UPDRS_III_improvement_rate' in df.columns:
    x_total = df['UPDRS_III_improvement_rate'].values
    
    # E1a: DA-VA
    print("E1a: DA-VA ΔFC vs UPDRS 总改善率")
    r1, p1 = scatter_with_fit(
        axes[0], x_total, df['delta_DA_VA'].values,
        'UPDRS-III improvement rate (%)',
        'ΔFC: DorsAttn ↔ SalVentAttn\n(PD-OFF − PD-ON)',
        color='#1D9E75',
    )
    axes[0].set_title('Inter-attention coupling', fontsize=10, pad=8)
    
    # E1b: VA-DM
    print("E1b: VA-DM ΔFC vs UPDRS 总改善率")
    r2, p2 = scatter_with_fit(
        axes[1], x_total, df['delta_VA_DM'].values,
        'UPDRS-III improvement rate (%)',
        'ΔFC: SalVentAttn ↔ Default\n(PD-OFF − PD-ON)',
        color='#C43AFA',
    )
    axes[1].set_title('Attention-default antagonism', fontsize=10, pad=8)
    
    plt.tight_layout()
    output = out_dir / "panelE1_corr_main.pdf"
    fig.savefig(output, dpi=300, bbox_inches='tight')
    fig.savefig(str(output).replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✓ {output.name}")
else:
    print("⚠ 临床数据缺少 UPDRS_III_improvement_rate")
    plt.close()


# ===== Panel E2: 5 个网络对 × 5 个症状 子分量 (full grid) =====
print(f"\n{'='*60}")
print("Panel E2: 5 网络对 × 5 症状 子分量 (相关矩阵)")
print(f"{'='*60}\n")

network_pairs = [
    ('delta_DA_VA', 'DA ↔ VA',  '#1D9E75'),
    ('delta_VA_DM', 'VA ↔ DM',  '#C43AFA'),
    ('delta_DA_DM', 'DA ↔ DM',  '#00760E'),
    ('delta_FP_DM', 'FP ↔ DM',  '#E69422'),
    ('delta_SM_DM', 'SM ↔ DM',  '#4682B4'),
]

symptoms = [
    ('UPDRS_III_improvement_rate', 'UPDRS-III'),
    ('tremor_improvement_rate',    'Tremor'),
    ('rigidity_improvement_rate',  'Rigidity'),
    ('bradykinesia_improvement_rate', 'Bradykinesia'),
    ('axial_improvement_rate',     'Axial'),
]

# 检查列存在
sym_avail = [s for s in symptoms if s[0] in df.columns]
print(f"   可用症状: {[s[1] for s in sym_avail]}")

n_pairs = len(network_pairs)
n_syms = len(sym_avail)

if n_syms > 0:
    # 计算相关矩阵
    r_mat = np.zeros((n_pairs, n_syms))
    p_mat = np.ones((n_pairs, n_syms))
    n_mat = np.zeros((n_pairs, n_syms), dtype=int)
    
    for i, (col_fc, label_fc, _) in enumerate(network_pairs):
        for j, (col_sym, label_sym) in enumerate(sym_avail):
            x = df[col_sym].values
            y = df[col_fc].values
            mask = ~(np.isnan(x) | np.isnan(y))
            x = x[mask]; y = y[mask]
            if len(x) < 5:
                continue
            r, p = stats.pearsonr(x, y)
            r_mat[i, j] = r
            p_mat[i, j] = p
            n_mat[i, j] = len(x)
    
    # 画相关热图
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    
    vmax = max(np.abs(r_mat).max(), 0.3)
    im = ax.imshow(r_mat, cmap='RdBu_r', vmin=-vmax, vmax=vmax,
                   aspect='auto', interpolation='nearest')
    
    # 数值 + 显著性
    for i in range(n_pairs):
        for j in range(n_syms):
            r = r_mat[i, j]
            p = p_mat[i, j]
            
            txt_color = 'white' if abs(r) > vmax * 0.55 else 'black'
            
            if p < 0.001:
                marker = '***'
            elif p < 0.01:
                marker = '**'
            elif p < 0.05:
                marker = '*'
            else:
                marker = ''
            
            ax.text(j, i - 0.10, f'{r:.2f}', ha='center', va='center',
                    fontsize=8, color=txt_color)
            if marker:
                ax.text(j, i + 0.22, marker, ha='center', va='center',
                        fontsize=10, color=txt_color, fontweight='bold')
    
    ax.set_xticks(range(n_syms))
    ax.set_xticklabels([s[1] for s in sym_avail], fontsize=8)
    ax.set_yticks(range(n_pairs))
    ax.set_yticklabels([p[1] for p in network_pairs], fontsize=8)
    
    # 给 y tick 着色
    for i, (_, _, color) in enumerate(network_pairs):
        ax.get_yticklabels()[i].set_color(color)
        ax.get_yticklabels()[i].set_fontweight('bold')
    
    ax.tick_params(length=0, pad=4)
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label('Pearson r', fontsize=8)
    cbar.ax.tick_params(labelsize=7, width=0.4)
    cbar.outline.set_linewidth(0.5)
    
    ax.set_title('FC change vs symptom improvement\n(PD-OFF − PD-ON)',
                 fontsize=10, pad=10)
    
    fig.text(0.5, -0.02, '* p<0.05  ** p<0.01  *** p<0.001',
             ha='center', fontsize=7, color='dimgray')
    
    plt.tight_layout()
    output = out_dir / "panelE2_corr_grid.pdf"
    fig.savefig(output, dpi=300, bbox_inches='tight')
    fig.savefig(str(output).replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✓ {output.name}")

# ===== 保存数值表 =====
df_export_cols = ['pair_id', 'bids_off', 'bids_on'] + \
                  [p[0] for p in network_pairs] + \
                  [s[0] for s in symptoms if s[0] in df.columns]
df_export = df[[c for c in df_export_cols if c in df.columns]]
df_export.to_csv(out_dir / "panelE_data.csv", index=False)
print(f"\n✓ 数值表: panelE_data.csv ({len(df_export)} 例)")

print(f"\n✅ Panel E 全部完成")
print(f"\n💡 主图 panelE1 是论文 Figure 3 的灵魂:")
print(f"   显示脑网络改变与临床症状改善的相关")
print(f"   如果 r 显著, 这是文章最有冲击力的发现")
