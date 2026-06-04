"""
Figure 7 (Brain/Nature Med 期刊风格): 5 张独立大图
=============================================================
设计原则:
  - 每张独立 8-10 inch, 高 dpi
  - 简约配色, 大字体, 留白多
  - 减少视觉杂讯
  - 关键发现突出标注
  
输出:
  Figure7a_brainmaps.pdf          三个脑图分布
  Figure7b_gene_volcano.pdf       基因相关火山图
  Figure7c_mitochondrial.pdf      线粒体富集详细 (核心金牌)
  Figure7d_enrichment_heatmap.pdf 跨 list 富集热图
  Figure7e_PD_GWAS.pdf            PD GWAS overlap
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from pathlib import Path

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

OUTPUT_DIR = WORKDIR / "ahba_results"
ENRICH_DIR = OUTPUT_DIR / "enrichment"
FIG_DIR = OUTPUT_DIR / "figures_v2"
FIG_DIR.mkdir(exist_ok=True)

# Brain/Nature Med 字体配置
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
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
})


# ===== 加载数据 =====
print("\n📂 加载数据...")
brainmap_B = np.load(OUTPUT_DIR / "brainmap_B_dfc_degree.npy")
brainmap_C = np.load(OUTPUT_DIR / "brainmap_C_nbs_degree.npy")
brainmap_E = np.load(OUTPUT_DIR / "brainmap_E_behavior.npy")

# 基因相关结果
gene_corr = {}
for letter in ['B', 'C', 'E']:
    gene_corr[letter] = pd.read_csv(OUTPUT_DIR / f"gene_correlations_{letter}.csv")

# 富集文件
enrich_files = {}
for letter in ['B', 'C', 'E']:
    for sign in ['pos', 'neg']:
        for lib in ['GO_BP', 'GO_MF', 'GO_CC', 'KEGG']:
            f = ENRICH_DIR / f"enrich_{letter}_{sign}_{lib}.csv"
            if f.exists():
                enrich_files[f"{letter}_{sign}_{lib}"] = pd.read_csv(f)

overlap_summary = pd.read_csv(ENRICH_DIR / "PD_GWAS_overlap_summary.csv")


# =============================================================
# Figure 7a: 三个脑图分布 (violin + scatter)
# =============================================================
print("\n📐 Figure 7a: 三个脑图分布...")

fig, axes = plt.subplots(1, 3, figsize=(13, 5), facecolor='white')

PHENO_COLORS = {
    'B': '#2E5C8A',  # 深蓝
    'C': '#D67B2C',  # 橙
    'E': '#A6243A',  # 深红
}

PHENO_LABELS = {
    'B': 'ΔFC degree\n(levodopa effect)',
    'C': 'NBS subnetwork\nnode degree',
    'E': 'Brain–behavior\ncoupling',
}

for i, (key, bmap) in enumerate([('B', brainmap_B), ('C', brainmap_C), ('E', brainmap_E)]):
    ax = axes[i]
    color = PHENO_COLORS[key]
    
    # 半透明散点 (左右半球分开)
    lh_vals = bmap[:200]
    rh_vals = bmap[200:]
    
    np.random.seed(42)
    jitter_l = np.random.normal(0, 0.08, 200)
    jitter_r = np.random.normal(0, 0.08, 200)
    
    ax.scatter(jitter_l + 0, lh_vals, s=22, color=color, alpha=0.5,
        edgecolor='white', linewidth=0.3, label='LH')
    ax.scatter(jitter_r + 1, rh_vals, s=22, color=color, alpha=0.5,
        edgecolor='white', linewidth=0.3, label='RH')
    
    # Box overlay
    bp = ax.boxplot([lh_vals, rh_vals], positions=[0, 1], widths=0.4,
        patch_artist=True, showfliers=False,
        boxprops=dict(facecolor='white', edgecolor=color, linewidth=1.5),
        medianprops=dict(color=color, linewidth=2),
        whiskerprops=dict(color=color, linewidth=1.0),
        capprops=dict(color=color, linewidth=1.0),
        zorder=10)
    
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Left', 'Right'], fontsize=11)
    ax.set_ylabel(PHENO_LABELS[key], fontsize=11)
    ax.set_title(f'({"abc"[i]})', fontsize=14, fontweight='bold',
        loc='left', x=-0.15, y=1.02)
    ax.set_xlim(-0.6, 1.6)
    ax.grid(axis='y', linestyle=':', linewidth=0.4, alpha=0.4)
    ax.set_axisbelow(True)

plt.tight_layout()
output = FIG_DIR / "Figure7a_brainmaps.pdf"
fig.savefig(output, dpi=300, facecolor='white')
fig.savefig(str(output).replace('.pdf', '.png'), dpi=300, facecolor='white')
plt.close(fig)
print(f"   ✓ {output}")


# =============================================================
# Figure 7b: 基因相关火山图 (volcano-style)
# =============================================================
print("\n📐 Figure 7b: 基因相关火山图 (E map, 核心金牌)...")

fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), facecolor='white')

# 三个脑图各画一个 volcano
for ax_idx, key in enumerate(['B', 'C', 'E']):
    ax = axes[ax_idx]
    df = gene_corr[key]
    r = df['r_spearman'].values
    p = df['p_spin'].values
    
    neg_log_p = -np.log10(np.maximum(p, 1e-5))
    
    # 分类
    sig_pos = (p < 0.05) & (r > 0)
    sig_neg = (p < 0.05) & (r < 0)
    not_sig = ~(sig_pos | sig_neg)
    
    # 不显著的灰色
    ax.scatter(r[not_sig], neg_log_p[not_sig], s=3, color='#CCCCCC',
        alpha=0.4, edgecolor='none')
    
    # 显著的彩色
    color_pos = '#2E5C8A' if key == 'B' else ('#D67B2C' if key == 'C' else '#5AAE61')
    color_neg = '#A6243A' if key == 'E' else ('#1f4e79' if key == 'B' else '#a86511')
    
    ax.scatter(r[sig_pos], neg_log_p[sig_pos], s=8, color=color_pos,
        alpha=0.7, edgecolor='none', label=f'r > 0 (n={sig_pos.sum()})')
    ax.scatter(r[sig_neg], neg_log_p[sig_neg], s=8, color=color_neg,
        alpha=0.7, edgecolor='none', label=f'r < 0 (n={sig_neg.sum()})')
    
    # 阈值线
    ax.axhline(-np.log10(0.05), color='black', linewidth=0.5,
        linestyle='--', alpha=0.4)
    ax.axvline(0, color='black', linewidth=0.5, alpha=0.4)
    
    # 标注 top 5 genes (按 |r|)
    df_sig = df[p < 0.05].copy()
    df_sig['neg_log_p'] = -np.log10(np.maximum(df_sig['p_spin'], 1e-5))
    df_sig['abs_r'] = df_sig['r_spearman'].abs()
    top_genes = df_sig.nlargest(5, 'abs_r')
    
    for _, row in top_genes.iterrows():
        # 跳过 LINC (long non-coding, 名字长不美观)
        if 'LINC' in row['gene_symbol']: continue
        ax.annotate(row['gene_symbol'],
            xy=(row['r_spearman'], -np.log10(max(row['p_spin'], 1e-5))),
            xytext=(5, 5), textcoords='offset points',
            fontsize=9, fontweight='bold', color='black',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                edgecolor='gray', linewidth=0.3, alpha=0.85))
    
    pheno = PHENO_LABELS[key].replace('\n', ' ')
    ax.set_xlabel(f"Spearman r ({pheno})", fontsize=11)
    ax.set_ylabel('-log$_{10}$(spin p)', fontsize=11)
    ax.set_title(f'({"abc"[ax_idx]}) Map {key}',
        fontsize=13, fontweight='bold', loc='left', x=-0.1)
    
    ax.legend(loc='upper left', fontsize=9, frameon=False)
    
    ax.set_xlim(-0.45, 0.45)
    ax.set_ylim(-0.1, neg_log_p.max() * 1.1)

plt.tight_layout()
output = FIG_DIR / "Figure7b_gene_volcano.pdf"
fig.savefig(output, dpi=300, facecolor='white')
fig.savefig(str(output).replace('.pdf', '.png'), dpi=300, facecolor='white')
plt.close(fig)
print(f"   ✓ {output}")


# =============================================================
# Figure 7c: E_neg 线粒体富集 - 核心金牌图
# =============================================================
print("\n📐 Figure 7c: 线粒体富集 (核心金牌)...")

# 收集 E_neg 跨 4 个库的所有显著 terms
e_neg_terms = []
for lib in ['GO_BP', 'GO_MF', 'GO_CC', 'KEGG']:
    key = f"E_neg_{lib}"
    if key in enrich_files:
        df = enrich_files[key]
        sig = df[df['Adjusted P-value'] < 0.05]
        for _, row in sig.iterrows():
            try:
                ov_num, ov_den = row['Overlap'].split('/')
                ov_num, ov_den = int(ov_num), int(ov_den)
            except:
                ov_num, ov_den = 0, 1
            
            e_neg_terms.append({
                'lib': lib.replace('GO_', 'GO '),
                'term': row['Term'].split(' (')[0][:55],  # 去掉 GO ID
                'adj_p': row['Adjusted P-value'],
                'neg_log_p': -np.log10(max(row['Adjusted P-value'], 1e-30)),
                'overlap_num': ov_num,
                'overlap_den': ov_den,
                'overlap_ratio': ov_num / ov_den if ov_den > 0 else 0,
            })

df_e_neg = pd.DataFrame(e_neg_terms).sort_values('neg_log_p', ascending=True).tail(15)

# 颜色: 4 库分配
LIB_COLORS = {
    'GO BP':  '#2E5C8A',
    'GO CC':  '#A6243A',
    'GO MF':  '#5AAE61',
    'KEGG':   '#D67B2C',
}

fig, ax = plt.subplots(1, 1, figsize=(10, 8), facecolor='white')

y_pos = np.arange(len(df_e_neg))

# Lollipop style: 线 + 圆点 (Nature Med style)
for i, (_, row) in enumerate(df_e_neg.iterrows()):
    color = LIB_COLORS[row['lib']]
    # 横线
    ax.plot([0, row['neg_log_p']], [i, i], color=color,
        linewidth=2.5, alpha=0.6, zorder=2)
    # 圆点 (大小 ~ overlap ratio)
    size = 80 + row['overlap_ratio'] * 1500
    ax.scatter(row['neg_log_p'], i, s=size, color=color,
        alpha=0.85, edgecolor='white', linewidth=1.5, zorder=5)
    # overlap 数字
    ax.text(row['neg_log_p'] + 0.8, i,
        f"{row['overlap_num']}/{row['overlap_den']}",
        va='center', fontsize=9, color='#555555', zorder=6)

ax.set_yticks(y_pos)
ax.set_yticklabels(df_e_neg['term'].values, fontsize=10.5)

# 高亮线粒体相关 (粗体红色)
for i, (_, row) in enumerate(df_e_neg.iterrows()):
    term_lower = row['term'].lower()
    if 'mitochondri' in term_lower or 'respiratory' in term_lower or \
       'oxidative phosphorylation' in term_lower or 'nadh' in term_lower or \
       'cytochrome' in term_lower or 'oxidoreduction' in term_lower or \
       'cellular respiration' in term_lower or 'atp synthesis' in term_lower or \
       'aerobic' in term_lower:
        ax.get_yticklabels()[i].set_fontweight('bold')
        ax.get_yticklabels()[i].set_color('#A6243A')

ax.axvline(-np.log10(0.05), color='black', linewidth=0.6,
    linestyle='--', alpha=0.5, label='adj. p = 0.05')

ax.set_xlabel('$-\\log_{10}$(adjusted p)', fontsize=12)
ax.set_title('Map E (Brain–behavior coupling): genes upregulated in low-coupling regions',
    fontsize=12, fontweight='bold', loc='left', pad=10)

# 图例
handles = [Line2D([0], [0], marker='o', color='w',
    markerfacecolor=c, markersize=10, label=l, alpha=0.85)
    for l, c in LIB_COLORS.items()
    if l in df_e_neg['lib'].values]
handles.append(Line2D([0], [0], color='black', linestyle='--',
    linewidth=0.6, alpha=0.5, label='adj. p = 0.05'))
ax.legend(handles=handles, loc='lower right', frameon=True,
    framealpha=0.95, fontsize=10, edgecolor='gray')

ax.set_xlim(0, df_e_neg['neg_log_p'].max() * 1.2)
ax.grid(axis='x', linestyle=':', linewidth=0.4, alpha=0.4)
ax.set_axisbelow(True)

plt.tight_layout()
output = FIG_DIR / "Figure7c_mitochondrial.pdf"
fig.savefig(output, dpi=300, facecolor='white')
fig.savefig(str(output).replace('.pdf', '.png'), dpi=300, facecolor='white')
plt.close(fig)
print(f"   ✓ {output}")


# =============================================================
# Figure 7d: 跨 6 list 富集 heatmap (Brain 顶刊风格)
# =============================================================
print("\n📐 Figure 7d: 跨 list 富集 heatmap...")

# 收集所有跨 list 的显著 terms, 形成 matrix
all_terms_set = set()
list_term_p = {}  # {list_name: {term: -log10(adj_p)}}

list_order = ['B_pos', 'B_neg', 'C_pos', 'C_neg', 'E_pos', 'E_neg']

for lname in list_order:
    list_term_p[lname] = {}
    for lib in ['GO_BP', 'GO_MF', 'GO_CC', 'KEGG']:
        key = f"{lname}_{lib}"
        if key in enrich_files:
            df = enrich_files[key]
            sig = df[df['Adjusted P-value'] < 0.05]
            for _, row in sig.iterrows():
                term = row['Term'].split(' (')[0][:55]
                list_term_p[lname][term] = -np.log10(
                    max(row['Adjusted P-value'], 1e-30))
                all_terms_set.add(term)

# 选每个 list 各选 top 3-5, 合并去重
selected_terms = set()
for lname in list_order:
    sorted_terms = sorted(list_term_p[lname].items(),
        key=lambda x: x[1], reverse=True)[:5]
    for t, _ in sorted_terms:
        selected_terms.add(t)

# 排序 (按总 -log10 排序, 强信号在上)
term_scores = {}
for t in selected_terms:
    term_scores[t] = sum(list_term_p[l].get(t, 0) for l in list_order)
sorted_selected = sorted(term_scores.items(), key=lambda x: x[1], reverse=False)
selected_terms_ordered = [t for t, _ in sorted_selected]

# 构建 matrix
n_terms = len(selected_terms_ordered)
mat = np.zeros((n_terms, len(list_order)))
for i, term in enumerate(selected_terms_ordered):
    for j, lname in enumerate(list_order):
        mat[i, j] = list_term_p[lname].get(term, 0)

# 画 heatmap
fig, ax = plt.subplots(1, 1, figsize=(10, max(7, n_terms * 0.35)), facecolor='white')

# 用顺序 colormap (蓝→白→红 不合适, 因为只有正值)
# 用 viridis 或 YlOrRd (单方向递增)
cmap = LinearSegmentedColormap.from_list(
    'enrich',
    ['#F5F5F5', '#FDE0DD', '#F9A26C', '#E55934', '#A6243A'],
)
norm = Normalize(vmin=0, vmax=max(mat.max(), 5))

# 数值为 0 的 cell 显示淡灰色
masked = np.ma.masked_where(mat == 0, mat)

im = ax.imshow(masked, cmap=cmap, norm=norm, aspect='auto',
    interpolation='none')

# 数字在 cell 里 (显著的)
for i in range(n_terms):
    for j in range(len(list_order)):
        v = mat[i, j]
        if v > 0:
            text_color = 'white' if v > mat.max() * 0.55 else 'black'
            ax.text(j, i, f'{v:.1f}', ha='center', va='center',
                fontsize=9, color=text_color, fontweight='bold')

# Axes
ax.set_xticks(range(len(list_order)))
ax.set_xticklabels(list_order, fontsize=11, rotation=0)
ax.set_yticks(range(n_terms))
ax.set_yticklabels(selected_terms_ordered, fontsize=10)

# 高亮线粒体相关 row
for i, term in enumerate(selected_terms_ordered):
    if 'mitochondri' in term.lower() or 'oxidative' in term.lower() or \
       'respiratory' in term.lower() or 'nadh' in term.lower() or \
       'cellular respiration' in term.lower() or 'atp synthesis' in term.lower():
        ax.get_yticklabels()[i].set_fontweight('bold')

# Cell 网格
ax.set_xticks(np.arange(-.5, len(list_order), 1), minor=True)
ax.set_yticks(np.arange(-.5, n_terms, 1), minor=True)
ax.grid(which="minor", color="white", linestyle='-', linewidth=2)
ax.tick_params(which="minor", bottom=False, left=False)

# Colorbar
cbar = plt.colorbar(im, ax=ax, fraction=0.025, pad=0.02,
    label='$-\\log_{10}$(adjusted p)')
cbar.ax.tick_params(labelsize=10)
cbar.ax.set_ylabel('$-\\log_{10}$(adjusted p)', fontsize=11)

ax.set_title('Enriched GO/KEGG terms across gene lists',
    fontsize=12, fontweight='bold', loc='left', pad=10)

# 把上下边框去掉
for spine in ax.spines.values():
    spine.set_visible(False)

plt.tight_layout()
output = FIG_DIR / "Figure7d_enrichment_heatmap.pdf"
fig.savefig(output, dpi=300, facecolor='white')
fig.savefig(str(output).replace('.pdf', '.png'), dpi=300, facecolor='white')
plt.close(fig)
print(f"   ✓ {output}")


# =============================================================
# Figure 7e: PD GWAS overlap
# =============================================================
print("\n📐 Figure 7e: PD GWAS overlap...")

fig, ax = plt.subplots(1, 1, figsize=(10, 6), facecolor='white')

# 准备数据
list_order_e = ['B_pos', 'B_neg', 'C_pos', 'C_neg', 'E_pos', 'E_neg']
observed = []
expected = []
folds = []
for lname in list_order_e:
    row = overlap_summary[overlap_summary['gene_list'] == lname]
    if len(row) > 0:
        observed.append(row.iloc[0]['overlap'])
        n_sig = row.iloc[0]['n_sig_genes']
        N_pd = row.iloc[0]['n_pd_genes_in_pool']
        expected.append(N_pd / 15632 * n_sig)
        folds.append(row.iloc[0]['fold_enrichment'])

x = np.arange(len(list_order_e))
bar_width = 0.38

# 颜色: 与脑图 phenotype 对应
list_colors = {
    'B_pos': '#2E5C8A', 'B_neg': '#5A8FBA',
    'C_pos': '#D67B2C', 'C_neg': '#E5A968',
    'E_pos': '#5AAE61', 'E_neg': '#A6243A',
}

# Observed bar
for i, lname in enumerate(list_order_e):
    ax.bar(x[i] - bar_width/2, observed[i], bar_width,
        color=list_colors[lname], alpha=0.85,
        edgecolor='black', linewidth=0.6,
        zorder=3,
        label=lname if i == 0 else None)

# Expected bar (淡灰色)
ax.bar(x + bar_width/2, expected, bar_width,
    color='lightgray', alpha=0.8, edgecolor='black', linewidth=0.5,
    zorder=3,
    label='Expected (random)')

# Fold enrichment 标注 + 显著性
for i, (lname, fold, obs) in enumerate(zip(list_order_e, folds, observed)):
    row = overlap_summary[overlap_summary['gene_list'] == lname]
    pval = row.iloc[0]['p_value'] if len(row) > 0 else 1.0
    sig_mark = ('***' if pval < 0.001 else '**' if pval < 0.01 else
                '*' if pval < 0.05 else '')
    
    txt = f'{fold:.2f}$\\times$'
    color_txt = '#A6243A' if sig_mark else '#666666'
    weight_txt = 'bold' if sig_mark else 'normal'
    
    ax.text(i, max(obs, expected[i]) + 1.2, txt + sig_mark,
        ha='center', fontsize=10.5,
        color=color_txt, fontweight=weight_txt)

ax.set_xticks(x)
ax.set_xticklabels(list_order_e, fontsize=11)
ax.set_ylabel('Number of overlapping PD risk genes', fontsize=12)
ax.set_xlabel('Gene list', fontsize=12)
ax.set_title('Overlap with PD GWAS risk genes (Nalls et al. 2019)',
    fontsize=12, fontweight='bold', loc='left', pad=10)

# 自定义图例
custom_handles = [
    mpatches.Patch(facecolor='#5A8FBA', alpha=0.85,
        edgecolor='black', linewidth=0.4, label='Observed overlap'),
    mpatches.Patch(facecolor='lightgray', alpha=0.8,
        edgecolor='black', linewidth=0.4, label='Expected (random)'),
]
ax.legend(handles=custom_handles, loc='upper right', frameon=False,
    fontsize=10)

ax.grid(axis='y', linestyle=':', linewidth=0.4, alpha=0.4)
ax.set_axisbelow(True)

# 在 B_pos 上方标注关键 PD 基因
b_pos_row = overlap_summary[overlap_summary['gene_list'] == 'B_pos']
if len(b_pos_row) > 0:
    overlap_genes = b_pos_row.iloc[0]['overlap_genes']
    key_pd_genes = ['LRRK2', 'VPS13C', 'GPNMB', 'SETD1A',
                    'NOTCH4', 'STX1B', 'PDE4D']
    found = [g for g in key_pd_genes if g in str(overlap_genes)]
    if found:
        text = "Includes: " + ", ".join(found[:5])
        ax.text(0 - bar_width/2, observed[0] + 4.5, text,
            fontsize=9, color='#2E5C8A', fontweight='bold',
            ha='left',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                edgecolor='#2E5C8A', linewidth=0.6, alpha=0.95))

# y 范围留出空间标注
ax.set_ylim(0, max(observed) * 1.3)

plt.tight_layout()
output = FIG_DIR / "Figure7e_PD_GWAS.pdf"
fig.savefig(output, dpi=300, facecolor='white')
fig.savefig(str(output).replace('.pdf', '.png'), dpi=300, facecolor='white')
plt.close(fig)
print(f"   ✓ {output}")


# =============================================================
print(f"\n{'='*70}")
print("✅ 5 张独立大图完成")
print(f"{'='*70}\n")
print(f"📂 输出目录: {FIG_DIR}\n")
print("  Figure7a_brainmaps.pdf           三脑图分布")
print("  Figure7b_gene_volcano.pdf        基因相关火山图")
print("  Figure7c_mitochondrial.pdf       线粒体富集 (核心)")
print("  Figure7d_enrichment_heatmap.pdf  跨 list 富集 heatmap")
print("  Figure7e_PD_GWAS.pdf             PD GWAS overlap")
