"""
Figure 7c/d/e v3: 与参考火山图风格统一
=============================================================
统一配色:
  COLOR_UP   = #E76F51  (温暖橙红)
  COLOR_DOWN = #4A90B8  (钢蓝)
  COLOR_NS   = #BDBDBD  (浅灰)

统一字体: Arial, 大字号, 简洁留白

7c: 线粒体富集 lollipop (核心金牌)
7d: 跨 list 富集 heatmap (用同样的橙红梯度)
7e: PD GWAS overlap (橙红 + 钢蓝)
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

# 统一配色 (与火山图一致)
COLOR_UP = '#E76F51'
COLOR_DOWN = '#4A90B8'
COLOR_NS = '#BDBDBD'

# 4 个 GO/KEGG 库颜色 (柔和现代)
LIB_COLORS = {
    'GO_BP': '#5B8CB8',  # 蓝灰
    'GO_CC': '#E76F51',  # 橙红 (匹配 Up)
    'GO_MF': '#79A88C',  # 灰绿
    'KEGG':  '#D89A4D',  # 暖金
}

LIB_NAMES = {
    'GO_BP': 'GO Biological Process',
    'GO_CC': 'GO Cellular Component',
    'GO_MF': 'GO Molecular Function',
    'KEGG':  'KEGG Pathway',
}

# 加载数据
enrich_files = {}
for letter in ['B', 'C', 'E']:
    for sign in ['pos', 'neg']:
        for lib in ['GO_BP', 'GO_MF', 'GO_CC', 'KEGG']:
            f = ENRICH_DIR / f"enrich_{letter}_{sign}_{lib}.csv"
            if f.exists():
                enrich_files[f"{letter}_{sign}_{lib}"] = pd.read_csv(f)

overlap_summary = pd.read_csv(ENRICH_DIR / "PD_GWAS_overlap_summary.csv")


# =============================================================
# Figure 7c v3: 线粒体富集 lollipop (核心金牌)
# =============================================================
print("\n📐 Figure 7c v3: 线粒体富集 lollipop...")

# 收集 E_neg 所有 sig terms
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
                'lib': lib,
                'lib_short': lib.replace('GO_', 'GO '),
                'term': row['Term'].split(' (')[0][:55],
                'adj_p': row['Adjusted P-value'],
                'neg_log_p': -np.log10(max(row['Adjusted P-value'], 1e-30)),
                'overlap_num': ov_num,
                'overlap_den': ov_den,
                'overlap_ratio': ov_num / ov_den if ov_den > 0 else 0,
                'overlap_str': f'{ov_num}/{ov_den}',
            })

df_e_neg = pd.DataFrame(e_neg_terms).sort_values('neg_log_p', ascending=True).tail(15)

fig, ax = plt.subplots(1, 1, figsize=(11, 8), facecolor='white')

# Lollipop: 横线 + 大圆点
for i, (_, row) in enumerate(df_e_neg.iterrows()):
    color = LIB_COLORS[row['lib']]
    # 横线
    ax.plot([0, row['neg_log_p']], [i, i],
        color=color, linewidth=2.0, alpha=0.45, zorder=2,
        solid_capstyle='round')
    # 圆点 (大小由 overlap ratio 决定)
    size = 100 + row['overlap_ratio'] * 1500
    ax.scatter(row['neg_log_p'], i,
        s=size, color=color, alpha=0.9,
        edgecolor='white', linewidth=1.8, zorder=5)
    # overlap 数字 - 在点旁
    ax.text(row['neg_log_p'] + 0.7, i, row['overlap_str'],
        va='center', fontsize=9.5, color='#666666',
        fontweight='medium', zorder=6)

# Y axis
ax.set_yticks(range(len(df_e_neg)))
ax.set_yticklabels(df_e_neg['term'].values, fontsize=10.5)

# 线粒体相关 term 加粗 + 红色
mito_keywords = ['mitochondri', 'respiratory', 'oxidative phosphorylation',
                 'nadh', 'cytochrome', 'oxidoreduction',
                 'cellular respiration', 'atp synthesis', 'aerobic']

for i, (_, row) in enumerate(df_e_neg.iterrows()):
    term_lower = row['term'].lower()
    if any(kw in term_lower for kw in mito_keywords):
        ax.get_yticklabels()[i].set_fontweight('bold')
        ax.get_yticklabels()[i].set_color('#A6243A')

# 阈值线
ax.axvline(-np.log10(0.05), color='#888888',
    linewidth=0.7, linestyle='--', alpha=0.5,
    label='adj. $p$ = 0.05')

# Labels
ax.set_xlabel('$-\\log_{10}$(adjusted $p$)', fontsize=12)
ax.set_title('Map E (Brain–behavior coupling): genes enriched in low-coupling regions',
    fontsize=12, fontweight='bold', loc='left', pad=12)

# 图例 (右下)
handles = []
for lib_key in ['GO_BP', 'GO_CC', 'GO_MF', 'KEGG']:
    if lib_key in df_e_neg['lib'].values:
        handles.append(Line2D([0], [0], marker='o', color='w',
            markerfacecolor=LIB_COLORS[lib_key], markersize=11,
            label=LIB_NAMES[lib_key], alpha=0.9,
            markeredgecolor='white', markeredgewidth=1.5))

# Size legend (overlap ratio)
handles.append(Line2D([0], [0], color='none', label=''))  # 空行
handles.append(Line2D([0], [0], marker='o', color='w',
    markerfacecolor='gray', markersize=8, label='Small overlap',
    alpha=0.6, markeredgecolor='white'))
handles.append(Line2D([0], [0], marker='o', color='w',
    markerfacecolor='gray', markersize=14, label='Large overlap',
    alpha=0.6, markeredgecolor='white'))

ax.legend(handles=handles, loc='lower right', frameon=True,
    framealpha=0.96, fontsize=9.5, edgecolor='lightgray',
    labelspacing=0.7)

# 范围 + grid
ax.set_xlim(0, df_e_neg['neg_log_p'].max() * 1.2)
ax.grid(axis='x', linestyle=':', linewidth=0.5, alpha=0.4)
ax.set_axisbelow(True)
ax.tick_params(axis='y', length=0)

plt.tight_layout()
output = FIG_DIR / "Figure7c_mitochondrial_v3.pdf"
fig.savefig(output, dpi=300, facecolor='white')
fig.savefig(str(output).replace('.pdf', '.png'), dpi=300, facecolor='white')
plt.close(fig)
print(f"   ✓ {output}")


# =============================================================
# Figure 7d v3: 跨 list 富集 heatmap
# =============================================================
print("\n📐 Figure 7d v3: 跨 list 富集 heatmap...")

list_order = ['B_pos', 'B_neg', 'C_pos', 'C_neg', 'E_pos', 'E_neg']

# 收集 + 选 top
list_term_p = {}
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

# 每个 list 选 top 4
selected = set()
for lname in list_order:
    top = sorted(list_term_p[lname].items(), key=lambda x: x[1], reverse=True)[:4]
    for t, _ in top:
        selected.add(t)

# 按总分排序 (强信号在底部)
term_total = {t: sum(list_term_p[l].get(t, 0) for l in list_order)
              for t in selected}
ordered = sorted(term_total.items(), key=lambda x: x[1])
selected_terms = [t for t, _ in ordered]

# Matrix
n_terms = len(selected_terms)
mat = np.zeros((n_terms, len(list_order)))
for i, term in enumerate(selected_terms):
    for j, lname in enumerate(list_order):
        mat[i, j] = list_term_p[lname].get(term, 0)

# 画图 - 用与火山图配色一致的暖橙梯度
fig, ax = plt.subplots(1, 1, figsize=(11, max(8, n_terms * 0.38)),
    facecolor='white')

cmap = LinearSegmentedColormap.from_list(
    'enrich_warm',
    ['#F5F5F5',     # white-gray (0)
     '#FCE0D5',     # 浅橙
     '#F4A07C',     # 中橙
     '#E76F51',     # 主橙红 (匹配 Up)
     '#A6243A'],    # 深红 (强信号)
)
norm = Normalize(vmin=0, vmax=max(mat.max(), 5))
masked = np.ma.masked_where(mat == 0, mat)

im = ax.imshow(masked, cmap=cmap, norm=norm, aspect='auto',
    interpolation='none')

# 数值在 cell
for i in range(n_terms):
    for j in range(len(list_order)):
        v = mat[i, j]
        if v > 0:
            text_color = 'white' if v > mat.max() * 0.55 else 'black'
            ax.text(j, i, f'{v:.1f}', ha='center', va='center',
                fontsize=9.5, color=text_color, fontweight='bold')

# 轴
ax.set_xticks(range(len(list_order)))
ax.set_xticklabels(list_order, fontsize=11)
ax.set_yticks(range(n_terms))
ax.set_yticklabels(selected_terms, fontsize=10)

# 线粒体术语加粗+红
mito_keywords = ['mitochondri', 'oxidative', 'respiratory', 'nadh',
                 'cellular respiration', 'atp synthesis', 'aerobic',
                 'cytochrome', 'oxidoreduction']
for i, term in enumerate(selected_terms):
    if any(kw in term.lower() for kw in mito_keywords):
        ax.get_yticklabels()[i].set_fontweight('bold')
        ax.get_yticklabels()[i].set_color('#A6243A')

# 白色 cell 边框
ax.set_xticks(np.arange(-.5, len(list_order), 1), minor=True)
ax.set_yticks(np.arange(-.5, n_terms, 1), minor=True)
ax.grid(which="minor", color="white", linestyle='-', linewidth=2.5)
ax.tick_params(which="minor", bottom=False, left=False)
ax.tick_params(which='major', length=0)

# Colorbar
cbar = plt.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
cbar.ax.tick_params(labelsize=10)
cbar.set_label('$-\\log_{10}$(adjusted $p$)', fontsize=11)
cbar.outline.set_linewidth(0.5)

ax.set_title('Significant GO/KEGG enrichment across gene lists',
    fontsize=12, fontweight='bold', loc='left', pad=12)

for spine in ax.spines.values():
    spine.set_visible(False)

plt.tight_layout()
output = FIG_DIR / "Figure7d_enrichment_heatmap_v3.pdf"
fig.savefig(output, dpi=300, facecolor='white')
fig.savefig(str(output).replace('.pdf', '.png'), dpi=300, facecolor='white')
plt.close(fig)
print(f"   ✓ {output}")


# =============================================================
# Figure 7e v3: PD GWAS overlap (橙+蓝配色)
# =============================================================
print("\n📐 Figure 7e v3: PD GWAS overlap...")

list_order_e = ['B_pos', 'B_neg', 'C_pos', 'C_neg', 'E_pos', 'E_neg']

observed = []; expected = []; folds = []; pvals = []
for lname in list_order_e:
    row = overlap_summary[overlap_summary['gene_list'] == lname]
    if len(row) > 0:
        observed.append(row.iloc[0]['overlap'])
        n_sig = row.iloc[0]['n_sig_genes']
        N_pd = row.iloc[0]['n_pd_genes_in_pool']
        expected.append(N_pd / 15632 * n_sig)
        folds.append(row.iloc[0]['fold_enrichment'])
        pvals.append(row.iloc[0]['p_value'])
    else:
        observed.append(0); expected.append(0)
        folds.append(0); pvals.append(1.0)

fig, ax = plt.subplots(1, 1, figsize=(11, 6.5), facecolor='white')

x = np.arange(len(list_order_e))
bar_w = 0.38

# Pos lists = 橙, Neg lists = 蓝
bar_colors = [COLOR_UP if 'pos' in l else COLOR_DOWN for l in list_order_e]

# Observed bars
bars_obs = ax.bar(x - bar_w/2, observed, bar_w,
    color=bar_colors, alpha=0.85,
    edgecolor='white', linewidth=1.5, zorder=3,
    label='Observed')

# Expected bars (浅灰)
ax.bar(x + bar_w/2, expected, bar_w,
    color='#E0E0E0', alpha=0.9,
    edgecolor='#999999', linewidth=0.8,
    zorder=3, label='Expected (random)')

# Fold enrichment 标注
for i, (lname, fold, obs, exp, pval) in enumerate(
        zip(list_order_e, folds, observed, expected, pvals)):
    sig_mark = ('***' if pval < 0.001 else '**' if pval < 0.01 else
                '*' if pval < 0.05 else '')
    
    fold_color = '#A6243A' if sig_mark else '#666666'
    fold_weight = 'bold' if sig_mark else 'normal'
    
    txt = f'{fold:.2f}$\\times${sig_mark}'
    ax.text(i, max(obs, exp) + 1.5, txt,
        ha='center', fontsize=10.5,
        color=fold_color, fontweight=fold_weight)

# 标注关键 PD 基因 (B_pos 上方 callout)
b_pos_row = overlap_summary[overlap_summary['gene_list'] == 'B_pos']
if len(b_pos_row) > 0:
    overlap_genes_str = str(b_pos_row.iloc[0]['overlap_genes'])
    key_pd_genes = ['LRRK2', 'VPS13C', 'GPNMB', 'SETD1A',
                    'NOTCH4', 'STX1B']
    found = [g for g in key_pd_genes if g in overlap_genes_str]
    if found:
        text = "Key PD genes: " + ", ".join(found[:5])
        ax.annotate(text,
            xy=(0 - bar_w/2, observed[0]),
            xytext=(0.5, observed[0] + 8.5),
            fontsize=9.5, color=COLOR_DOWN, fontweight='bold',
            ha='left',
            bbox=dict(boxstyle='round,pad=0.4',
                facecolor='white', edgecolor=COLOR_DOWN,
                linewidth=0.8, alpha=0.96),
            arrowprops=dict(arrowstyle='->',
                color=COLOR_DOWN, linewidth=0.7,
                connectionstyle='arc3,rad=0.2'),
        )

# 轴
ax.set_xticks(x)
ax.set_xticklabels(list_order_e, fontsize=11)
ax.set_ylabel('Number of overlapping PD risk genes', fontsize=12)
ax.set_xlabel('Gene list', fontsize=12)
ax.set_title('Overlap with PD GWAS risk genes (Nalls et al. 2019)',
    fontsize=12, fontweight='bold', loc='left', pad=12)

# 自定义图例
custom_handles = [
    mpatches.Patch(facecolor=COLOR_UP, alpha=0.85,
        edgecolor='white', linewidth=1.0, label='Observed (Up, $r > 0$)'),
    mpatches.Patch(facecolor=COLOR_DOWN, alpha=0.85,
        edgecolor='white', linewidth=1.0, label='Observed (Down, $r < 0$)'),
    mpatches.Patch(facecolor='#E0E0E0', alpha=0.9,
        edgecolor='#999999', linewidth=0.8, label='Expected (random)'),
]
ax.legend(handles=custom_handles, loc='upper right',
    frameon=False, fontsize=10)

ax.grid(axis='y', linestyle=':', linewidth=0.5, alpha=0.4)
ax.set_axisbelow(True)
ax.set_ylim(0, max(observed) * 1.4)

plt.tight_layout()
output = FIG_DIR / "Figure7e_PD_GWAS_v3.pdf"
fig.savefig(output, dpi=300, facecolor='white')
fig.savefig(str(output).replace('.pdf', '.png'), dpi=300, facecolor='white')
plt.close(fig)
print(f"   ✓ {output}")


print(f"\n{'='*70}")
print("✅ Figure 7c/d/e v3 完成")
print(f"{'='*70}\n")
print(f"📂 输出 ({FIG_DIR}):")
print(f"  Figure7c_mitochondrial_v3.pdf       核心金牌")
print(f"  Figure7d_enrichment_heatmap_v3.pdf  跨 list heatmap")
print(f"  Figure7e_PD_GWAS_v3.pdf             PD GWAS overlap")
