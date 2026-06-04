"""
Figure 7: AHBA 转录组学富集 + PD GWAS overlap
=============================================================
4 panel 布局:
  (a) 三个脑图 (B/C/E) - 投影到 brain surface 或 ROI heatmap
  (b) 富集 dot plot - 跨 6 个 list 的 top GO/KEGG terms
  (c) E_neg 线粒体富集详细 - 论文金牌
  (d) PD GWAS overlap - 关键基因高亮

输入: ahba_results/enrichment/*.csv
输出: ahba_results/Figure7_transcriptomics.pdf
"""

import os
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable, get_cmap
from pathlib import Path
import pickle

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

OUTPUT_DIR = WORKDIR / "ahba_results"
ENRICH_DIR = OUTPUT_DIR / "enrichment"

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 9,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.bbox': 'tight',
})


# ===== 加载 =====
print("\n📂 加载...")

# 脑图
brainmap_B = np.load(OUTPUT_DIR / "brainmap_B_dfc_degree.npy")
brainmap_C = np.load(OUTPUT_DIR / "brainmap_C_nbs_degree.npy")
brainmap_E = np.load(OUTPUT_DIR / "brainmap_E_behavior.npy")
print(f"   脑图: B={brainmap_B.shape}, C={brainmap_C.shape}, E={brainmap_E.shape}")

# 富集结果
summary = pd.read_csv(ENRICH_DIR / "00_summary.csv")
print(f"   富集汇总: {len(summary)} 条目")

# 各 list 详细
enrich_files = {}
for letter in ['B', 'C', 'E']:
    for sign in ['pos', 'neg']:
        for lib in ['GO_BP', 'GO_MF', 'GO_CC', 'KEGG']:
            f = ENRICH_DIR / f"enrich_{letter}_{sign}_{lib}.csv"
            if f.exists():
                enrich_files[f"{letter}_{sign}_{lib}"] = pd.read_csv(f)

# GWAS overlap
overlap_summary = pd.read_csv(ENRICH_DIR / "PD_GWAS_overlap_summary.csv")
print(f"   GWAS overlap: {len(overlap_summary)} 行")


# =============================================================
# Figure 7 布局
# =============================================================
fig = plt.figure(figsize=(14, 11), facecolor='white')
gs = GridSpec(
    nrows=2, ncols=2,
    height_ratios=[1.0, 1.2],
    width_ratios=[1.3, 1.0],
    hspace=0.40, wspace=0.30,
    figure=fig,
    left=0.06, right=0.96, top=0.93, bottom=0.07,
)


# =============================================================
# Panel a: 三个脑图 ROI 排序展示
# =============================================================
ax_a = fig.add_subplot(gs[0, 0])

# 7 networks 颜色映射 (Schaefer)
NETWORK_COLORS = {
    'Vis': '#781286', 'SomMot': '#4682B4', 'DorsAttn': '#00760E',
    'SalVentAttn': '#C43AFA', 'Limbic': '#DCF8A4', 'Cont': '#E69422',
    'Default': '#CD3E4E',
}

# 假设 Schaefer 7Networks 顺序: 每个网络 ROI 数量大致一致
# 简化: 不显示网络分组, 直接显示 400 ROI 的三条线

x = np.arange(400)

# Z-score 三个脑图 (方便比较)
def z(x): return (x - x.mean()) / (x.std() + 1e-10)
B_z = z(brainmap_B)
C_z = z(brainmap_C)
E_z = z(brainmap_E)

ax_a.plot(x, B_z, color='#4682B4', linewidth=0.8, alpha=0.7, label='B: ΔFC degree')
ax_a.plot(x, C_z, color='#E69422', linewidth=0.8, alpha=0.7, label='C: NBS degree')
ax_a.plot(x, E_z, color='#B2182B', linewidth=0.8, alpha=0.7, label='E: Brain-behavior')

ax_a.axhline(0, color='black', linewidth=0.4, alpha=0.3)
ax_a.axvline(200, color='gray', linewidth=0.5, linestyle='--', alpha=0.5)
ax_a.text(100, ax_a.get_ylim()[1]*0.95, 'Left hemisphere', ha='center', fontsize=8, style='italic', color='gray')
ax_a.text(300, ax_a.get_ylim()[1]*0.95, 'Right hemisphere', ha='center', fontsize=8, style='italic', color='gray')

ax_a.set_xlabel('Schaefer ROI (1-400)', fontsize=10)
ax_a.set_ylabel('Z-scored value', fontsize=10)
ax_a.set_title('(a) Three phenotypic brain maps',
    fontsize=11, fontweight='bold', loc='left', pad=6)
ax_a.legend(fontsize=8.5, loc='lower right', frameon=False)
ax_a.tick_params(labelsize=8, width=0.4)
ax_a.spines['top'].set_visible(False)
ax_a.spines['right'].set_visible(False)


# =============================================================
# Panel b: 富集 dot plot (top terms across all lists)
# =============================================================
ax_b = fig.add_subplot(gs[0, 1])

# 收集所有显著条目, 按 -log10(adj.p) 排序, 取 top 15
all_sig_terms = []
list_color_map = {
    'B_pos': '#4682B4', 'B_neg': '#1f4e79',
    'C_pos': '#E69422', 'C_neg': '#a86511',
    'E_pos': '#5AAE61', 'E_neg': '#B2182B',
}

for key, df in enrich_files.items():
    parts = key.split('_')
    list_name = f"{parts[0]}_{parts[1]}"
    lib = '_'.join(parts[2:])
    
    sig = df[df['Adjusted P-value'] < 0.05]
    for _, row in sig.iterrows():
        # parse overlap "23/85" → ratio
        try:
            ov_num, ov_den = row['Overlap'].split('/')
            overlap_ratio = int(ov_num) / int(ov_den)
        except:
            overlap_ratio = 0
        
        all_sig_terms.append({
            'list': list_name,
            'library': lib,
            'term': row['Term'][:50],
            'adj_p': row['Adjusted P-value'],
            'overlap_ratio': overlap_ratio,
            'neg_log_p': -np.log10(max(row['Adjusted P-value'], 1e-30)),
        })

df_sig = pd.DataFrame(all_sig_terms)
# Top 15 by -log10(adj.p)
df_top = df_sig.sort_values('neg_log_p', ascending=False).head(15)
df_top = df_top.iloc[::-1]  # reverse for bottom-up plot

y_positions = np.arange(len(df_top))

for i, (_, row) in enumerate(df_top.iterrows()):
    color = list_color_map.get(row['list'], 'gray')
    size = 50 + row['overlap_ratio'] * 500
    ax_b.scatter(row['neg_log_p'], i, s=size, color=color, alpha=0.7,
        edgecolor='black', linewidth=0.4, zorder=3)

ax_b.set_yticks(y_positions)
ax_b.set_yticklabels(df_top['term'].values, fontsize=7.5)
ax_b.set_xlabel('-log10(adjusted p)', fontsize=10)
ax_b.set_title('(b) Top enriched terms',
    fontsize=11, fontweight='bold', loc='left', pad=6)
ax_b.axvline(-np.log10(0.05), color='red', linewidth=0.6, linestyle='--', alpha=0.5)
ax_b.tick_params(labelsize=8, width=0.4)
ax_b.spines['top'].set_visible(False)
ax_b.spines['right'].set_visible(False)
ax_b.grid(axis='x', linestyle=':', linewidth=0.3, alpha=0.5)

# 图例 (列表颜色)
legend_handles = [
    mpatches.Patch(facecolor=c, edgecolor='black', linewidth=0.3, label=name)
    for name, c in list_color_map.items()
    if name in df_top['list'].values
]
ax_b.legend(handles=legend_handles, fontsize=7, loc='lower right',
    frameon=True, framealpha=0.9, ncol=2)


# =============================================================
# Panel c: E_neg 线粒体富集 detail
# =============================================================
ax_c = fig.add_subplot(gs[1, 0])

# 合并 E_neg 所有库的 top 项 - 高亮 mitochondrial
e_neg_terms = []
for lib in ['GO_BP', 'GO_MF', 'GO_CC', 'KEGG']:
    key = f"E_neg_{lib}"
    if key in enrich_files:
        df = enrich_files[key]
        sig = df[df['Adjusted P-value'] < 0.05].head(5)
        for _, row in sig.iterrows():
            try:
                ov_num, ov_den = row['Overlap'].split('/')
                overlap_ratio = int(ov_num) / int(ov_den)
            except:
                overlap_ratio = 0
            
            e_neg_terms.append({
                'lib': lib,
                'term': row['Term'][:55],
                'adj_p': row['Adjusted P-value'],
                'neg_log_p': -np.log10(max(row['Adjusted P-value'], 1e-30)),
                'overlap_ratio': overlap_ratio,
                'overlap': row['Overlap'],
            })

df_e_neg = pd.DataFrame(e_neg_terms).sort_values('neg_log_p', ascending=False).head(12)
df_e_neg = df_e_neg.iloc[::-1]

# 库颜色
LIB_COLORS = {
    'GO_BP': '#4682B4', 'GO_MF': '#5AAE61',
    'GO_CC': '#E69422', 'KEGG':  '#B2182B',
}

bars = ax_c.barh(range(len(df_e_neg)), df_e_neg['neg_log_p'].values,
    color=[LIB_COLORS[l] for l in df_e_neg['lib']],
    edgecolor='black', linewidth=0.4, alpha=0.85)

# 标注 overlap
for i, (_, row) in enumerate(df_e_neg.iterrows()):
    ax_c.text(row['neg_log_p'] + 0.3, i, row['overlap'],
        va='center', fontsize=7, color='black')

ax_c.set_yticks(range(len(df_e_neg)))
ax_c.set_yticklabels(df_e_neg['term'].values, fontsize=8)
ax_c.axvline(-np.log10(0.05), color='red', linewidth=0.6, linestyle='--', alpha=0.5,
    label='adj. p = 0.05')
ax_c.set_xlabel('-log10(adjusted p)', fontsize=10)
ax_c.set_title('(c) Mitochondrial enrichment (E_neg)',
    fontsize=11, fontweight='bold', loc='left', pad=6)
ax_c.tick_params(labelsize=8, width=0.4)
ax_c.spines['top'].set_visible(False)
ax_c.spines['right'].set_visible(False)
ax_c.grid(axis='x', linestyle=':', linewidth=0.3, alpha=0.5)

# 库图例
lib_handles = [
    mpatches.Patch(facecolor=c, edgecolor='black', linewidth=0.3, label=l.replace('_', ' '))
    for l, c in LIB_COLORS.items()
    if l in df_e_neg['lib'].values
]
ax_c.legend(handles=lib_handles, fontsize=7.5, loc='lower right',
    frameon=True, framealpha=0.9)


# =============================================================
# Panel d: PD GWAS overlap
# =============================================================
ax_d = fig.add_subplot(gs[1, 1])

# 每个 list 的 overlap 数 vs expected
list_order = ['B_pos', 'B_neg', 'C_pos', 'C_neg', 'E_pos', 'E_neg']
x_pos = np.arange(len(list_order))

observed = []
expected = []
for lname in list_order:
    row = overlap_summary[overlap_summary['gene_list'] == lname]
    if len(row) > 0:
        n_sig = row.iloc[0]['n_sig_genes']
        N_pd = row.iloc[0]['n_pd_genes_in_pool']
        observed.append(row.iloc[0]['overlap'])
        # expected: (N_pd / 15632) * n_sig
        expected.append(N_pd / 15632 * n_sig)
    else:
        observed.append(0); expected.append(0)

bar_width = 0.35
ax_d.bar(x_pos - bar_width/2, observed, bar_width,
    color='#B2182B', alpha=0.85, edgecolor='black', linewidth=0.4,
    label='Observed')
ax_d.bar(x_pos + bar_width/2, expected, bar_width,
    color='lightgray', alpha=0.85, edgecolor='black', linewidth=0.4,
    label='Expected (random)')

# 标注 fold enrichment
for i, lname in enumerate(list_order):
    row = overlap_summary[overlap_summary['gene_list'] == lname]
    if len(row) > 0:
        fold = row.iloc[0]['fold_enrichment']
        pval = row.iloc[0]['p_value']
        sig = '*' if pval < 0.05 else ''
        ax_d.text(i, max(observed[i], expected[i]) + 1.5,
            f'{fold:.2f}{sig}', ha='center', fontsize=8,
            fontweight='bold' if sig else 'normal',
            color='#B2182B' if sig else 'gray')

ax_d.set_xticks(x_pos)
ax_d.set_xticklabels(list_order, fontsize=9)
ax_d.set_ylabel('# overlapping PD risk genes', fontsize=10)
ax_d.set_title('(d) PD GWAS overlap (Nalls 2019)',
    fontsize=11, fontweight='bold', loc='left', pad=6)
ax_d.legend(fontsize=8, loc='upper left', frameon=False)
ax_d.tick_params(labelsize=8, width=0.4)
ax_d.spines['top'].set_visible(False)
ax_d.spines['right'].set_visible(False)
ax_d.grid(axis='y', linestyle=':', linewidth=0.3, alpha=0.5)

# 在 B_pos 上方标注关键基因
b_pos_row = overlap_summary[overlap_summary['gene_list'] == 'B_pos']
if len(b_pos_row) > 0:
    overlap_genes = b_pos_row.iloc[0]['overlap_genes']
    key_pd_genes = ['LRRK2', 'VPS13C', 'GPNMB', 'SETD1A', 'PDE4D']
    found_keys = [g for g in key_pd_genes if g in overlap_genes]
    if found_keys:
        # 用 annotation 在 B_pos bar 旁边标关键基因
        ax_d.annotate(
            f"Including:\n{', '.join(found_keys)}",
            xy=(0 - bar_width/2, observed[0]),
            xytext=(0.5, observed[0] + 8),
            fontsize=7, color='#B2182B', fontweight='bold',
            arrowprops=dict(arrowstyle='->', color='#B2182B', linewidth=0.6),
            ha='left',
        )


# =============================================================
# 总标题
# =============================================================
plt.suptitle(
    'Figure 7. Transcriptomic correlates of levodopa-induced functional reorganization',
    fontsize=13, fontweight='bold', y=0.98,
)

# 底部 caption
fig.text(0.5, 0.015,
    'Brain maps were spatially correlated with AHBA gene expression (15,632 genes × 400 ROI) '
    'using spin permutation (5,000 spins, Váša method); significant genes (spin p<0.05) entered '
    'GO/KEGG enrichment via Enrichr.',
    ha='center', fontsize=8, color='dimgray', style='italic',
)

# 保存
output = OUTPUT_DIR / "Figure7_transcriptomics.pdf"
fig.savefig(output, dpi=300, facecolor='white', bbox_inches='tight')
fig.savefig(str(output).replace('.pdf', '.png'), dpi=200, facecolor='white', bbox_inches='tight')
plt.close(fig)

print(f"\n✓ {output}")
print(f"✓ {str(output).replace('.pdf', '.png')}")
print(f"\n{'='*70}\n✅ Figure 7 完成\n{'='*70}")
