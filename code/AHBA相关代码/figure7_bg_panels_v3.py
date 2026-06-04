"""
BG AHBA Figures v3 - 终极修复
============================================================
基于诊断 v2 输出, 精确修复:

1. Lollipop: gseapy 单文件多 gene_set 格式
   - 文件: Enrichr.human.enrichr.reports.txt
   - 内部用 "Gene_set" 列分类

2. PD GWAS: 改用横向 bar, 直接显示找到的具体基因
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

BG_AHBA_DIR = WORKDIR / "ahba_results_basalganglia"
OUTPUT_DIR = WORKDIR / "figure7_bg_panels"
OUTPUT_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 10,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.bbox': 'tight',
    'axes.linewidth': 0.7,
    'mathtext.default': 'regular',
})

COL_GO_BP = '#5B8FBF'
COL_GO_CC = '#E58267'
COL_GO_MF = '#A8C9A0'
COL_KEGG = '#E8B775'

GENE_SET_COLORS = {
    'GO_Biological_Process_2023': COL_GO_BP,
    'GO_Molecular_Function_2023': COL_GO_MF,
    'GO_Cellular_Component_2023': COL_GO_CC,
    'KEGG_2021_Human': COL_KEGG,
}

GENE_SET_LABELS = {
    'GO_Biological_Process_2023': 'GO Biological Process',
    'GO_Molecular_Function_2023': 'GO Molecular Function',
    'GO_Cellular_Component_2023': 'GO Cellular Component',
    'KEGG_2021_Human': 'KEGG Pathway',
}


# =============================================================
# 通用 lollipop 绘制函数
# =============================================================
def draw_lollipop(enrichr_file, title, output_pdf, top_n=15):
    """从 gseapy 单文件读取并绘制 lollipop"""
    if not enrichr_file.exists():
        print(f"   ❌ {enrichr_file} 不存在")
        return
    
    # 读取 (tab-separated)
    try:
        df = pd.read_csv(enrichr_file, sep='\t')
        print(f"   ✓ 加载: {len(df)} 行")
        print(f"   列: {list(df.columns)}")
    except Exception as e:
        print(f"   ⚠️ 读取错误: {e}")
        return
    
    # gseapy 标准列名: Gene_set, Term, Overlap, P-value, Adjusted P-value, 
    #                  Old P-value, Old Adjusted P-value, Odds Ratio, 
    #                  Combined Score, Genes
    if 'Adjusted P-value' not in df.columns:
        print(f"   ⚠️ 找不到 'Adjusted P-value' 列")
        return
    
    # 按 adj.p 排序, 取 top N
    df = df.sort_values('Adjusted P-value')
    top = df.head(top_n).copy()
    top['neg_log_p'] = -np.log10(top['Adjusted P-value'].clip(lower=1e-30))
    
    # Overlap 数
    if 'Overlap' in top.columns:
        top['overlap_size'] = top['Overlap'].apply(
            lambda x: int(str(x).split('/')[0]) if '/' in str(x) else 1)
    else:
        top['overlap_size'] = 10
    
    # 颜色
    top['color'] = top['Gene_set'].map(GENE_SET_COLORS).fillna('#999')
    
    # 绘图
    fig, ax = plt.subplots(figsize=(11, 8.5), facecolor='white')
    y_pos = np.arange(len(top))
    
    for i, (_, row) in enumerate(top.iterrows()):
        color = row['color']
        ax.plot([0, row['neg_log_p']], [i, i], color=color, linewidth=1.5, alpha=0.6)
        size = max(60, min(450, row['overlap_size'] * 7))
        ax.scatter([row['neg_log_p']], [i], s=size,
            color=color, alpha=0.85, edgecolor='black', linewidth=0.4, zorder=3)
        overlap_str = str(row.get('Overlap', row['overlap_size']))
        ax.text(row['neg_log_p'] + 0.2, i, overlap_str,
            va='center', ha='left', fontsize=9, color='#555')
    
    # Y 标签 + mitochondrial 高亮
    term_names = top['Term'].values
    y_labels = []
    is_mito = []
    for t in term_names:
        t_str = str(t)
        if '(GO:' in t_str:
            t_str = t_str.split('(GO:')[0].strip()
        if len(t_str) > 55:
            t_str = t_str[:52] + '...'
        y_labels.append(t_str)
        is_mito.append(
            any(k in str(t).lower() for k in
                ['mitochond', 'oxidative', 'electron transport',
                 'respiration', 'atp synth', 'complex i', 'oxidoredu',
                 'respiratory', 'cellular respir'])
        )
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=10)
    for i, mito in enumerate(is_mito):
        if mito:
            ax.get_yticklabels()[i].set_color('#8B1E1E')
            ax.get_yticklabels()[i].set_fontweight('bold')
    
    ax.invert_yaxis()
    ax.axvline(x=-np.log10(0.05), color='gray', linestyle='--', linewidth=0.7, alpha=0.6)
    ax.set_xlabel(r'$-\log_{10}$ (adjusted $p$)', fontsize=11)
    ax.set_title(title, fontsize=12.5, fontweight='bold', loc='left', pad=12)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='x', alpha=0.15, linewidth=0.4)
    ax.set_axisbelow(True)
    
    # Legend
    legend_handles = []
    for gset, label in GENE_SET_LABELS.items():
        color = GENE_SET_COLORS[gset]
        legend_handles.append(
            plt.scatter([], [], s=120, color=color, alpha=0.85, edgecolor='black',
                linewidth=0.4, label=label)
        )
    legend_handles.append(plt.scatter([], [], s=40, color='gray', alpha=0.5, label='Small overlap'))
    legend_handles.append(plt.scatter([], [], s=200, color='gray', alpha=0.5, label='Large overlap'))
    ax.legend(handles=legend_handles, loc='lower right', fontsize=9, frameon=True,
        framealpha=0.95, edgecolor='#CCC')
    
    plt.tight_layout()
    plt.savefig(output_pdf, dpi=300)
    plt.savefig(str(output_pdf).replace('.pdf', '.png'), dpi=300)
    plt.close()
    print(f"   ✓ {output_pdf.name}")
    
    # 打印 top mitochondrial terms (论文用)
    mito_terms = top[is_mito]
    if len(mito_terms) > 0:
        print(f"\n   🌟 Mitochondrial-related terms (top in lollipop):")
        for _, row in mito_terms.iterrows():
            print(f"      {row['Term']}: adj.p = {row['Adjusted P-value']:.2e}, "
                  f"overlap = {row.get('Overlap', 'n/a')}")


# =============================================================
# 绘制 Lollipop (BG_behavior_r positive)
# =============================================================
print("\n" + "="*70)
print("BG behaviour POSITIVE 富集 lollipop")
print("="*70)

draw_lollipop(
    BG_AHBA_DIR / "enrichr_BG_behavior_r_positive" / "Enrichr.human.enrichr.reports.txt",
    'Map BG (Brain–behaviour coupling): genes in high-coupling regions',
    OUTPUT_DIR / "Figure7d_BG_lollipop_positive.pdf",
)

# 顺便也做 negative + ΔALFF
print("\n" + "="*70)
print("BG behaviour NEGATIVE 富集 lollipop")
print("="*70)

draw_lollipop(
    BG_AHBA_DIR / "enrichr_BG_behavior_r_negative" / "Enrichr.human.enrichr.reports.txt",
    'Map BG (Brain–behaviour coupling): genes in low-coupling regions',
    OUTPUT_DIR / "Figure7d_BG_lollipop_negative.pdf",
)

print("\n" + "="*70)
print("BG ΔALFF POSITIVE 富集 lollipop")
print("="*70)

draw_lollipop(
    BG_AHBA_DIR / "enrichr_B_BG_delta_alff_positive" / "Enrichr.human.enrichr.reports.txt",
    'Map B (BG ΔALFF): genes in regions with stronger levodopa response',
    OUTPUT_DIR / "Figure7d_BG_dALFF_lollipop_positive.pdf",
)

print("\n" + "="*70)
print("BG ΔALFF NEGATIVE 富集 lollipop")
print("="*70)

draw_lollipop(
    BG_AHBA_DIR / "enrichr_B_BG_delta_alff_negative" / "Enrichr.human.enrichr.reports.txt",
    'Map B (BG ΔALFF): genes in regions with weaker levodopa response',
    OUTPUT_DIR / "Figure7d_BG_dALFF_lollipop_negative.pdf",
)


# =============================================================
# 改进版 PD GWAS 图: 横向 bar + 关键基因详情
# =============================================================
print("\n" + "="*70)
print("PD GWAS overlap v3 (横向 bar + 关键基因)")
print("="*70)

NALLS_2019_PD_GENES = {
    'SNCA', 'LRRK2', 'MAPT', 'GCH1', 'STK39', 'BST1', 'GBA',
    'ACMSD', 'GAK', 'PARK16', 'HLA-DRB5', 'MMP16', 'STX1B',
    'FGF20', 'ITGA8', 'GPNMB', 'STBD1', 'PARK7', 'BCKDK',
    'BCKDK-STX1B', 'RIT2', 'VPS13C', 'INPP5F', 'SREBF1',
    'NUCKS1', 'SCARB2', 'NMD3', 'IL1R2', 'SH3GL2', 'TMEM163',
    'ITPKB', 'RAB29', 'PMVK', 'GALC', 'KAT8', 'KANSL1',
    'CRHR1', 'NSF', 'WNT3', 'TBKBP1', 'CHCHD2', 'SETD1A',
    'NOTCH4', 'ATG7', 'SATB1', 'TMEM229B', 'FAM47E', 'SCARNA8',
    'WDR6', 'CAB39L', 'PINK1', 'PRKN', 'ATP13A2',
    'TMEM175', 'KCNS3', 'GBF1', 'DDRGK1', 'FYN',
    'TBKBP1', 'BAG3', 'DLG2', 'COQ7', 'BIN3', 'CD38',
    'FBRSL1', 'GBAP1', 'CAMK2D', 'C5orf24',
    'ELOVL7', 'CTSB', 'FAM171A2', 'CCDC62',
    'CCNT2', 'MED12L', 'SPPL2B', 'TRIM40', 'SIPA1L2'
}

maps_to_check = {
    'ΔALFF': BG_AHBA_DIR / 'BG_gene_correlations_B_BG_delta_alff.csv',
    'PD-OFF vs HC': BG_AHBA_DIR / 'BG_gene_correlations_C_BG_off_vs_hc.csv',
    'PD-ON vs HC': BG_AHBA_DIR / 'BG_gene_correlations_E_BG_on_vs_hc.csv',
    'BG behaviour': BG_AHBA_DIR / 'BG_gene_correlations_BG_behavior_r.csv',
}

# 收集每个 map 的 overlap 信息 + 具体基因
overlap_details = []
for label, fpath in maps_to_check.items():
    if not fpath.exists():
        continue
    df = pd.read_csv(fpath)
    
    df_pos = df[df['r_spearman'] > 0].sort_values('p_perm').head(100)
    df_neg = df[df['r_spearman'] < 0].sort_values('p_perm').head(100)
    
    pos_set = set(df_pos['gene_symbol'].astype(str).tolist())
    neg_set = set(df_neg['gene_symbol'].astype(str).tolist())
    
    pos_ov = sorted(pos_set & NALLS_2019_PD_GENES)
    neg_ov = sorted(neg_set & NALLS_2019_PD_GENES)
    
    # Expected
    total_genes = len(df)
    expected = 100 * len(NALLS_2019_PD_GENES) / total_genes
    
    overlap_details.append({
        'label': label,
        'pos_overlap': len(pos_ov),
        'neg_overlap': len(neg_ov),
        'expected': expected,
        'pos_genes': pos_ov,
        'neg_genes': neg_ov,
        'pos_fold': len(pos_ov) / expected if expected > 0 else 0,
        'neg_fold': len(neg_ov) / expected if expected > 0 else 0,
    })
    
    print(f"\n   {label}:")
    print(f"     pos overlap: {len(pos_ov)} ({len(pos_ov)/expected:.2f}×) → {pos_ov}")
    print(f"     neg overlap: {len(neg_ov)} ({len(neg_ov)/expected:.2f}×) → {neg_ov}")


# 绘图: 横向 bar (上下分 positive / negative)
fig, ax = plt.subplots(figsize=(11, 6), facecolor='white')

n_maps = len(overlap_details)
y_pos = np.arange(n_maps)
height = 0.38

# 配色
map_colors_pos = ['#3E5E7D', '#D67841', '#5AAE61', '#C44E52']
map_colors_neg = ['#88AECB', '#E8B991', '#A8D9AC', '#E68F8F']

# Positive bars (右侧)
pos_overlaps = [d['pos_overlap'] for d in overlap_details]
pos_folds = [d['pos_fold'] for d in overlap_details]
bars_pos = ax.barh(y_pos + height/2, pos_overlaps, height,
    color=map_colors_pos[:n_maps], alpha=0.92, edgecolor='black', linewidth=0.5,
    label='Positive correlation')

# Negative bars (右侧)  
neg_overlaps = [d['neg_overlap'] for d in overlap_details]
neg_folds = [d['neg_fold'] for d in overlap_details]
bars_neg = ax.barh(y_pos - height/2, neg_overlaps, height,
    color=map_colors_neg[:n_maps], alpha=0.92, edgecolor='black', linewidth=0.5,
    label='Negative correlation')

# Expected line
exp_val = overlap_details[0]['expected']
ax.axvline(x=exp_val, color='gray', linestyle='--', linewidth=0.8, alpha=0.7,
    label=f'Expected (random) ≈ {exp_val:.2f}')

# 在每个 bar 旁边写 fold + 基因名
for i, d in enumerate(overlap_details):
    # Positive
    if d['pos_overlap'] > 0:
        fold_color = '#1B5E20' if d['pos_fold'] >= 1.5 else '#666'
        gene_str = ', '.join(d['pos_genes'][:3])
        ax.text(d['pos_overlap'] + 0.15, y_pos[i] + height/2,
            f'{d["pos_fold"]:.2f}×  ({gene_str})',
            va='center', ha='left', fontsize=9, color=fold_color,
            fontweight='bold' if d['pos_fold'] >= 1.5 else 'normal')
    else:
        ax.text(0.1, y_pos[i] + height/2,
            f'0  (no overlap)',
            va='center', ha='left', fontsize=9, color='#999', style='italic')
    
    # Negative
    if d['neg_overlap'] > 0:
        fold_color = '#1B5E20' if d['neg_fold'] >= 1.5 else '#666'
        gene_str = ', '.join(d['neg_genes'][:3])
        ax.text(d['neg_overlap'] + 0.15, y_pos[i] - height/2,
            f'{d["neg_fold"]:.2f}×  ({gene_str})',
            va='center', ha='left', fontsize=9, color=fold_color,
            fontweight='bold' if d['neg_fold'] >= 1.5 else 'normal')
    else:
        ax.text(0.1, y_pos[i] - height/2,
            f'0  (no overlap)',
            va='center', ha='left', fontsize=9, color='#999', style='italic')

ax.set_yticks(y_pos)
ax.set_yticklabels([d['label'] for d in overlap_details], fontsize=10)
ax.invert_yaxis()
ax.set_xlabel('Number of overlapping PD GWAS risk genes (top 100 per map)', fontsize=11)
ax.set_title('Overlap with PD GWAS risk genes (Nalls et al. 2019)',
    fontsize=12.5, fontweight='bold', loc='left', pad=10)
ax.legend(loc='upper right', fontsize=9, frameon=False)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='x', alpha=0.15, linewidth=0.4)
ax.set_axisbelow(True)

# Footer
ax.text(0.99, -0.18,
    'Random expected ≈ 0.49 genes per gene list (100 × 77 / 15,633)',
    transform=ax.transAxes, ha='right', va='top',
    fontsize=8.5, style='italic', color='#666')

# 扩 x 范围让基因名 fit
max_overlap = max(max(pos_overlaps, default=0), max(neg_overlaps, default=0))
ax.set_xlim(0, max(max_overlap * 2.5, 6))

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "Figure7e_BG_PD_GWAS_v3.pdf", dpi=300)
plt.savefig(OUTPUT_DIR / "Figure7e_BG_PD_GWAS_v3.png", dpi=300)
plt.close()
print(f"\n   ✓ {OUTPUT_DIR / 'Figure7e_BG_PD_GWAS_v3.png'}")


print(f"\n{'='*70}")
print(f"✅ 最终文件 ({OUTPUT_DIR}):")
print(f"{'='*70}")
for f in sorted(OUTPUT_DIR.glob("*.png")):
    print(f"   {f.name}")
