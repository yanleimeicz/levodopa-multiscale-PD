"""
Unified lollipop panels (matching FigureS_enrichment_dotplot / Figure 5 style)
=====================================================================
重绘 Fig 7c (cortex Map E enrichment) 与 Fig 8b (BG positive enrichment)
统一配色(GO-BP蓝/GO-CC绿/GO-MF红/KEGG紫) + Arial + 黑色标签 + 点大小=基因数。
输出: 作图/Juspace/Figure7c_lollipop_unified.{pdf,png}, Figure8b_lollipop_unified.{pdf,png}
"""
import pandas as pd, numpy as np, re
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path

WORK = Path('E:/Challenge_Dopa/Stage3_workdir')
ENR = WORK/'ahba_results'/'enrichment'
BG = WORK/'ahba_results_basalganglia'/'enrichr_BG_behavior_r_positive'/'Enrichr.human.enrichr.reports.txt'
OUT = WORK/'作图'/'Juspace'

plt.rcParams.update({'font.family':'Arial','font.size':10,'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':0.6})

CAT = {'GO-BP':'#4C72B0','GO-CC':'#55A868','GO-MF':'#C44E52','KEGG':'#8172B3'}
CATNAME = {'GO-BP':'GO Biological Process','GO-CC':'GO Cellular Component',
           'GO-MF':'GO Molecular Function','KEGG':'KEGG Pathway'}
LIB2CAT = {'GO_Biological_Process_2023':'GO-BP','GO_Cellular_Component_2023':'GO-CC',
           'GO_Molecular_Function_2023':'GO-MF','KEGG_2021_Human':'KEGG'}

# 非神经 KEGG 疾病/器官通路黑名单 (由共享 OXPHOS 基因带出的伪影, 与 herpes 同类)
BLOCK = ['herpes','diabetic cardiomyopathy','cardiac muscle','non-alcoholic fatty liver',
         'chemical carcinogenesis','prion disease','hypertrophic cardiomyopathy',
         'dilated cardiomyopathy','thermogenesis','coronavirus','salmonella','tuberculosis']

def clean(t):
    return re.sub(r'\s*\(GO:\d+\)','',t).strip()

def blocked(t):
    tl = t.lower()
    return any(b in tl for b in BLOCK)

def s_from_count(c):
    return 30 + c*4.5

def draw(records, title, outstem, topn=12):
    df = pd.DataFrame(records)
    df = df[~df['term'].apply(blocked)]
    df = df.sort_values('adjp').head(topn).reset_index(drop=True)
    df['nlp'] = -np.log10(df['adjp'])
    df = df.iloc[::-1].reset_index(drop=True)  # most sig at top
    n = len(df)
    xmax = df['nlp'].max()
    fig, ax = plt.subplots(figsize=(7.4, 0.46*n+1.4), facecolor='white')
    for i, r in df.iterrows():
        ax.hlines(i, 0, r['nlp'], color=CAT[r['cat']], lw=1.6, alpha=0.55, zorder=1)
        ax.scatter(r['nlp'], i, s=s_from_count(r['count']), color=CAT[r['cat']],
                   edgecolor='black', linewidth=0.5, zorder=3, alpha=0.95)
        ax.text(r['nlp']+xmax*0.028, i, f"{r['count']}/{r['setsize']}", va='center', ha='left',
                fontsize=8.5, color='#555555', zorder=4)
    ax.axvline(-np.log10(0.05), color='#999999', ls='--', lw=0.8, zorder=0)
    ax.set_yticks(range(n)); ax.set_yticklabels(df['term'], fontsize=10, color='black')
    ax.set_ylim(-0.6, n-0.4)
    ax.set_xlim(0, xmax*1.24)
    ax.set_xlabel(r'$-\log_{10}$(adjusted $P$)', fontsize=10.5)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0); ax.tick_params(axis='x', width=0.6)
    ax.set_title(title, fontsize=11.5, fontweight='bold', pad=10)
    cats_present = [c for c in CAT if c in set(df['cat'])]
    handles = [Line2D([0],[0], marker='o', color='w', markerfacecolor=CAT[c], markeredgecolor='black',
               markeredgewidth=0.4, markersize=9, label=CATNAME[c]) for c in cats_present]
    ax.legend(handles=handles, loc='lower right', frameon=False, fontsize=8.5, handletextpad=0.3)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT/f'{outstem}.pdf', dpi=300, facecolor='white', bbox_inches='tight')
    fig.savefig(OUT/f'{outstem}.png', dpi=300, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    print('saved', outstem, '| terms:', n)

# ---- cortex Map E (E_neg, 4 libs) ----
rec_e = []
for lib_key, libfile in [('GO_BP','GO_BP'),('GO_CC','GO_CC'),('GO_MF','GO_MF'),('KEGG','KEGG')]:
    f = ENR/f'enrich_E_neg_{libfile}.csv'
    d = pd.read_csv(f)
    d = d[d['Adjusted P-value'] < 0.05]
    for _, r in d.iterrows():
        a, b = str(r['Overlap']).split('/')
        rec_e.append(dict(term=clean(r['Term']), cat=LIB2CAT[r['Gene_set']],
                          adjp=r['Adjusted P-value'], count=int(a), setsize=int(b)))
draw(rec_e, 'Map E enrichment — cortical brain–behaviour coupling', 'Figure7c_lollipop_unified')

# ---- BG positive (single report) ----
bg = pd.read_csv(BG, sep='\t')
bg = bg[bg['Adjusted P-value'] < 0.05]
rec_bg = []
for _, r in bg.iterrows():
    if r['Gene_set'] not in LIB2CAT: continue
    a, b = str(r['Overlap']).split('/')
    rec_bg.append(dict(term=clean(r['Term']), cat=LIB2CAT[r['Gene_set']],
                      adjp=r['Adjusted P-value'], count=int(a), setsize=int(b)))
draw(rec_bg, 'Map BG enrichment — basal-ganglia brain–behaviour coupling', 'Figure8b_lollipop_unified')
