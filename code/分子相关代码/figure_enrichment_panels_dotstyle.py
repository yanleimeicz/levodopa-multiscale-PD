"""
Fig 7c / Fig 8b — enrichment panels in the FigureS_enrichment_dotplot (SZ) bubble style
=====================================================================
单基因列表的 dotplot: y=条目, x=-log10(adj P), 点大小=基因数,
点颜色=-log10(adj P) (OrRd), 左侧类别色块, 右侧 colorbar/Genes/Category 三段图例。
与 FigureS_enrichment_dotplot / Figure 5 同字体同配色。
输出: 作图/Juspace/Figure7c_dotstyle.{pdf,png}, Figure8b_dotstyle.{pdf,png}
"""
import pandas as pd, numpy as np, re
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from pathlib import Path

WORK = Path('E:/Challenge_Dopa/Stage3_workdir')
ENR = WORK/'ahba_results'/'enrichment'
BG = WORK/'ahba_results_basalganglia'/'enrichr_BG_behavior_r_positive'/'Enrichr.human.enrichr.reports.txt'
OUT = WORK/'作图'/'Juspace'

plt.rcParams.update({'font.family':'Arial','font.size':9,'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':0.6})

CAT = {'GO-BP':'#4C72B0','GO-CC':'#55A868','GO-MF':'#C44E52','KEGG':'#8172B3'}
CATNAME = {'GO-BP':'GO Biological Process','GO-CC':'GO Cellular Component',
           'GO-MF':'GO Molecular Function','KEGG':'KEGG Pathway'}
LIB2CAT = {'GO_Biological_Process_2023':'GO-BP','GO_Cellular_Component_2023':'GO-CC',
           'GO_Molecular_Function_2023':'GO-MF','KEGG_2021_Human':'KEGG'}
CMAP = LinearSegmentedColormap.from_list('OrRd', ['#FFF7EC','#FDD49E','#FC8D59','#EF6548','#D7301F','#7F0000'])
BLOCK = ['herpes','diabetic cardiomyopathy','cardiac muscle','non-alcoholic fatty liver',
         'chemical carcinogenesis','prion disease','hypertrophic cardiomyopathy',
         'dilated cardiomyopathy','thermogenesis','coronavirus','salmonella','tuberculosis']

def clean(t): return re.sub(r'\s*\(GO:\d+\)','',t).strip()
def blocked(t): tl=t.lower(); return any(b in tl for b in BLOCK)
def s_from_count(c): return 30 + c*5.5

def panel(records, title, outstem, topn=12):
    df = pd.DataFrame(records)
    df = df[~df['term'].apply(blocked)].sort_values('adjp').head(topn).reset_index(drop=True)
    df['nlp'] = -np.log10(df['adjp'])
    df = df.iloc[::-1].reset_index(drop=True)            # most significant at top
    n = len(df); xmax = df['nlp'].max()
    norm = Normalize(1.0, float(np.ceil(xmax/5)*5))

    fig, ax = plt.subplots(figsize=(7.8, 0.46*n+1.8), facecolor='white')
    for i, r in df.iterrows():
        ax.axhline(i, color='#EEEEEE', lw=0.5, zorder=0)
        ax.scatter(r['nlp'], i, s=s_from_count(r['count']), c=[CMAP(norm(r['nlp']))],
                   edgecolor='black', linewidth=0.45, zorder=3)
    # left category squares (data coords, scaled to xmax)
    sq_w = xmax*0.028
    for i, r in df.iterrows():
        ax.add_patch(Rectangle((-xmax*0.075, i-0.32), sq_w, 0.64, facecolor=CAT[r['cat']],
                     edgecolor='none', clip_on=False, zorder=4))
    ax.axvline(-np.log10(0.05), color='#999999', ls='--', lw=0.8, zorder=1)
    ax.set_yticks(range(n)); ax.set_yticklabels(df['term'], fontsize=9.5, color='black')
    ax.set_ylim(-0.7, n-0.3); ax.set_xlim(-xmax*0.10, xmax*1.12)
    ax.set_xlabel(r'$-\log_{10}$(adjusted $P$)', fontsize=10)
    for sp in ['top','right','left']: ax.spines[sp].set_visible(False)
    ax.tick_params(axis='y', length=0); ax.tick_params(axis='x', width=0.6)
    ax.set_title(title, fontsize=11, fontweight='bold', pad=10, loc='left')

    fig.subplots_adjust(left=0.34, right=0.80, top=0.90, bottom=0.12)
    sm = ScalarMappable(cmap=CMAP, norm=norm); sm.set_array([])
    cax = fig.add_axes([0.84, 0.58, 0.020, 0.28]); cb = fig.colorbar(sm, cax=cax)
    cb.set_label(r'$-\log_{10}$(adjusted $P$)', fontsize=9)
    cb.ax.tick_params(labelsize=8, width=0.5); cb.outline.set_linewidth(0.5)
    sizes=[10,30,50] if df['count'].max()>30 else [5,10,20]
    sh=[Line2D([0],[0],marker='o',color='w',markerfacecolor='#BDBDBD',markeredgecolor='black',
        markeredgewidth=0.4,markersize=np.sqrt(s_from_count(v)),label=str(v)) for v in sizes]
    fig.legend(handles=sh, title='Genes', loc='upper left', bbox_to_anchor=(0.83,0.50),
               frameon=False, fontsize=8, title_fontsize=8.5, labelspacing=1.3, borderpad=0.5)
    cats=[c for c in CAT if c in set(df['cat'])]
    ch=[Line2D([0],[0],marker='s',color='w',markerfacecolor=CAT[c],markersize=8,label=CATNAME[c]) for c in cats]
    fig.legend(handles=ch, title='Category', loc='upper left', bbox_to_anchor=(0.83,0.27),
               frameon=False, fontsize=8, title_fontsize=8.5)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT/f'{outstem}.pdf', dpi=300, facecolor='white', bbox_inches='tight')
    fig.savefig(OUT/f'{outstem}.png', dpi=300, facecolor='white', bbox_inches='tight')
    plt.close(fig); print('saved', outstem, '| terms', n)

# cortex Map E (E_neg)
rec_e=[]
for lib in ['GO_BP','GO_CC','GO_MF','KEGG']:
    d=pd.read_csv(ENR/f'enrich_E_neg_{lib}.csv'); d=d[d['Adjusted P-value']<0.05]
    for _,r in d.iterrows():
        a,b=str(r['Overlap']).split('/')
        rec_e.append(dict(term=clean(r['Term']),cat=LIB2CAT[r['Gene_set']],adjp=r['Adjusted P-value'],count=int(a)))
panel(rec_e, 'Map E enrichment — cortical brain–behaviour coupling', 'Figure7c_dotstyle')

# BG positive
bg=pd.read_csv(BG, sep='\t'); bg=bg[bg['Adjusted P-value']<0.05]
rec_bg=[]
for _,r in bg.iterrows():
    if r['Gene_set'] not in LIB2CAT: continue
    a,b=str(r['Overlap']).split('/')
    rec_bg.append(dict(term=clean(r['Term']),cat=LIB2CAT[r['Gene_set']],adjp=r['Adjusted P-value'],count=int(a)))
panel(rec_bg, 'Map BG enrichment — basal-ganglia brain–behaviour coupling', 'Figure8b_dotstyle')
