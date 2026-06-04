"""
Combined enrichment figure (cortex + basal ganglia) — SZ bubble style
=====================================================================
panel a = cortex Map E enrichment; panel b = basal-ganglia Map BG enrichment.
两 panel 各自 colorbar(量程不同), 共用 Genes / Category 图例。
输出: 作图/Juspace/Figure_enrichment_combined.{pdf,png}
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

def load_cortex():
    rec=[]
    for lib in ['GO_BP','GO_CC','GO_MF','KEGG']:
        d=pd.read_csv(ENR/f'enrich_E_neg_{lib}.csv'); d=d[d['Adjusted P-value']<0.05]
        for _,r in d.iterrows():
            a,_=str(r['Overlap']).split('/')
            rec.append(dict(term=clean(r['Term']),cat=LIB2CAT[r['Gene_set']],adjp=r['Adjusted P-value'],count=int(a)))
    return rec
def load_bg():
    bg=pd.read_csv(BG, sep='\t'); bg=bg[bg['Adjusted P-value']<0.05]; rec=[]
    for _,r in bg.iterrows():
        if r['Gene_set'] not in LIB2CAT: continue
        a,_=str(r['Overlap']).split('/')
        rec.append(dict(term=clean(r['Term']),cat=LIB2CAT[r['Gene_set']],adjp=r['Adjusted P-value'],count=int(a)))
    return rec

def prep(rec, topn=12):
    df=pd.DataFrame(rec); df=df[~df['term'].apply(blocked)].sort_values('adjp').head(topn).reset_index(drop=True)
    df['nlp']=-np.log10(df['adjp']); return df.iloc[::-1].reset_index(drop=True)

dfa=prep(load_cortex()); dfb=prep(load_bg())

fig=plt.figure(figsize=(9.6, 10.4), facecolor='white')
# panel axes + colorbars (figure coords)
ax_a=fig.add_axes([0.36, 0.565, 0.44, 0.375])
ax_b=fig.add_axes([0.36, 0.075, 0.44, 0.375])
cax_a=fig.add_axes([0.815, 0.635, 0.014, 0.23])
cax_b=fig.add_axes([0.815, 0.145, 0.014, 0.23])

def draw(ax, cax, df, title, letter):
    n=len(df); xmax=df['nlp'].max(); norm=Normalize(1.0, float(np.ceil(xmax/5)*5))
    for i,r in df.iterrows():
        ax.axhline(i, color='#EEEEEE', lw=0.5, zorder=0)
        ax.scatter(r['nlp'], i, s=s_from_count(r['count']), c=[CMAP(norm(r['nlp']))],
                   edgecolor='black', linewidth=0.45, zorder=3)
    sq=xmax*0.028
    for i,r in df.iterrows():
        ax.add_patch(Rectangle((-xmax*0.075, i-0.32), sq, 0.64, facecolor=CAT[r['cat']],
                     edgecolor='none', clip_on=False, zorder=4))
    ax.axvline(-np.log10(0.05), color='#999999', ls='--', lw=0.8, zorder=1)
    ax.set_yticks(range(n)); ax.set_yticklabels(df['term'], fontsize=9, color='black')
    ax.set_ylim(-0.7, n-0.3); ax.set_xlim(-xmax*0.10, xmax*1.12)
    ax.set_xlabel(r'$-\log_{10}$(adjusted $P$)', fontsize=10)
    for sp in ['top','right','left']: ax.spines[sp].set_visible(False)
    ax.tick_params(axis='y', length=0); ax.tick_params(axis='x', width=0.6)
    ax.set_title(title, fontsize=10.5, fontweight='bold', pad=8, loc='left')
    ax.text(-0.42, 1.04, letter, transform=ax.transAxes, fontsize=16, fontweight='bold', va='bottom', ha='right')
    sm=ScalarMappable(cmap=CMAP, norm=norm); sm.set_array([])
    cb=fig.colorbar(sm, cax=cax); cb.set_label(r'$-\log_{10}$(adj $P$)', fontsize=8.5)
    cb.ax.tick_params(labelsize=7.5, width=0.5); cb.outline.set_linewidth(0.5)

draw(ax_a, cax_a, dfa, 'Map E — cortical brain–behaviour coupling', 'a')
draw(ax_b, cax_b, dfb, 'Map BG — basal-ganglia brain–behaviour coupling', 'b')

# shared legends (right side)
sh=[Line2D([0],[0],marker='o',color='w',markerfacecolor='#BDBDBD',markeredgecolor='black',
    markeredgewidth=0.4,markersize=np.sqrt(s_from_count(v)),label=str(v)) for v in [10,30,50]]
fig.legend(handles=sh, title='Genes', loc='upper left', bbox_to_anchor=(0.875,0.78),
           frameon=False, fontsize=8, title_fontsize=8.5, labelspacing=1.3, borderpad=0.5)
ch=[Line2D([0],[0],marker='s',color='w',markerfacecolor=CAT[c],markersize=8,label=CATNAME[c]) for c in CAT]
fig.legend(handles=ch, title='Category', loc='upper left', bbox_to_anchor=(0.875,0.40),
           frameon=False, fontsize=8, title_fontsize=8.5)

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT/'Figure_enrichment_combined.pdf', dpi=300, facecolor='white', bbox_inches='tight')
fig.savefig(OUT/'Figure_enrichment_combined.png', dpi=300, facecolor='white', bbox_inches='tight')
print('saved Figure_enrichment_combined | a:',len(dfa),'b:',len(dfb))
