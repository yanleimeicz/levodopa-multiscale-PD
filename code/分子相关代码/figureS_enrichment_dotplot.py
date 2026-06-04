"""
Supplementary Figure — GO/KEGG enrichment dot-matrix (Nature-style)
=====================================================================
气泡矩阵: 行=富集条目, 列=6个基因列表(B/C/E × pos/neg);
点大小 = 富集基因数, 点颜色 = -log10(adjusted p); 左侧色块=本体类别。
按显著性排序(线粒体居顶), 删除 herpes 伪影, Arial。
输出: 作图/Juspace/FigureS_enrichment_dotplot.{pdf,png}
"""
import pandas as pd, numpy as np, re
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from pathlib import Path

WORK = Path('E:/Challenge_Dopa/Stage3_workdir')
OUT = WORK/'作图'/'Juspace'
agg = pd.read_csv(WORK/'ahba_results'/'enrichment'/'_agg_for_fig.csv')
agg = agg[~agg.term.str.contains('Herpes', case=False)]  # drop Enrichr artefact term

plt.rcParams.update({'font.family':'Arial','font.size':9,'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':0.6})

lists = ['B_pos','B_neg','C_pos','C_neg','E_pos','E_neg']
col_idx = {L:i for i,L in enumerate(lists)}
TOPN = 4
# select display terms = union of top-N (by adjp) per list
sel = set()
for L in lists:
    sel |= set(agg[agg.glist==L].nsmallest(TOPN,'adjp')['term'])
agg = agg[agg.term.isin(sel)].copy()
agg['nlp'] = -np.log10(agg['adjp'])

# each term: primary ontology (from its most significant occurrence) + max significance for ordering
term_cat, term_max = {}, {}
for t,g in agg.groupby('term'):
    r = g.loc[g.adjp.idxmin()]
    term_cat[t] = r['lib']; term_max[t] = g['nlp'].max()
terms = sorted(term_cat, key=lambda t: term_max[t])  # ascending -> plotted bottom..top; highest at top

CAT_COLORS = {'GO-BP':'#4C72B0','GO-CC':'#55A868','GO-MF':'#C44E52','KEGG':'#8172B3'}
cmap = LinearSegmentedColormap.from_list('OrRd', ['#FFF7EC','#FDD49E','#FC8D59','#EF6548','#D7301F','#7F0000'])
vmax = float(np.ceil(agg['nlp'].max()/5)*5)
norm = Normalize(1.0, vmax)
row_idx = {t:i for i,t in enumerate(terms)}

fig, ax = plt.subplots(figsize=(7.6, 0.42*len(terms)+2.2), facecolor='white')

# subtle row guide lines
for i in range(len(terms)):
    ax.axhline(i, color='#EEEEEE', lw=0.5, zorder=0)

def s_from_count(c): return 18 + c*7.5  # marker area

for _, r in agg.iterrows():
    ax.scatter(col_idx[r.glist], row_idx[r.term], s=s_from_count(r['count']),
               c=[cmap(norm(r['nlp']))], edgecolor='black', linewidth=0.4, zorder=3)

# left ontology color squares
for t in terms:
    ax.add_patch(Rectangle((-0.92, row_idx[t]-0.32), 0.28, 0.64,
                 facecolor=CAT_COLORS[term_cat[t]], edgecolor='none', clip_on=False, zorder=4))

ax.set_yticks(range(len(terms)))
ax.set_yticklabels(terms, fontsize=8.5)
ax.set_xticks(range(6))
ax.set_xticklabels(['+','−','+','−','+','−'], fontsize=11, fontweight='bold')
ax.set_xlim(-1.0, 5.6); ax.set_ylim(-0.7, len(terms)+1.6)
ax.tick_params(length=0)
for sp in ax.spines.values(): sp.set_visible(False)

# group headers above columns
groups = [('Map B\nΔFC degree',0.5),('Map C\nNBS topology',2.5),('Map E\nbrain–behaviour',4.5)]
ytop = len(terms)-0.2
for lab,xc in groups:
    ax.text(xc, ytop+1.05, lab, ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax.plot([xc-0.45, xc+0.45], [ytop+0.65, ytop+0.65], color='black', lw=0.9, clip_on=False)

fig.subplots_adjust(left=0.30, right=0.80, top=0.93, bottom=0.06)

# colorbar (-log10 adj p) — fixed figure position, upper right
sm = ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
cax = fig.add_axes([0.84, 0.60, 0.020, 0.28])
cb = fig.colorbar(sm, cax=cax)
cb.set_label('$-\\log_{10}$(adjusted $P$)', fontsize=9)
cb.ax.tick_params(labelsize=8, width=0.5); cb.outline.set_linewidth(0.5)

# size legend — middle right
size_vals=[10,30,50]
handles=[Line2D([0],[0], marker='o', color='w', markerfacecolor='#BDBDBD', markeredgecolor='black',
                markeredgewidth=0.4, markersize=np.sqrt(s_from_count(v)), label=f'{v}') for v in size_vals]
leg1=fig.legend(handles=handles, title='Genes', loc='upper left', bbox_to_anchor=(0.83,0.50),
               frameon=False, fontsize=8, title_fontsize=8.5, labelspacing=1.4, borderpad=0.5)
# category legend — lower right
cat_handles=[Line2D([0],[0], marker='s', color='w', markerfacecolor=c, markersize=8, label=k)
             for k,c in CAT_COLORS.items()]
fig.legend(handles=cat_handles, title='Category', loc='upper left', bbox_to_anchor=(0.83,0.27),
          frameon=False, fontsize=8, title_fontsize=8.5)

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT/'FigureS_enrichment_dotplot.pdf', dpi=300, facecolor='white', bbox_inches='tight')
fig.savefig(OUT/'FigureS_enrichment_dotplot.png', dpi=300, facecolor='white', bbox_inches='tight')
print('saved', OUT/'FigureS_enrichment_dotplot.pdf', '| terms:', len(terms))
