# -*- coding: utf-8 -*-
"""Figure 5 (合并 JuSpace + 转录组富集):
 step1 渲染富集横图 e 皮层 | f 基底节 (共享图例);
 step2 把 Figure5_combined_v7(分子 a-d) 与富集横图按等宽堆叠 -> Figure5_molecular_combined。全黑字。"""
import pandas as pd, numpy as np, re, fitz, os
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from pathlib import Path

W = Path('E:/Challenge_Dopa/Stage3_workdir'); os.chdir(W)
ENR = W/'ahba_results'/'enrichment'
BGF = W/'ahba_results_basalganglia'/'enrichr_BG_behavior_r_positive'/'Enrichr.human.enrichr.reports.txt'
OUT = W/'作图'/'Juspace'
plt.rcParams.update({'font.family':'Arial','font.size':9.5,'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':0.7})

CAT={'GO-BP':'#4C72B0','GO-CC':'#55A868','GO-MF':'#C44E52','KEGG':'#8172B3'}
CATNAME={'GO-BP':'GO Biological Process','GO-CC':'GO Cellular Component','GO-MF':'GO Molecular Function','KEGG':'KEGG Pathway'}
LIB2CAT={'GO_Biological_Process_2023':'GO-BP','GO_Cellular_Component_2023':'GO-CC','GO_Molecular_Function_2023':'GO-MF','KEGG_2021_Human':'KEGG'}
DOTCMAP=LinearSegmentedColormap.from_list('OrRd',['#FFF7EC','#FDD49E','#FC8D59','#EF6548','#D7301F','#7F0000'])
BLOCK=['herpes','diabetic cardiomyopathy','cardiac muscle','non-alcoholic fatty liver','chemical carcinogenesis',
       'prion disease','hypertrophic cardiomyopathy','dilated cardiomyopathy','thermogenesis','coronavirus','salmonella','tuberculosis']
def clean(t): return re.sub(r'\s*\(GO:\d+\)','',t).strip()
def blocked(t): tl=t.lower(); return any(b in tl for b in BLOCK)
def s_from_count(c): return 26+c*5.0
def load_E():
    rec=[]
    for lib in ['GO_BP','GO_CC','GO_MF','KEGG']:
        d=pd.read_csv(ENR/f'enrich_E_neg_{lib}.csv'); d=d[d['Adjusted P-value']<0.05]
        for _,r in d.iterrows():
            a,_=str(r['Overlap']).split('/'); rec.append(dict(term=clean(r['Term']),cat=LIB2CAT[r['Gene_set']],adjp=r['Adjusted P-value'],count=int(a)))
    return rec
def load_BG():
    bg=pd.read_csv(BGF,sep='\t'); bg=bg[bg['Adjusted P-value']<0.05]; rec=[]
    for _,r in bg.iterrows():
        if r['Gene_set'] not in LIB2CAT: continue
        a,_=str(r['Overlap']).split('/'); rec.append(dict(term=clean(r['Term']),cat=LIB2CAT[r['Gene_set']],adjp=r['Adjusted P-value'],count=int(a)))
    return rec

# ============ STEP 1: 富集横图 e | f ============
fig=plt.figure(figsize=(15,6.0),facecolor='white')
gs=GridSpec(1,2,figure=fig,wspace=0.95,left=0.235,right=0.90,top=0.90,bottom=0.20)
LBL=dict(fontsize=20,fontweight='bold',color='black',va='bottom',ha='right')
def draw_dot(ax,records,title,letter,topn=11):
    df=pd.DataFrame(records); df=df[~df['term'].apply(blocked)].sort_values('adjp').head(topn).reset_index(drop=True)
    df['nlp']=-np.log10(df['adjp']); df=df.iloc[::-1].reset_index(drop=True)
    n=len(df); xmax=df['nlp'].max(); norm=Normalize(1.0,float(np.ceil(xmax/5)*5))
    for i,r in df.iterrows():
        ax.axhline(i,color='#EEEEEE',lw=0.5,zorder=0)
        ax.scatter(r['nlp'],i,s=s_from_count(r['count']),c=[DOTCMAP(norm(r['nlp']))],edgecolor='black',linewidth=0.45,zorder=3)
    sqw=xmax*0.030
    for i,r in df.iterrows():
        ax.add_patch(Rectangle((-xmax*0.085,i-0.32),sqw,0.64,facecolor=CAT[r['cat']],edgecolor='none',clip_on=False,zorder=4))
    ax.axvline(-np.log10(0.05),color='#999999',ls='--',lw=0.8,zorder=1)
    ax.set_yticks(range(n)); ax.set_yticklabels(df['term'],fontsize=9,color='black')
    ax.set_ylim(-0.7,n-0.3); ax.set_xlim(-xmax*0.11,xmax*1.10)
    ax.set_xlabel(r'$-\log_{10}$(adjusted $P$)',fontsize=10.5,color='black')
    for s_ in ['top','right','left']: ax.spines[s_].set_visible(False)
    ax.tick_params(axis='y',length=0); ax.tick_params(axis='x',width=0.6,labelsize=9,color='black')
    ax.set_title(title,fontsize=11.5,fontweight='bold',pad=8,loc='left',color='black')
    ax.text(-0.50,1.05,letter,transform=ax.transAxes,**LBL)
    cax=ax.inset_axes([1.005,0.28,0.030,0.48]); cb=fig.colorbar(ScalarMappable(cmap=DOTCMAP,norm=norm),cax=cax)
    cb.set_label(r'$-\log_{10}$(adj $P$)',fontsize=8.5,color='black'); cb.ax.tick_params(labelsize=7.5); cb.outline.set_linewidth(0.5)
ax_e=fig.add_subplot(gs[0]); draw_dot(ax_e,load_E(),'Cortical enrichment (Map E, brain–behaviour)','e')
ax_f=fig.add_subplot(gs[1]); draw_dot(ax_f,load_BG(),'Basal-ganglia enrichment (Map BG)','f')
ch=[Line2D([0],[0],marker='s',color='w',markerfacecolor=CAT[c],markersize=9,label=CATNAME[c]) for c in CAT]
fig.legend(handles=ch,title='Gene-set library',loc='lower center',bbox_to_anchor=(0.30,0.005),frameon=False,fontsize=9,title_fontsize=9.5,ncol=4)
sh=[Line2D([0],[0],marker='o',color='w',markerfacecolor='#BDBDBD',markeredgecolor='black',markeredgewidth=0.4,markersize=np.sqrt(s_from_count(v)),label=str(v)) for v in [10,30,50]]
fig.legend(handles=sh,title='Overlapping genes',loc='lower center',bbox_to_anchor=(0.78,0.005),frameon=False,fontsize=9,title_fontsize=9.5,ncol=3)
ENRICH_PNG=OUT/'_enrich_efrow.png'
fig.savefig(ENRICH_PNG,dpi=300,facecolor='white',bbox_inches='tight',pad_inches=0.08); plt.close(fig)

# ============ STEP 2: 堆叠 JuSpace(上) + 富集横图(下) ============
def pdf_png_to_arr(path,zoom=3):
    if str(path).endswith('.pdf'):
        pix=fitz.open(str(path))[0].get_pixmap(matrix=fitz.Matrix(zoom,zoom))
        a=np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width,pix.n)
        return a[:,:,:3] if pix.n==4 else a
    return plt.imread(str(path))
jus=pdf_png_to_arr(OUT/'Figure5_combined_v7.pdf',zoom=4)
enr=plt.imread(str(ENRICH_PNG))
r_jus=jus.shape[0]/jus.shape[1]; r_enr=enr.shape[0]/enr.shape[1]
FW=15.0
fig=plt.figure(figsize=(FW, FW*(r_jus+r_enr)+0.2),facecolor='white')
gs=GridSpec(2,1,height_ratios=[r_jus,r_enr],hspace=0.02,figure=fig,left=0.005,right=0.995,top=0.998,bottom=0.002)
for k,im in enumerate([jus,enr]):
    ax=fig.add_subplot(gs[k]); ax.imshow(im); ax.axis('off')
fig.savefig(OUT/'Figure5_molecular_combined.pdf',dpi=300,facecolor='white',bbox_inches='tight',pad_inches=0.05)
fig.savefig(OUT/'Figure5_molecular_combined.png',dpi=150,facecolor='white',bbox_inches='tight',pad_inches=0.05); plt.close(fig)
print('saved Figure5_molecular_combined  r_jus=%.2f r_enr=%.2f'%(r_jus,r_enr))
