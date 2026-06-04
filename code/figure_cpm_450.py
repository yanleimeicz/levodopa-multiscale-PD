"""Figure 6 (CPM) redrawn at 450 ROI — 5-domain multimodal prediction.
Panel a: forest of LOO r + 5-fold mean/CI + perm-p stars; b: bradykinesia LOO scatter; c: %positive 5-fold."""
import os, numpy as np, pandas as pd, nibabel as nib
from pathlib import Path
from scipy import stats
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
os.environ['OMP_NUM_THREADS']='1'
WORK=Path('E:/Challenge_Dopa/Stage3_workdir'); os.chdir(WORK)
FC=WORK/'fc_analysis_450'/'fc_matrices'
NBSf=list((WORK/'fc_analysis_450'/'nbs_results').glob('NBS_PDON_vs_HC_pos_T3.0*edges.csv'))
ALFF=WORK/'normalized_metrics_lenient'/'alff_z'; REHO=WORK/'normalized_metrics_lenient'/'reho_z'
SCH=WORK/'atlas'/'Schaefer2018_400Parcels_7Networks_order_64k.dlabel.nii'
OUT=WORK/'作图'/'Juspace'; OUT.mkdir(parents=True,exist_ok=True)
n_rois=450; iu=np.triu_indices(n_rois,k=1)
plt.rcParams.update({'font.family':'Arial','font.size':9,'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':0.6})
TARGETS=[('total','UPDRS_III_improvement_rate'),('tremor','tremor_improvement_rate'),
         ('rigidity','rigidity_improvement_rate'),('bradykinesia','bradykinesia_improvement_rate'),
         ('axial','axial_improvement_rate')]
try:
    from qc_config import get_clean_master; master,_=get_clean_master('lenient')
except Exception: master=pd.read_csv(WORK/'Clinical data'/'master_clinical_imaging.csv')
wide=pd.read_csv(WORK/'Clinical data'/'master_clinical_wide.csv')
po=master[(master.group=='PD')&(master.session=='OFF')].set_index('pair_id')
pn=master[(master.group=='PD')&(master.session=='ON')].set_index('pair_id')
pairs=[p for p in po.index if p in pn.index]
sch=nib.load(str(SCH)).get_fdata().squeeze().astype(int)
def parc(f):
    dd=nib.load(str(f)).get_fdata().squeeze(); o=np.full(400,np.nan)
    for r in range(1,401):
        m=sch==r
        if m.sum()>0: o[r-1]=dd[m].mean()
    return o
dfc=[];dal=[];dre=[];keep=[]
for p in pairs:
    bo=po.loc[p,'bids_id']; bn=pn.loc[p,'bids_id']
    fs=[FC/f'{bo}_fc.npy',FC/f'{bn}_fc.npy',ALFF/f'{bo}_alff_z.dscalar.nii',ALFF/f'{bn}_alff_z.dscalar.nii',REHO/f'{bo}_reho_z.dscalar.nii',REHO/f'{bn}_reho_z.dscalar.nii']
    if not all(x.exists() for x in fs): keep.append(False); continue
    dfc.append((np.load(fs[0])-np.load(fs[1]))[iu]); dal.append(parc(fs[2])-parc(fs[3])); dre.append(parc(fs[4])-parc(fs[5])); keep.append(True)
pairs=[p for p,k in zip(pairs,keep) if k]
Xfc=np.array(dfc); Xal=np.array(dal); Xre=np.array(dre)
edges=pd.read_csv(NBSf[0]); nidx=[]
for _,e in edges.iterrows():
    i,j=int(e['roi_i'])-1,int(e['roi_j'])-1
    if i>j: i,j=j,i
    loc=np.where((iu[0]==i)&(iu[1]==j))[0]
    if len(loc): nidx.append(loc[0])
Xfc=Xfc[:,np.array(nidx)]
def cpm_neg(Xtr,Xte,ytr,pt=0.01):
    Xc=Xtr-Xtr.mean(0); yc=ytr-ytr.mean()
    r=(Xc*yc[:,None]).mean(0)/((Xtr.std(0,ddof=1)+1e-10)*(ytr.std(ddof=1)+1e-10))
    n=len(ytr); t=r*np.sqrt((n-2)/np.maximum(1-r**2,1e-10)); pp=2*(1-stats.t.cdf(np.abs(t),df=n-2))
    mask=(r<0)&(pp<pt)
    if mask.sum()>0:
        a=Xtr[:,mask].sum(1); b=Xte[:,mask].sum(1)
        return LinearRegression().fit(a.reshape(-1,1),ytr).predict(b.reshape(-1,1))
    return np.full(len(Xte),ytr.mean())
def loo_pred(Xf,Xa,Xr,y):
    n=len(y); pred=np.zeros(n)
    for te in range(n):
        tr=np.setdiff1d(np.arange(n),te)
        pred[te]=((cpm_neg(Xf[tr],Xf[te:te+1],y[tr])+cpm_neg(Xa[tr],Xa[te:te+1],y[tr])+cpm_neg(Xr[tr],Xr[te:te+1],y[tr]))/3)[0]
    return pred
summ=pd.read_csv(WORK/'individual_prediction_450'/'symptom_prediction_summary_450.csv').set_index('domain')
preds={}
for name,col in TARGETS:
    yv=np.array([wide[wide.pair_id==p][col].iloc[0] if len(wide[wide.pair_id==p]) else np.nan for p in pairs])
    ok=~np.isnan(yv); y=yv[ok]
    preds[name]=(y,loo_pred(Xfc[ok],Xal[ok],Xre[ok],y))

# ---------- figure ----------
order=['bradykinesia','rigidity','total','tremor','axial']
COL={'bradykinesia':'#C0392B','rigidity':'#E67E22','total':'#7F8C8D','tremor':'#2980B9','axial':'#16A085'}
fig=plt.figure(figsize=(13,4.2),facecolor='white')
gs=fig.add_gridspec(1,3,width_ratios=[1.15,1,1],wspace=0.38,left=0.08,right=0.97,top=0.88,bottom=0.16)

# (a) forest: LOO r dot + 5fold mean/CI error bar
axa=fig.add_subplot(gs[0]); ys=np.arange(len(order))[::-1]
for k,dom in enumerate(order):
    yy=ys[k]; rloo=summ.loc[dom,'LOO_r']; m=summ.loc[dom,'fold5_mean']
    lo=summ.loc[dom,'fold5_ci_low']; hi=summ.loc[dom,'fold5_ci_high']; pp=summ.loc[dom,'perm_p']
    axa.plot([lo,hi],[yy,yy],color=COL[dom],lw=2,alpha=0.5,zorder=1)
    axa.scatter(m,yy,s=30,color=COL[dom],edgecolor='k',lw=0.4,zorder=2,marker='s')
    axa.scatter(rloo,yy,s=80,color=COL[dom],edgecolor='k',lw=0.6,zorder=3)
    star='*' if pp<0.05 else ''
    axa.text(rloo,yy+0.22,f'r={rloo:+.2f}{(" P=%.3f"%pp)}{star}',ha='center',va='bottom',fontsize=8)
axa.axvline(0,color='#888',lw=0.8,ls='--')
axa.set_yticks(ys); axa.set_yticklabels([d.capitalize() for d in order],fontsize=10)
axa.set_xlabel('Prediction accuracy (r)',fontsize=10); axa.set_xlim(-0.7,0.6); axa.set_ylim(-0.6,4.85)
axa.set_title('a   Symptom-specific prediction',fontsize=11,fontweight='bold',loc='left',pad=12)
axa.spines[['top','right']].set_visible(False)
axa.text(0.98,0.04,'● LOO r   ■ 5-fold mean±95% CI',transform=axa.transAxes,ha='right',fontsize=7.5,color='dimgray')

# (b) bradykinesia scatter
axb=fig.add_subplot(gs[1]); y,pr=preds['bradykinesia']; r=summ.loc['bradykinesia','LOO_r']; pp=summ.loc['bradykinesia','perm_p']
axb.scatter(y,pr,s=34,color=COL['bradykinesia'],edgecolor='k',lw=0.4,alpha=0.85)
b=np.polyfit(y,pr,1); xs=np.array([y.min(),y.max()]); axb.plot(xs,b[0]*xs+b[1],color='k',lw=1)
axb.set_xlabel('Observed improvement',fontsize=10); axb.set_ylabel('Predicted',fontsize=10)
axb.set_title('b   Bradykinesia (LOO)',fontsize=11,fontweight='bold',loc='left')
axb.text(0.04,0.94,f'r = {r:+.2f}\nP$_{{perm}}$ = {pp:.3f}',transform=axb.transAxes,va='top',fontsize=9)
axb.spines[['top','right']].set_visible(False)

# (c) %positive 5-fold
axc=fig.add_subplot(gs[2]); xs2=np.arange(len(order))
vals=[summ.loc[d,'fold5_pct_pos'] for d in order]
axc.bar(xs2,vals,color=[COL[d] for d in order],alpha=0.85,edgecolor='k',lw=0.5)
axc.axhline(50,color='#888',lw=0.8,ls='--')
axc.set_xticks(xs2); axc.set_xticklabels([d.capitalize() for d in order],rotation=30,ha='right',fontsize=9)
axc.set_ylabel('5-fold repeats positive (%)',fontsize=10); axc.set_ylim(0,100)
axc.set_title('c   Stability',fontsize=11,fontweight='bold',loc='left')
axc.spines[['top','right']].set_visible(False)

fig.savefig(OUT/'Figure6_CPM_450.pdf',dpi=300,facecolor='white',bbox_inches='tight')
fig.savefig(OUT/'Figure6_CPM_450.png',dpi=300,facecolor='white',bbox_inches='tight')
print('saved Figure6_CPM_450; brady r=',round(summ.loc['bradykinesia','LOO_r'],3))
