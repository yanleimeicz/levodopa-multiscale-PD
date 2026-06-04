"""
Multimodal CPM at 450 ROI — 5 UPDRS-III symptom domains (per Methods).
Features: ΔFC (OFF-ON) restricted to NBS-450 PDON_vs_HC pos T3.0 edges; ΔALFF, ΔReHo (Schaefer 400).
Negative-network CPM (p<0.01), simple-average fusion. LOO r + 1000-perm + 100x5fold.
"""
import os, time, numpy as np, pandas as pd, nibabel as nib
from pathlib import Path
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from joblib import Parallel, delayed
os.environ['OMP_NUM_THREADS']='1'; os.environ['MKL_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'

WORK = Path('E:/Challenge_Dopa/Stage3_workdir'); os.chdir(WORK)
FC = WORK/'fc_analysis_450'/'fc_matrices'
NBSf = list((WORK/'fc_analysis_450'/'nbs_results_strict').glob('NBS_PDON_vs_HC_pos_T3.0*edges.csv'))
ALFF = WORK/'normalized_metrics_lenient'/'alff_z'; REHO = WORK/'normalized_metrics_lenient'/'reho_z'
SCH = WORK/'atlas'/'Schaefer2018_400Parcels_7Networks_order_64k.dlabel.nii'
OUT = WORK/'individual_prediction_450_strict'; OUT.mkdir(exist_ok=True)
n_rois=450; iu=np.triu_indices(n_rois,k=1)
TARGETS={'total':'UPDRS_III_improvement_rate','tremor':'tremor_improvement_rate',
         'rigidity':'rigidity_improvement_rate','bradykinesia':'bradykinesia_improvement_rate',
         'axial':'axial_improvement_rate'}

try:
    from qc_config import get_clean_master
    master,_=get_clean_master('strict')
except Exception:
    master=pd.read_csv(WORK/'Clinical data'/'master_clinical_imaging.csv')
wide=pd.read_csv(WORK/'Clinical data'/'master_clinical_wide.csv')

# pairs with both OFF & ON FC
pd_off=master[(master.group=='PD')&(master.session=='OFF')].set_index('pair_id')
pd_on=master[(master.group=='PD')&(master.session=='ON')].set_index('pair_id')
pairs=[p for p in pd_off.index if p in pd_on.index]

sch=nib.load(str(SCH)).get_fdata().squeeze().astype(int)
def parc(f):
    d=nib.load(str(f)).get_fdata().squeeze(); out=np.full(400,np.nan)
    for r in range(1,401):
        m=sch==r
        if m.sum()>0: out[r-1]=d[m[:len(d)]].mean() if len(d)<len(m) else d[m].mean()
    return out

dfc=[]; dalff=[]; dreho=[]; keep=[]
for p in pairs:
    bo=pd_off.loc[p,'bids_id']; bn=pd_on.loc[p,'bids_id']
    ffo=FC/f'{bo}_fc.npy'; ffn=FC/f'{bn}_fc.npy'
    ao=ALFF/f'{bo}_alff_z.dscalar.nii'; an=ALFF/f'{bn}_alff_z.dscalar.nii'
    ro=REHO/f'{bo}_reho_z.dscalar.nii'; rn=REHO/f'{bn}_reho_z.dscalar.nii'
    if not all(x.exists() for x in [ffo,ffn,ao,an,ro,rn]): keep.append(False); dfc.append(None); dalff.append(None); dreho.append(None); continue
    dfc.append((np.load(ffo)-np.load(ffn))[iu[0],iu[1]])
    dalff.append(parc(ao)-parc(an)); dreho.append(parc(ro)-parc(rn)); keep.append(True)
keep=np.array(keep); pairs=[p for p,k in zip(pairs,keep) if k]
X_FC_full=np.array([x for x,k in zip(dfc,keep) if k])
X_ALFF=np.array([x for x,k in zip(dalff,keep) if k])
X_ReHo=np.array([x for x,k in zip(dreho,keep) if k])
print('pairs:',len(pairs),'FC',X_FC_full.shape,'ALFF',X_ALFF.shape)

# NBS edge subset
edges=pd.read_csv(NBSf[0]); nbs_idx=[]
for _,e in edges.iterrows():
    i,j=int(e['roi_i'])-1,int(e['roi_j'])-1
    if i>j: i,j=j,i
    loc=np.where((iu[0]==i)&(iu[1]==j))[0]
    if len(loc): nbs_idx.append(loc[0])
nbs_idx=np.array(nbs_idx); X_FC=X_FC_full[:,nbs_idx]
print('NBS edges used:',len(nbs_idx))

def cpm_neg(Xtr,Xte,ytr,p_thresh=0.01):
    Xc=Xtr-Xtr.mean(0); yc=ytr-ytr.mean()
    r=(Xc*yc[:,None]).mean(0)/((Xtr.std(0,ddof=1)+1e-10)*(ytr.std(ddof=1)+1e-10))
    n=len(ytr); t=r*np.sqrt((n-2)/np.maximum(1-r**2,1e-10))
    p=2*(1-stats.t.cdf(np.abs(t),df=n-2)); mask=(r<0)&(p<p_thresh)
    if mask.sum()>0:
        a=Xtr[:,mask].sum(1); b=Xte[:,mask].sum(1)
        m=LinearRegression().fit(a.reshape(-1,1),ytr); return m.predict(b.reshape(-1,1))
    return np.full(len(Xte),ytr.mean())

def loo_multi(y):
    n=len(y); pred=np.zeros(n)
    for te in range(n):
        tr=np.setdiff1d(np.arange(n),te)
        yf=cpm_neg(X_FC[tr],X_FC[te:te+1],y[tr])
        ya=cpm_neg(X_ALFF[tr],X_ALFF[te:te+1],y[tr])
        yr=cpm_neg(X_ReHo[tr],X_ReHo[te:te+1],y[tr])
        pred[te]=(yf+ya+yr)/3
    return stats.pearsonr(y,pred)[0]

def one_5fold(rep,y):
    kf=KFold(5,shuffle=True,random_state=rep); pred=np.zeros(len(y))
    for tr,te in kf.split(X_FC):
        pred[te]=(cpm_neg(X_FC[tr],X_FC[te],y[tr])+cpm_neg(X_ALFF[tr],X_ALFF[te],y[tr])+cpm_neg(X_ReHo[tr],X_ReHo[te],y[tr]))/3
    return stats.pearsonr(y,pred)[0]

rows=[]
for name,col in TARGETS.items():
    yv=np.array([wide[wide.pair_id==p][col].iloc[0] if len(wide[wide.pair_id==p]) else np.nan for p in pairs])
    ok=~np.isnan(yv)
    y=yv[ok]
    Xf,Xa,Xr=X_FC[ok],X_ALFF[ok],X_ReHo[ok]
    # temp swap for closures
    def loo_y(y, Xf=Xf,Xa=Xa,Xr=Xr):
        n=len(y); pred=np.zeros(n)
        for te in range(n):
            tr=np.setdiff1d(np.arange(n),te)
            pred[te]=((cpm_neg(Xf[tr],Xf[te:te+1],y[tr])+cpm_neg(Xa[tr],Xa[te:te+1],y[tr])+cpm_neg(Xr[tr],Xr[te:te+1],y[tr]))/3)[0]
        return stats.pearsonr(y,pred)[0]
    r_loo=loo_y(y)
    rperm=np.array(Parallel(n_jobs=30)(delayed(loo_y)(np.random.RandomState(k).permutation(y)) for k in range(1000)))
    p_perm=(rperm>=r_loo).mean()
    def f5(rep, Xf=Xf,Xa=Xa,Xr=Xr,y=y):
        kf=KFold(5,shuffle=True,random_state=rep); pred=np.zeros(len(y))
        for tr,te in kf.split(Xf):
            pred[te]=(cpm_neg(Xf[tr],Xf[te],y[tr])+cpm_neg(Xa[tr],Xa[te],y[tr])+cpm_neg(Xr[tr],Xr[te],y[tr]))/3
        return stats.pearsonr(y,pred)[0]
    r5=np.array(Parallel(n_jobs=30)(delayed(f5)(rep) for rep in range(100)))
    rows.append(dict(domain=name,n=int(ok.sum()),LOO_r=round(r_loo,3),perm_p=round(float(p_perm),3),
        fold5_mean=round(float(r5.mean()),3),fold5_ci_low=round(float(np.percentile(r5,2.5)),3),
        fold5_ci_high=round(float(np.percentile(r5,97.5)),3),fold5_pct_pos=round(float((r5>0).mean()*100),1)))
    print(rows[-1],flush=True)
res=pd.DataFrame(rows); res.to_csv(OUT/'symptom_prediction_summary_450.csv',index=False)
print('\nSAVED symptom_prediction_summary_450.csv'); print(res.to_string(index=False))
