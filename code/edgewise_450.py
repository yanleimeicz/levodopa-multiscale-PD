"""Edge-wise brain-behaviour correlation at 450 ROI.
ΔFC = FC(OFF)-FC(ON); Pearson vs UPDRS-III improvement rate (n pairs). Report p<0.001 count vs chance,
top edges with labels, cortico-subcortical edges, network-level DorsAttn<->SalVentAttn."""
import os, numpy as np, pandas as pd
from scipy import stats
from pathlib import Path
WORK=Path('E:/Challenge_Dopa/Stage3_workdir'); os.chdir(WORK)
FC=WORK/'fc_analysis_450'/'fc_matrices'; n_rois=450; iu=np.triu_indices(n_rois,k=1)
cort=pd.read_csv(WORK/'fc_visualization'/'shared'/'roi_metadata.csv').sort_values('roi_id')
s3=[l.strip() for l in open(WORK.parent/'subcortex-master'/'Group-Parcellation'/'3T'/'Subcortex-Only'/'Tian_Subcortex_S3_3T_label.txt') if l.strip()]
lab=list(cort['label'].values[:400])+s3
net=list(cort['network'].values[:400])+['Subcortex']*50
try:
    from qc_config import get_clean_master; master,_=get_clean_master('lenient')
except Exception: master=pd.read_csv(WORK/'Clinical data'/'master_clinical_imaging.csv')
wide=pd.read_csv(WORK/'Clinical data'/'master_clinical_wide.csv')
po=master[(master.group=='PD')&(master.session=='OFF')].set_index('pair_id')
pn=master[(master.group=='PD')&(master.session=='ON')].set_index('pair_id')
pairs=[p for p in po.index if p in pn.index]
dfc=[]; y=[]
for p in pairs:
    fo=FC/f"{po.loc[p,'bids_id']}_fc.npy"; fn=FC/f"{pn.loc[p,'bids_id']}_fc.npy"
    yr=wide[wide.pair_id==p]['UPDRS_III_improvement_rate']
    if not(fo.exists() and fn.exists() and len(yr)): continue
    dfc.append((np.load(fo)-np.load(fn))[iu[0],iu[1]]); y.append(float(yr.iloc[0]))
dfc=np.array(dfc); y=np.array(y); n=len(y)
print('pairs:',n,'edges:',dfc.shape[1])
# Pearson per edge
yc=y-y.mean(); ys=np.sqrt((yc**2).sum())
Xc=dfc-dfc.mean(0); Xs=np.sqrt((Xc**2).sum(0))+1e-12
r=(Xc*yc[:,None]).sum(0)/(Xs*ys)
t=r*np.sqrt((n-2)/np.maximum(1-r**2,1e-12)); p=2*(1-stats.t.cdf(np.abs(t),df=n-2))
n_sig=(p<0.001).sum(); chance=dfc.shape[1]*0.001
print(f"edges p<0.001: {n_sig} (chance {chance:.0f})")
# top 30
order=np.argsort(-np.abs(r))[:30]
def info(e):
    i,j=iu[0][e],iu[1][e]
    return lab[i],net[i],lab[j],net[j],('cortex' if i<400 else 'subcx'),('cortex' if j<400 else 'subcx')
print('\nTOP 30 edges:')
csx=0
for e in order:
    li,ni,lj,nj,ti,tj=info(e)
    cs='*CS*' if (ti!=tj) else ''
    if ti!=tj: csx+=1
    print(f"  r={r[e]:+.3f} p={p[e]:.1e}  {ni}:{li} -- {nj}:{lj} {cs}")
print(f"\ncortico-subcortical in top30: {csx}")
# network-level DorsAttn <-> SalVentAttn (cortical edges between these nets), mean dFC vs y
net_arr=np.array(net)
mask=(((net_arr[iu[0]]=='DorsAttn')&(net_arr[iu[1]]=='SalVentAttn'))|((net_arr[iu[0]]=='SalVentAttn')&(net_arr[iu[1]]=='DorsAttn')))
mean_dfc=dfc[:,mask].mean(1)
rr,pp=stats.pearsonr(mean_dfc,y)
print(f"\nNetwork-level DorsAttn<->SalVentAttn mean ΔFC vs improvement: r={rr:+.3f}, p={pp:.3f}")
# verify key cortical edges unchanged: find Default_Temp_10 <-> Cont_Par_2 if present
def find_edge(sub_i, sub_j):
    ii=[k for k,l in enumerate(lab) if sub_i in l]; jj=[k for k,l in enumerate(lab) if sub_j in l]
    best=None
    for a in ii:
        for b in jj:
            e=np.where((iu[0]==min(a,b))&(iu[1]==max(a,b)))[0]
            if len(e):
                if best is None or abs(r[e[0]])>abs(r[best[1]]): best=(f'{lab[a]}--{lab[b]}',e[0])
    return best
for q in [('Default','Cont'),('SalVentAttn','DorsAttn')]:
    pass
pd.DataFrame({'roi_i':iu[0][order]+1,'roi_j':iu[1][order]+1,
   'label_i':[lab[iu[0][e]] for e in order],'label_j':[lab[iu[1][e]] for e in order],
   'net_i':[net[iu[0][e]] for e in order],'net_j':[net[iu[1][e]] for e in order],
   'r':r[order],'p':p[order]}).to_csv(WORK/'fc_analysis_450'/'edgewise_brainbehav_top30.csv',index=False)
print('\nsaved edgewise_brainbehav_top30.csv')
