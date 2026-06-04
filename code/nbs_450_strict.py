"""
NBS at 450 ROI (Schaefer 400 + Tian S3 50). Parallelized permutations (30 cores).
Summary + edges only. Manual t-stats. Logic equivalent to day1_4_nbs_432.py.
"""
import os, numpy as np, pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from statsmodels.stats.multitest import multipletests
from joblib import Parallel, delayed
from pathlib import Path
os.environ['OMP_NUM_THREADS']='1'; os.environ['MKL_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'

WORK = Path('E:/Challenge_Dopa/Stage3_workdir'); os.chdir(WORK)
FC = WORK/'fc_analysis_450'/'fc_matrices'
NBS = WORK/'fc_analysis_450'/'nbs_results_strict'; NBS.mkdir(parents=True, exist_ok=True)
n_rois = 450; N_PERM = 5000; P = 0.05; T_THRESHOLDS=[2.5,3.0]; N_JOBS=30
iu = np.triu_indices(n_rois, k=1)

cort = pd.read_csv(WORK/'fc_visualization'/'shared'/'roi_metadata.csv').sort_values('roi_id')
net = list(cort['network'].values[:400]) + ['Subcortex']*50
lab = list(cort['label'].values[:400]) + [f'TianS3_{i+1}' for i in range(50)]
try:
    from qc_config import get_clean_master
    master,_ = get_clean_master('strict')
except Exception:
    master = pd.read_csv(WORK/'Clinical data'/'master_clinical_imaging.csv')

def load_group(rows):
    fcs=[np.load(FC/f"{r['bids_id']}_fc.npy") for _,r in rows.iterrows() if (FC/f"{r['bids_id']}_fc.npy").exists()]
    return np.stack(fcs) if fcs else None
def t_paired(diff):
    n=diff.shape[0]; return diff.mean(0)/(diff.std(0,ddof=1)/np.sqrt(n)+1e-12)
def t_ind(A,B):
    na,nb=A.shape[0],B.shape[0]; va,vb=A.var(0,ddof=1),B.var(0,ddof=1)
    sp2=((na-1)*va+(nb-1)*vb)/(na+nb-2)
    return (A.mean(0)-B.mean(0))/np.sqrt(sp2*(1/na+1/nb)+1e-12)
def comps(adj):
    n_c,labels=connected_components(sparse.csr_matrix(adj),directed=False); sizes={}
    for cid in range(n_c):
        nodes=np.where(labels==cid)[0]
        if len(nodes)<2: continue
        e=int(adj[np.ix_(nodes,nodes)].sum()/2)
        if e>0: sizes[cid]=e
    return labels,sizes
def edge_t(a,b,paired):
    A=a[:,iu[0],iu[1]]; B=b[:,iu[0],iu[1]]
    t = t_paired(A[:min(A.shape[0],B.shape[0])]-B[:min(A.shape[0],B.shape[0])]) if paired else t_ind(A,B)
    m=np.zeros((n_rois,n_rois)); m[iu]=t; return m+m.T

def perm_chunk(seeds, data, paired, t_thresh, direction):
    omax=[]; oall=[]
    for k in seeds:
        rng=np.random.RandomState(int(k))
        if paired:
            s=rng.choice([-1,1],size=data.shape[0])[:,None]; tv=t_paired(data*s)
        else:
            comb_e,na=data; pm=rng.permutation(comb_e.shape[0]); tv=t_ind(comb_e[pm[:na]],comb_e[pm[na:]])
        tp=np.zeros((n_rois,n_rois)); tp[iu]=tv; tp=tp+tp.T
        ap=((tp>t_thresh) if direction=='pos' else (tp<-t_thresh)).astype(int); np.fill_diagonal(ap,0)
        _,sp=comps(ap)
        omax.append(max(sp.values()) if sp else 0)
        if sp: oall.extend(sp.values())
    return omax,oall

def run_nbs(a,b,paired,t_thresh,direction):
    t_real=edge_t(a,b,paired)
    adj=((t_real>t_thresh) if direction=='pos' else (t_real<-t_thresh)).astype(int); np.fill_diagonal(adj,0)
    labels,sizes=comps(adj)
    if not sizes: return t_real,labels,{},{},{}
    if paired:
        nm=min(a.shape[0],b.shape[0]); data=(a[:nm]-b[:nm])[:,iu[0],iu[1]].copy()
    else:
        data=(np.concatenate([a,b],0)[:,iu[0],iu[1]].copy(), a.shape[0])
    chunks=[c for c in np.array_split(np.arange(N_PERM),N_JOBS) if len(c)]
    out=Parallel(n_jobs=N_JOBS)(delayed(perm_chunk)(ch,data,paired,t_thresh,direction) for ch in chunks)
    null_max=np.concatenate([np.array(o[0]) for o in out])
    allv=[v for o in out for v in o[1]]; null_all=np.array(allv) if allv else np.array([0])
    fwe={c:(null_max>=s).mean() for c,s in sizes.items()}
    unc={c:(null_all>=s).mean() for c,s in sizes.items()}
    cids=list(sizes); pu=np.array([unc[c] for c in cids])
    pf=multipletests(pu,alpha=P,method='fdr_bh')[1] if len(pu)>1 else pu
    return t_real,labels,sizes,fwe,{c:p for c,p in zip(cids,pf)}

def export_edges(t_mat,labels,cid,t_thresh,direction,out_csv):
    nodes=np.where(labels==cid)[0]; rows=[]
    for i in nodes:
        for j in nodes:
            if i>=j: continue
            t=t_mat[i,j]
            if (direction=='pos' and t>t_thresh) or (direction=='neg' and t<-t_thresh):
                rows.append({'roi_i':i+1,'roi_j':j+1,'label_i':lab[i],'label_j':lab[j],
                             'network_i':net[i],'network_j':net[j],
                             'type_i':'cortex' if i<400 else 'subcortex','type_j':'cortex' if j<400 else 'subcortex','t_value':t})
    pd.DataFrame(rows).to_csv(out_csv,index=False)

if __name__=='__main__':
    import time
    contrasts=[
     {'name':'PDOFF_vs_PDON','paired':True,'a':master[(master.group=='PD')&(master.session=='OFF')].sort_values('pair_id'),'b':master[(master.group=='PD')&(master.session=='ON')].sort_values('pair_id')},
     {'name':'PDOFF_vs_HC','paired':False,'a':master[(master.group=='PD')&(master.session=='OFF')],'b':master[master.group=='HC']},
     {'name':'PDON_vs_HC','paired':False,'a':master[(master.group=='PD')&(master.session=='ON')],'b':master[master.group=='HC']},
    ]
    res=[]
    for c in contrasts:
        fa=load_group(c['a']); fb=load_group(c['b']); print(f"{c['name']}: A{fa.shape} B{fb.shape}",flush=True)
        for direction in ['pos','neg']:
            for tt in T_THRESHOLDS:
                t0=time.time()
                t_real,labels,sizes,fwe,fdr=run_nbs(fa,fb,c['paired'],tt,direction)
                if not sizes: print(f"  {direction} T{tt}: none",flush=True); continue
                cid=max(sizes,key=sizes.get); sz=sizes[cid]; nn=int((labels==cid).sum())
                nsub=int(sum(1 for x in np.where(labels==cid)[0] if x>=400))
                ncomp={}
                for x in np.where(labels==cid)[0]: ncomp[net[x]]=ncomp.get(net[x],0)+1
                comp=', '.join(f'{k}={v}' for k,v in sorted(ncomp.items(),key=lambda z:-z[1]))
                export_edges(t_real,labels,cid,tt,direction,NBS/f"NBS_{c['name']}_{direction}_T{tt}_rank1_edges.csv")
                res.append(dict(contrast=c['name'],direction=direction,edge_threshold=tt,n_edges=sz,n_nodes=nn,
                    n_subcortex_nodes=nsub,p_FWE=fwe[cid],p_FDR=fdr[cid],sig_FWE=fwe[cid]<P,sig_FDR=fdr[cid]<P,network_composition=comp))
                print(f"  {direction} T{tt}: {sz} edges, {nn} nodes, pFWE={fwe[cid]:.4f}, pFDR={fdr[cid]:.4f}  ({time.time()-t0:.1f}s)",flush=True)
    pd.DataFrame(res).to_csv(NBS/'NBS_summary_450.csv',index=False)
    print('\nSAVED NBS_summary_450.csv',flush=True)
    print(pd.DataFrame(res)[['contrast','direction','edge_threshold','n_edges','n_nodes','p_FWE','p_FDR','sig_FWE','sig_FDR']].to_string(index=False),flush=True)
