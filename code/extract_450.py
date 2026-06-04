"""
Extract 450-ROI time series (Schaefer 400 + Tian S3 50), non-interactive.
皮层 400 复用现有 bold_roi_ts_432 前 400 列；皮层下 50 从 91k denoisedSmoothed 重新提取 (Tian S3 2009cAsym)。
输出: bold_roi_ts_450/{bids_id}_ts.npy  形状 (T, 450)
"""
import os, numpy as np, pandas as pd, nibabel as nib
from pathlib import Path
os.environ['OMP_NUM_THREADS']='1'; os.environ['MKL_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir'); DATA_ROOT = Path('E:/Challenge_Dopa')
os.chdir(WORKDIR)
XCPD_DIR = DATA_ROOT/'xcpd_out'
TS432_DIR = WORKDIR/'bold_roi_ts_432'
OUT = WORKDIR/'bold_roi_ts_450'; OUT.mkdir(exist_ok=True)
TIAN_FILE = DATA_ROOT/'subcortex-master'/'Group-Parcellation'/'3T'/'Subcortex-Only'/'Tian_Subcortex_S3_3T_2009cAsym.nii.gz'
N_SUB = 50

try:
    from qc_config import get_clean_master
    master, _ = get_clean_master('lenient')
except Exception:
    master = pd.read_csv(WORKDIR/'Clinical data'/'master_clinical_imaging.csv')
    if 'mean_FD' in master.columns: master = master[master['mean_FD']<0.5].copy()

tian_img = nib.load(str(TIAN_FILE)); tian_data = tian_img.get_fdata().astype(int); tian_affine = tian_img.affine

def slice_to_array(s, n):
    if isinstance(s, slice):
        return np.arange(s.start or 0, s.stop if s.stop is not None else n)
    return np.asarray(s)

def parse_subcortex(ax1, n):
    subs=[]
    for name, indices, model in ax1.iter_structures():
        if 'CORTEX' in name: continue
        if 'BRAIN_STEM' in name or 'CEREBELLUM' in name: continue
        voxel=getattr(model,'voxel',None); affine=getattr(model,'affine',None)
        if voxel is None or affine is None: continue
        idx=slice_to_array(indices,n); voxel=np.asarray(voxel)
        homog=np.column_stack([voxel,np.ones(len(voxel))]); mni=(np.asarray(affine)@homog.T).T[:,:3]
        subs.append({'indices':idx,'mni':mni})
    return subs

def assign_tian(mni):
    inv=np.linalg.inv(tian_affine); homog=np.column_stack([mni,np.ones(len(mni))])
    ijk=np.round((inv@homog.T).T[:,:3]).astype(int); sh=tian_data.shape
    valid=((ijk[:,0]>=0)&(ijk[:,0]<sh[0])&(ijk[:,1]>=0)&(ijk[:,1]<sh[1])&(ijk[:,2]>=0)&(ijk[:,2]<sh[2]))
    rid=np.zeros(len(mni),dtype=int); vi=np.where(valid)[0]
    if len(vi): k=ijk[vi]; rid[vi]=tian_data[k[:,0],k[:,1],k[:,2]]
    return rid

done=miss=0; empties=[]
for _,row in master.iterrows():
    bid=row['bids_id']
    cort_f=TS432_DIR/f'{bid}_ts.npy'
    f=XCPD_DIR/f'{bid}'/'func'/f'{bid}_task-rest_space-fsLR_den-91k_desc-denoisedSmoothed_bold.dtseries.nii'
    if not f.exists():
        f=XCPD_DIR/f'{bid}'/'func'/f'{bid}_task-rest_space-fsLR_den-91k_desc-denoisedSmoothed_bold.dtseries.nii'
    if not cort_f.exists() or not f.exists():
        miss+=1; print('MISS', bid); continue
    cortex = np.load(cort_f)[:, :400]                 # (T,400) 复用
    img=nib.load(str(f)); data=img.get_fdata(); T=data.shape[0]
    subs=parse_subcortex(img.header.get_axis(1), data.shape[1])
    all_idx=np.concatenate([s['indices'] for s in subs]); all_mni=np.vstack([s['mni'] for s in subs])
    rid=assign_tian(all_mni); sdata=data[:, all_idx]
    sub_ts=np.zeros((T,N_SUB)); ne=0
    for roi in range(1,N_SUB+1):
        m=(rid==roi)
        if m.sum()>0: sub_ts[:,roi-1]=sdata[:,m].mean(axis=1)
        else: ne+=1
    if cortex.shape[0]!=T:
        print('  WARN T mismatch', bid, cortex.shape[0], T)
    full=np.column_stack([cortex, sub_ts]).astype(np.float32)
    np.save(OUT/f'{bid}_ts.npy', full)
    if ne: empties.append((bid,ne))
    done+=1
    if done%20==0: print(f'  {done} done')

print(f'\nDONE {done}, MISS {miss}, shape e.g. {full.shape}')
if empties: print('empty-subROI scans:', empties[:10])
else: print('all 50 subcortical ROIs filled in every scan')
