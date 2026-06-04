"""
Subcortical JuSpace (Tian S3, 50 ROI) — Route A, UNIFORM parcellation
=====================================================================
全部 70 个扫描统一用 91k ALFF dscalar -> Tian S3 (50 ROI):
CIFTI 皮层下体素网格 (91,109,91) 与 Tian_Subcortex_S3_3T.nii affine 完全一致,
故按体素索引直接查 Tian 标签求均值 (无坐标变换)。
然后被试水平 Spearman(ALFF_50, PET_50)->Fisher z + 组间 t 检验 (Bonferroni x10)。
"""
import numpy as np, pandas as pd, nibabel as nib, sys
from pathlib import Path
from scipy import stats
from nilearn.image import resample_to_img, load_img

ROOT = Path('E:/Challenge_Dopa'); WORK = ROOT/'Stage3_workdir'
XCPD = ROOT/'xcpd_out'; PETDIR = ROOT/'JuSpace-JuSpace_v2.1'/'JuSpace_v2'/'PETatlas'
TIAN = ROOT/'subcortex-master'/'Group-Parcellation'/'3T'/'Subcortex-Only'/'Tian_Subcortex_S3_3T.nii'
OUT = WORK/'PET JUSPICE'

PET_FILES = {'D1':'D1_SCH23390_c11.nii','D2':'D2_RACLOPRIDE_c11.nii','DAT':'DAT_DATSPECT.nii',
    'FDOPA':'FDOPA_f18.nii','VMAT2':'VMAT2_dtbz_HC76_larsen2020.nii','NET':'NAT_MRB_c11.nii',
    'SERT':'SERT_dasb_hc100_beliveau.nii','5HT2a':'5HT2a_cimbi_hc29_beliveau.nii',
    'VAChT':'VAChT_feobv_hc18_aghourian.nii','mGluR5':'mGluR5_abp_hc73_smart.nii'}
pet_names = list(PET_FILES)
labels = np.arange(1, 51)

# ---- Tian atlas ----
atlas = load_img(str(TIAN)); adata = atlas.get_fdata().astype(int)

# ---- PET -> Tian S3 50 ROI ----
pet_mat = {}
for name, fn in PET_FILES.items():
    img = load_img(str(PETDIR/fn))
    if len(img.shape) == 4:
        img = nib.Nifti1Image(img.get_fdata()[..., 0], img.affine)
    rs = resample_to_img(img, atlas, interpolation='linear', force_resample=True, copy_header=True)
    d = rs.get_fdata()
    pet_mat[name] = np.array([d[adata == L].mean() if np.any(adata == L) else np.nan for L in labels])
print('PET ROI coverage:', {k:int(np.isfinite(v).sum()) for k,v in pet_mat.items()})

# ---- 91k ALFF dscalar -> Tian S3 (direct voxel indexing) ----
def alff_to_tian(bid):
    f = XCPD/bid/'func'/f'{bid}_task-rest_space-fsLR_den-91k_stat-alff_desc-smooth_boldmap.dscalar.nii'
    if not f.exists(): return None
    img = nib.load(str(f)); vals = np.asarray(img.get_fdata()).ravel()
    ax = img.header.get_axis(1); vm = ax.volume_mask; vox = ax.voxel
    sub_vals = vals[vm]; sub_vox = vox[vm]
    lab = adata[sub_vox[:,0], sub_vox[:,1], sub_vox[:,2]]
    out = np.full(50, np.nan)
    for k, L in enumerate(labels):
        sel = lab == L
        if sel.any(): out[k] = sub_vals[sel].mean()
    return out

meta = pd.read_csv(OUT/'per_subject_pet_correlations.csv')[['bids_id','group','session','pair_id']]
rows = []
for _, m in meta.iterrows():
    a = alff_to_tian(m['bids_id'])
    if a is None: print('  MISSING dscalar', m['bids_id']); continue
    rec = dict(bids_id=m['bids_id'], group=m['group'], session=m['session'], pair_id=m['pair_id'])
    for pn in pet_names:
        ok = np.isfinite(a) & np.isfinite(pet_mat[pn])
        r,_ = stats.spearmanr(a[ok], pet_mat[pn][ok])
        rec[f'z_{pn}'] = np.arctanh(np.clip(r,-0.999,0.999))
    rows.append(rec)
subj = pd.DataFrame(rows); subj.to_csv(OUT/'subcortical_per_subject_S3_uniform.csv', index=False)
print(f'subjects: HC={sum(subj.group=="HC")}, OFF={sum((subj.group=="PD")&(subj.session=="OFF"))}, '
      f'ON={sum((subj.group=="PD")&(subj.session=="ON"))}')

# ---- group t-tests ----
def col(g, s=None):
    q = subj[subj.group==g] if s is None else subj[(subj.group==g)&(subj.session==s)]
    return q
res = []
for pn in pet_names:
    c=f'z_{pn}'; hc=col('HC')[c].dropna().values; off=col('PD','OFF')[c].dropna().values; on=col('PD','ON')[c].dropna().values
    A=col('PD','ON')[['pair_id',c]].dropna(); B=col('PD','OFF')[['pair_id',c]].dropna()
    mg=A.merge(B,on='pair_id',suffixes=('_on','_off'))
    for label,x,y,paired in [('PD-OFF vs HC',off,hc,False),('PD-ON vs HC',on,hc,False),
                             ('PD-ON vs OFF',mg[f'{c}_on'].values,mg[f'{c}_off'].values,True)]:
        t,p = (stats.ttest_rel(x,y) if paired else stats.ttest_ind(x,y))
        res.append(dict(contrast=label,pet=pn,t=round(float(t),3),p=round(float(p),4),
                        mean_a=round(float(np.mean(x)),3),mean_b=round(float(np.mean(y)),3),
                        n=(len(x) if paired else len(x)+len(y))))
R=pd.DataFrame(res); R['p_bonf']=np.minimum(R.p*10,1.0).round(4)
R['sig']=np.where(R.p_bonf<0.01,'**',np.where(R.p_bonf<0.05,'*',np.where(R.p<0.05,'(unc)','')))
R.to_csv(OUT/'subcortical_juspace_S3_uniform_ttests.csv', index=False)
for con in ['PD-OFF vs HC','PD-ON vs HC','PD-ON vs OFF']:
    s=R[R.contrast==con].sort_values('p')
    sys.stdout.buffer.write(f'\n=== {con} ===\n'.encode())
    sys.stdout.buffer.write(s[['pet','t','p','p_bonf','sig']].to_string(index=False).encode()); sys.stdout.buffer.write(b'\n')
print('\nsaved -> subcortical_juspace_S3_uniform_ttests.csv')
