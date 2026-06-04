"""
Subcortical JuSpace (Tian S3, 50 ROI) — Route A
=====================================================================
被试水平分子对齐 + 组间 t 检验（与皮层分析① 同款方法，无需 spin）。
- 皮层下 ALFF: XCP-D seg-Tian (S3, 50 ROI) tsv，列序 = atlas 标签 1..50
- PET: 与皮层分析同 10 个 JuSpace v2.1 模板，parcellate 到 Tian S3 50 ROI
- 每个被试: Spearman(ALFF_50, PET_50) -> Fisher z
- 组间: PD-OFF vs HC, PD-ON vs HC (两样本), PD-ON vs OFF (配对); Bonferroni x10
"""
import numpy as np, pandas as pd, nibabel as nib
from pathlib import Path
from scipy import stats
from nilearn.image import resample_to_img, load_img

ROOT = Path('E:/Challenge_Dopa')
WORK = ROOT / 'Stage3_workdir'
XCPD = ROOT / 'xcpd_out'
PETDIR = ROOT / 'JuSpace-JuSpace_v2.1' / 'JuSpace_v2' / 'PETatlas'
TIAN = ROOT / 'subcortex-master' / 'Group-Parcellation' / '3T' / 'Subcortex-Only' / 'Tian_Subcortex_S3_3T.nii'
OUT = WORK / 'PET JUSPICE'

PET_FILES = {
    'D1':'D1_SCH23390_c11.nii','D2':'D2_RACLOPRIDE_c11.nii','DAT':'DAT_DATSPECT.nii',
    'FDOPA':'FDOPA_f18.nii','VMAT2':'VMAT2_dtbz_HC76_larsen2020.nii','NET':'NAT_MRB_c11.nii',
    'SERT':'SERT_dasb_hc100_beliveau.nii','5HT2a':'5HT2a_cimbi_hc29_beliveau.nii',
    'VAChT':'VAChT_feobv_hc18_aghourian.nii','mGluR5':'mGluR5_abp_hc73_smart.nii'}
pet_names = list(PET_FILES)

# ---- 1) parcellate 10 PET -> Tian S3 50 ROI (label order 1..50) ----
atlas = load_img(str(TIAN)); adata = atlas.get_fdata().astype(int)
labels = np.arange(1, 51)
pet_mat = {}
for name, fn in PET_FILES.items():
    img = load_img(str(PETDIR / fn))
    if len(img.shape) == 4:
        img = nib.Nifti1Image(img.get_fdata()[..., 0], img.affine)
    rs = resample_to_img(img, atlas, interpolation='linear', force_resample=True, copy_header=True)
    d = rs.get_fdata()
    vec = np.array([d[adata == L].mean() if np.any(adata == L) else np.nan for L in labels])
    pet_mat[name] = vec
print('PET parcellated:', {k: int(np.isfinite(v).sum()) for k, v in pet_mat.items()})

# ---- 2) per-subject subcortical ALFF (Tian S3 50 ROI) ----
meta = pd.read_csv(OUT / 'per_subject_pet_correlations.csv')[['bids_id','group','session','pair_id']]
rows = []
for _, m in meta.iterrows():
    bid = m['bids_id']
    tsv = XCPD / bid / 'func' / f'{bid}_task-rest_space-fsLR_seg-Tian_stat-alff_bold.tsv'
    if not tsv.exists():
        print('  MISSING', bid); continue
    df = pd.read_csv(tsv, sep='\t')
    alff = df.iloc[0].values.astype(float) if df.shape[0] == 1 else df.mean(0).values.astype(float)
    rec = dict(bids_id=bid, group=m['group'], session=m['session'], pair_id=m['pair_id'])
    for pn in pet_names:
        v1, v2 = alff, pet_mat[pn]
        ok = np.isfinite(v1) & np.isfinite(v2)
        r, _ = stats.spearmanr(v1[ok], v2[ok])
        rec[f'z_{pn}'] = np.arctanh(np.clip(r, -0.999, 0.999))
    rows.append(rec)
subj = pd.DataFrame(rows)
subj.to_csv(OUT / 'subcortical_per_subject_S3.csv', index=False)
print(f'\nsubjects: HC={sum(subj.group=="HC")}, PD-OFF={sum((subj.group=="PD")&(subj.session=="OFF"))}, '
      f'PD-ON={sum((subj.group=="PD")&(subj.session=="ON"))}')

# ---- 3) group t-tests ----
def grp(g, s=None):
    q = subj[subj.group == g] if s is None else subj[(subj.group == g) & (subj.session == s)]
    return q
res = []
for pn in pet_names:
    c = f'z_{pn}'
    hc = grp('HC')[c].dropna().values
    off = grp('PD','OFF')[c].dropna().values
    on  = grp('PD','ON')[c].dropna().values
    # paired ON vs OFF
    a = grp('PD','ON')[['pair_id', c]].dropna(); b = grp('PD','OFF')[['pair_id', c]].dropna()
    mrg = a.merge(b, on='pair_id', suffixes=('_on','_off'))
    for label, x, y, paired in [('PD-OFF vs HC', off, hc, False),
                                ('PD-ON vs HC', on, hc, False),
                                ('PD-ON vs OFF', mrg[f'{c}_on'].values, mrg[f'{c}_off'].values, True)]:
        if paired:
            t, p = stats.ttest_rel(x, y); n = len(x)
        else:
            t, p = stats.ttest_ind(x, y); n = len(x) + len(y)
        res.append(dict(contrast=label, pet=pn, t=round(float(t),3), p=round(float(p),4),
                        mean_a=round(float(np.mean(x)),3), mean_b=round(float(np.mean(y)),3), n=n))
R = pd.DataFrame(res)
R['p_bonf'] = np.minimum(R['p']*10, 1.0).round(4)
R['sig'] = np.where(R.p_bonf<0.01,'**', np.where(R.p_bonf<0.05,'*', np.where(R.p<0.05,'(unc)','')))
R.to_csv(OUT / 'subcortical_juspace_S3_ttests.csv', index=False)

import sys
for con in ['PD-OFF vs HC','PD-ON vs HC','PD-ON vs OFF']:
    sub = R[R.contrast==con].sort_values('p')
    sys.stdout.buffer.write((f'\n=== {con} ===\n').encode())
    sys.stdout.buffer.write(sub[['pet','t','p','p_bonf','sig']].to_string(index=False).encode())
    sys.stdout.buffer.write(b'\n')
print('\n\nsaved -> subcortical_juspace_S3_ttests.csv & subcortical_per_subject_S3.csv')
