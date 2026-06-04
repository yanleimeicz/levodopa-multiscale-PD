# -*- coding: utf-8 -*-
"""构建 450-ROI 元数据：皮层 400 复用 432 元数据 + 50 个 Tian S3 皮层下(质心 MNI + network=Subcortex)。"""
import numpy as np, pandas as pd, nibabel as nib
from pathlib import Path
W = Path('E:/Challenge_Dopa/Stage3_workdir')
BASE = Path('E:/Challenge_Dopa/subcortex-master/Group-Parcellation/3T/Subcortex-Only')

meta432 = pd.read_csv(W/'fc_visualization'/'shared'/'roi_metadata_432_fixed.csv')
cort = meta432[meta432['roi_id'] <= 400].copy()   # 皮层 400，索引/网络/坐标不变

# Tian S3 50 区质心 (2009cAsym 空间，与 FC 数据一致)
img = nib.load(str(BASE/'Tian_Subcortex_S3_3T_2009cAsym.nii.gz'))
vol = img.get_fdata().astype(int); aff = img.affine
labs = [l.strip() for l in open(BASE/'Tian_Subcortex_S3_3T_label.txt') if l.strip()]

def parse(label):
    hemi = 'R' if label.endswith('-rh') else ('L' if label.endswith('-lh') else 'U')
    pre = label.split('-')[0]
    region_map = {'HIP':'Hippocampus','AMY':'Amygdala','THA':'Thalamus','NAc':'NAccumbens',
                  'GP':'Pallidum','PUT':'Putamen','CAU':'Caudate','pTHA':'Thalamus','aTHA':'Thalamus'}
    return region_map.get(pre, pre), hemi

rows = []
for k, label in enumerate(labs, start=1):       # label value k -> roi_id 400+k
    mask = (vol == k)
    ijk = np.argwhere(mask)
    mni = (aff @ np.column_stack([ijk, np.ones(len(ijk))]).T).T[:, :3].mean(axis=0)
    region, hemi = parse(label)
    rows.append({'roi_id': 400+k, 'label': label, 'hemi': hemi, 'network': 'Subcortex',
                 'mni_x': mni[0], 'mni_y': mni[1], 'mni_z': mni[2], 'region': region})

meta450 = pd.concat([cort, pd.DataFrame(rows)], ignore_index=True).sort_values('roi_id').reset_index(drop=True)
assert len(meta450) == 450, len(meta450)
out = W/'fc_visualization'/'shared'/'roi_metadata_450.csv'
meta450.to_csv(out, index=False)
print('saved', out, meta450.shape)
print(meta450[meta450['roi_id']>400].head(6)[['roi_id','label','hemi','network','mni_x','mni_y','mni_z']].to_string())
print('networks:', meta450['network'].unique(), '| subcortex count:', (meta450['network']=='Subcortex').sum())
