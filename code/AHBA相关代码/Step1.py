# -*- coding: utf-8 -*-
"""
Created on Tue May 12 00:11:13 2026

@author: admin
"""

import abagen
import os
from pathlib import Path

# 找到 abagen 包位置
abagen_path = Path(abagen.__file__).parent
print(f"abagen 位置: {abagen_path}")

# 找所有用了 inplace=True 的文件
import re
files_to_patch = []
for py_file in abagen_path.rglob("*.py"):
    content = py_file.read_text(encoding='utf-8')
    if 'set_axis' in content and 'inplace' in content:
        files_to_patch.append(py_file)
        print(f"  发现需 patch: {py_file.relative_to(abagen_path)}")

# Patch: 把 set_axis(..., inplace=True) 改成不 inplace
for py_file in files_to_patch:
    content = py_file.read_text(encoding='utf-8')
    original = content
    
    # 各种可能的 set_axis inplace 用法
    patterns = [
        (r'\.set_axis\(([^,)]+),\s*axis=(\d|\'?\w+\'?),\s*inplace=True\)',
         r'.set_axis(\1, axis=\2)'),
        (r'\.set_axis\(([^,)]+),\s*axis=(\d|\'?\w+\'?)\s*,?\s*inplace=True\s*\)',
         r'.set_axis(\1, axis=\2)'),
        (r'\.set_axis\(([^,)]+),\s*inplace=True\)',
         r'.set_axis(\1)'),
    ]
    
    for pat, repl in patterns:
        # 先找把 inplace=True 改成赋值
        # 比如: df.set_axis(idx, axis=0, inplace=True)
        # 改成: df = df.set_axis(idx, axis=0)
        pass  # 暂时不动, 我们用更聪明的方法

# 更稳的方法: monkey patch pandas (临时让 set_axis 兼容老 API)
import pandas as pd
original_set_axis = pd.DataFrame.set_axis

def patched_set_axis(self, labels, *args, **kwargs):
    """允许 inplace 参数 (pandas 2.x 已删除)"""
    inplace = kwargs.pop('inplace', False)
    result = original_set_axis(self, labels, *args, **kwargs)
    if inplace:
        # 模拟 inplace 行为
        self._mgr = result._mgr
        return None
    return result

pd.DataFrame.set_axis = patched_set_axis

# Series 也 patch
original_series_set_axis = pd.Series.set_axis
def patched_series_set_axis(self, labels, *args, **kwargs):
    inplace = kwargs.pop('inplace', False)
    result = original_series_set_axis(self, labels, *args, **kwargs)
    if inplace:
        self._mgr = result._mgr
        return None
    return result
pd.Series.set_axis = patched_series_set_axis

print("\n✓ pandas set_axis 已 patch (兼容老 inplace API)")

# 现在跑 abagen
import nibabel as nib
import numpy as np

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

ATLAS_PATH = None
for c in [
    WORKDIR / "atlas" / "Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.nii.gz",
    Path.home() / "nilearn_data" / "schaefer_2018" / "Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.nii.gz",
    Path("C:/Users/admin/nilearn_data/schaefer_2018/Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"),
]:
    if c.exists():
        ATLAS_PATH = c; break

print(f"\nAtlas: {ATLAS_PATH}")

atlas_img = nib.load(str(ATLAS_PATH))
atlas_data = atlas_img.get_fdata().astype(int)
unique_ids = sorted([u for u in np.unique(atlas_data) if u > 0])
atlas_info = pd.DataFrame({
    'id': unique_ids,
    'hemisphere': ['L' if i <= 200 else 'R' for i in unique_ids],
    'structure': ['cortex' for _ in unique_ids],
})

# 跑 abagen (无 norm_all)
expression = abagen.get_expression_data(
    atlas=str(ATLAS_PATH),
    atlas_info=atlas_info,
    donors='all',
    data_dir=str(WORKDIR / "abagen_data"),
    lr_mirror='bidirectional',
    missing='centroids',
    tolerance=2,
    sample_norm='srs',
    gene_norm='srs',
    return_donors=False,
    verbose=1,
)

print(f"\n✓ shape: {expression.shape}")

# 保存
OUTPUT_DIR = WORKDIR / "ahba_results"
OUTPUT_DIR.mkdir(exist_ok=True)

expression.to_csv(OUTPUT_DIR / "expression_matrix.csv", index=True)

import pickle
with open(OUTPUT_DIR / "expression_matrix.pkl", 'wb') as f:
    pickle.dump(expression, f)

gene_info = pd.DataFrame({
    'gene_symbol': expression.columns.tolist(),
    'gene_index': range(len(expression.columns)),
})
gene_info.to_csv(OUTPUT_DIR / "expression_genes.csv", index=False)

n_missing = expression.isna().sum().sum()
print(f"\n💾 保存:")
print(f"  expression_matrix.csv")
print(f"  expression_genes.csv ({len(gene_info)} 基因)")
print(f"  缺失值: {n_missing}/{expression.size} ({100*n_missing/expression.size:.2f}%)")