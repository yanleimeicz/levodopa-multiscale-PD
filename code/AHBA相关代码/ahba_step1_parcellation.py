"""
AHBA Step 1: Parcellate 6 donor 到 Schaefer 400 ROI
=============================================================
输入: E:/Challenge_Dopa/Stage3_workdir/abagen_data/
      (6 个 donor: 10021, 12876, 14380, 15496, 15697, 9861)

处理:
  1. 加载 6 个 donor 的 microarray 数据
  2. 把每个 sample 分配到 Schaefer 400 ROI (按 MNI 坐标)
  3. 跨 donor 聚合 → 400 ROI × ~15,000 基因表达矩阵

输出:
  ahba_results/
    expression_matrix.csv    (400 ROI × N genes)
    expression_info.csv      (基因 ID + symbol)
    expression_matrix.pkl    (备用 pickle)

参数 (abagen 推荐默认):
  - lr_mirror='bidirectional'  ← AHBA 仅 2 个右半球, 镜像增加 coverage
  - missing='centroids'        ← 缺失 ROI 用 nearest centroid 填
  - tolerance=2                ← sample 到 ROI 中心的距离 (mm)
  - return_donors=False        ← 跨 donor 平均
  - sample_norm='srs'          ← scaled robust sigmoid normalization
  - gene_norm='srs'
  - norm_all=True              ← 全部 sample 一起 normalize
  
预计时间: 5-15 分钟
"""

import os
import sys
import pandas as pd
import numpy as np
import nibabel as nib
from pathlib import Path
import pickle

try:
    import abagen
    print(f"✓ abagen {abagen.__version__}")
except ImportError:
    print("❌ abagen 未装, 跑 pip install abagen")
    sys.exit(1)

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

OUTPUT_DIR = WORKDIR / "ahba_results"
OUTPUT_DIR.mkdir(exist_ok=True)

ABAGEN_DIR = WORKDIR / "abagen_data"

# ===== Step 1: 确认 abagen 能读 6 donor =====
print("\n" + "="*70)
print("AHBA Step 1: Parcellate AHBA → Schaefer 400 ROI")
print("="*70)
print(f"\n📂 AHBA 数据: {ABAGEN_DIR}")

# abagen.fetch_microarray 期望特定文件名格式
# 你的目录是 10021/MicroarrayExpression.csv 等 - 这是标准格式
try:
    files = abagen.fetch_microarray(
        donors='all',
        data_dir=str(ABAGEN_DIR),
        verbose=0,
    )
    print(f"   ✓ 识别到 {len(files)} 个 donor")
except Exception as e:
    print(f"   ⚠ abagen fetch 错误: {e}")
    print(f"   尝试手动指定 donor 文件夹...")
    
    # 手动列出 donor
    donor_ids = ['10021', '12876', '14380', '15496', '15697', '9861']
    files = {}
    for did in donor_ids:
        donor_dir = ABAGEN_DIR / did
        if donor_dir.exists():
            files[did] = {
                'microarray': str(donor_dir / "MicroarrayExpression.csv"),
                'annotation': str(donor_dir / "SampleAnnot.csv"),
                'probes': str(donor_dir / "Probes.csv"),
                'pacall': str(donor_dir / "PACall.csv"),
                'ontology': str(donor_dir / "Ontology.csv"),
            }
    print(f"   ✓ 手动识别 {len(files)} 个 donor")


# ===== Step 2: 准备 Schaefer 400 atlas (MNI volume) =====
print(f"\n📂 准备 Schaefer 400 atlas (MNI volume)...")

# abagen 需要 MNI 体积版 atlas (而不是 surface)
ATLAS_PATH = None
candidates = [
    WORKDIR / "atlas" / "Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.nii.gz",
]
for c in candidates:
    if c.exists():
        ATLAS_PATH = c
        break

if ATLAS_PATH is None:
    # nilearn 自动下载
    from nilearn.datasets import fetch_atlas_schaefer_2018
    sch = fetch_atlas_schaefer_2018(n_rois=400, yeo_networks=7, resolution_mm=2)
    ATLAS_PATH = Path(sch.maps)
    print(f"   ✓ 通过 nilearn 找到: {ATLAS_PATH}")
else:
    print(f"   ✓ 本地找到: {ATLAS_PATH}")


# Atlas info: abagen 需要 'label' (ROI ID) 和 'hemisphere' (L/R)
# 用 abagen 的 nilearn fetch wrapper 来正确格式化
print(f"\n   构建 atlas info DataFrame...")

# 加载 atlas, 取 ROI ID 列表
atlas_img = nib.load(str(ATLAS_PATH))
atlas_data = atlas_img.get_fdata().astype(int)
unique_ids = sorted(np.unique(atlas_data))
unique_ids = [u for u in unique_ids if u > 0]
print(f"   {len(unique_ids)} 个 ROI")

# 构建 atlas_info: id, hemisphere (L/R), structure
# Schaefer 7Networks: ROI 1-200 = LH, 201-400 = RH
atlas_info = pd.DataFrame({
    'id': unique_ids,
    'hemisphere': ['L' if i <= 200 else 'R' for i in unique_ids],
    'structure': ['cortex' for _ in unique_ids],
})
print(f"   atlas_info: {atlas_info.head(3)}")


# ===== Step 3: 跑 abagen 主流程 =====
print(f"\n🧬 跑 abagen.get_expression_data() ...")
print(f"   预计 5-15 分钟 (首次)")

import time
t0 = time.time()

try:
    expression = abagen.get_expression_data(
        atlas=str(ATLAS_PATH),
        atlas_info=atlas_info,
        donors='all',
        data_dir=str(ABAGEN_DIR),
        lr_mirror='bidirectional',   # 左右镜像增加 coverage
        missing='centroids',          # 缺失 ROI 用最近邻填
        tolerance=2,
        sample_norm='srs',            # scaled robust sigmoid
        gene_norm='srs',
        norm_all=True,
        return_donors=False,          # 跨 donor 平均
        verbose=1,
    )
    
    elapsed = time.time() - t0
    print(f"\n   ✓ 完成! 用时 {elapsed/60:.1f} 分钟")
    print(f"   expression shape: {expression.shape}")
    print(f"   (应该是 400 ROI × ~15000 基因)")
    
except Exception as e:
    print(f"\n   ❌ abagen 错误: {e}")
    print(f"   完整 traceback:")
    import traceback
    traceback.print_exc()
    sys.exit(1)


# ===== Step 4: 保存 =====
print(f"\n💾 保存...")

# 主矩阵
expression.to_csv(OUTPUT_DIR / "expression_matrix.csv", index=True)
with open(OUTPUT_DIR / "expression_matrix.pkl", 'wb') as f:
    pickle.dump(expression, f)

# 基因信息
gene_info = pd.DataFrame({
    'gene_symbol': expression.columns.tolist(),
    'gene_index': range(len(expression.columns)),
})
gene_info.to_csv(OUTPUT_DIR / "expression_genes.csv", index=False)

# 缺失检查
n_missing = expression.isna().sum().sum()
n_total = expression.size
pct_missing = 100 * n_missing / n_total
print(f"   缺失值: {n_missing}/{n_total} ({pct_missing:.2f}%)")

# 看具体哪些 ROI 缺失
roi_missing = expression.isna().any(axis=1).sum()
print(f"   有缺失的 ROI: {roi_missing}/{len(expression)}")

print(f"\n📊 输出 ({OUTPUT_DIR}):")
print(f"  expression_matrix.csv  ({(OUTPUT_DIR / 'expression_matrix.csv').stat().st_size/1e6:.1f} MB)")
print(f"  expression_matrix.pkl  (pickle 备用)")
print(f"  expression_genes.csv   ({len(gene_info)} 基因)")

print(f"\n{'='*70}\n✅ Step 1 完成 - 准备 Step 2 (基因 × 脑图相关)\n{'='*70}")
