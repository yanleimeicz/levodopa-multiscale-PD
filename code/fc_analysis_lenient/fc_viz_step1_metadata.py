"""
FC 网络可视化 - 步骤 1 v2: 准备 Schaefer 400 ROI 元数据
=============================================================
直接从坐标 CSV (含 ROI Name) 解析所有信息，不再依赖 _info.txt

输出: shared/roi_metadata.csv 含每个 ROI 的:
  - roi_id (1-400)
  - label (原始名)
  - hemi (L/R)
  - network (Visual/SomMot/...)
  - mni_x, mni_y, mni_z

输出: shared/network_colors.csv (Yeo 标准 7 网络配色)
"""

import os
import sys
import urllib.request
import numpy as np
import pandas as pd
from pathlib import Path

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

VIZ_DIR = WORKDIR / "fc_visualization"
SHARED_DIR = VIZ_DIR / "shared"
SHARED_DIR.mkdir(parents=True, exist_ok=True)

# 坐标文件（含 ROI Label/Name + R/A/S 坐标，400 行，权威来源）
COORDS_URL = "https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/MNI/Centroid_coordinates/Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.Centroid_RAS.csv"
COORDS_FILE = SHARED_DIR / "Schaefer400_7N_coords.csv"

# Yeo 7 网络
NETWORK_ORDER = ['Visual', 'SomMot', 'DorsAttn', 'SalVentAttn', 'Limbic', 'Cont', 'Default']
NETWORK_MAP = {
    'Vis':         'Visual',
    'SomMot':      'SomMot',
    'DorsAttn':    'DorsAttn',
    'SalVentAttn': 'SalVentAttn',
    'Limbic':      'Limbic',
    'Cont':        'Cont',
    'Default':     'Default',
}
# Yeo 2011 标准色
NETWORK_COLORS = {
    'Visual':       '#781286',
    'SomMot':       '#4682B4',
    'DorsAttn':     '#00760E',
    'SalVentAttn':  '#C43AFA',
    'Limbic':       '#DCF8A4',
    'Cont':         '#E69422',
    'Default':      '#CD3E4E',
}

# ===== 1. 下载坐标文件 =====
print("📥 准备坐标文件...")
if not COORDS_FILE.exists():
    print(f"   下载 {COORDS_URL}")
    urllib.request.urlretrieve(COORDS_URL, COORDS_FILE)
print(f"✓ 文件: {COORDS_FILE}")

# ===== 2. 读取并诊断 =====
coords_df = pd.read_csv(COORDS_FILE)
print(f"\n📋 CSV 基本信息:")
print(f"   行数: {len(coords_df)}")
print(f"   列名: {coords_df.columns.tolist()}")
print(f"   前 3 行:")
print(coords_df.head(3).to_string())

# ===== 3. 找标签列 =====
label_col = None
for c in coords_df.columns:
    if c.lower() in ('roi name', 'roi_name', 'name', 'roiname'):
        label_col = c
        break
if label_col is None and 'ROI Name' in coords_df.columns:
    label_col = 'ROI Name'

if label_col is None:
    print(f"\n❌ 找不到 ROI 名字列。CSV 列: {coords_df.columns.tolist()}")
    sys.exit(1)
print(f"\n✓ ROI 名字列: '{label_col}'")

# ===== 4. 找坐标列 =====
coord_cols = None
for cs in [['R', 'A', 'S'], ['X', 'Y', 'Z'], ['x', 'y', 'z']]:
    if all(c in coords_df.columns for c in cs):
        coord_cols = cs
        break
if coord_cols is None:
    print(f"\n❌ 找不到坐标列")
    sys.exit(1)
print(f"✓ 坐标列: {coord_cols}")

# ===== 5. 解析 ROI 信息 =====
def parse_label(s):
    """从 '7Networks_LH_VisCent_ExStr_1' 提取 hemi 和 network"""
    parts = s.split('_')
    if len(parts) < 4:
        return None, None
    hemi_raw = parts[1]
    network_raw = parts[2]
    
    hemi = 'L' if hemi_raw == 'LH' else ('R' if hemi_raw == 'RH' else 'Unknown')
    
    network = None
    for prefix, std in NETWORK_MAP.items():
        if network_raw.startswith(prefix):
            network = std
            break
    return hemi, network

print("\n📋 解析每个 ROI...")
rows = []
unmatched_examples = []
for i, r in coords_df.iterrows():
    label = r[label_col]
    hemi, network = parse_label(label)
    if network is None and len(unmatched_examples) < 3:
        unmatched_examples.append(label)
    rows.append({
        'roi_id':  i + 1,
        'label':   label,
        'hemi':    hemi,
        'network': network,
        'mni_x':   r[coord_cols[0]],
        'mni_y':   r[coord_cols[1]],
        'mni_z':   r[coord_cols[2]],
    })
df = pd.DataFrame(rows)

if unmatched_examples:
    print(f"   ⚠ 未匹配的网络名样例: {unmatched_examples}")

df['network_code'] = df['network'].map({n: i for i, n in enumerate(NETWORK_ORDER)})

# ===== 6. 保存 =====
output = SHARED_DIR / "roi_metadata.csv"
df.to_csv(output, index=False)
print(f"\n✅ 保存 {len(df)} 个 ROI 元数据: {output}")

# 网络配色
color_df = pd.DataFrame([
    {'network': n, 'order': i, 'color': NETWORK_COLORS[n]}
    for i, n in enumerate(NETWORK_ORDER)
])
color_df.to_csv(SHARED_DIR / "network_colors.csv", index=False)
print(f"✅ 网络配色: {SHARED_DIR / 'network_colors.csv'}")

# ===== 7. 验证 =====
print(f"\n=== ROI 分布 ===")
print(f"半球: \n{df['hemi'].value_counts().to_string()}")
print(f"\n网络: \n{df['network'].value_counts().reindex(NETWORK_ORDER).to_string()}")
print(f"\nMNI 坐标范围:")
print(f"  X: [{df['mni_x'].min():.1f}, {df['mni_x'].max():.1f}]")
print(f"  Y: [{df['mni_y'].min():.1f}, {df['mni_y'].max():.1f}]")
print(f"  Z: [{df['mni_z'].min():.1f}, {df['mni_z'].max():.1f}]")

# 健康检查
n_unmatched = df['network'].isna().sum()
if n_unmatched > 0:
    print(f"\n⚠ {n_unmatched} 个 ROI 未匹配到网络，需要检查")
else:
    print(f"\n✓ 全部 {len(df)} 个 ROI 都成功匹配网络")
