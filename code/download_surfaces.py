"""
寻找现成的 fsLR 表面文件 + 多源下载兜底
==========================================
优先级：
  1. fMRIPrep 输出里已有的 freesurfer fsaverage 表面（最稳定）
  2. CIFTI 文件内嵌的 GIFTI 几何（如果有）
  3. 多个备用 GitHub 源下载

输出：surfaces/ 下放好左右半球 midthickness.surf.gii
"""

import os
import urllib.request
import shutil
from pathlib import Path

SURFACE_DIR = Path("./surfaces")
SURFACE_DIR.mkdir(exist_ok=True)

LEFT_OUT  = SURFACE_DIR / "fsLR_L_midthickness_32k.surf.gii"
RIGHT_OUT = SURFACE_DIR / "fsLR_R_midthickness_32k.surf.gii"

if LEFT_OUT.exists() and RIGHT_OUT.exists():
    print(f"✓ 表面文件已存在")
    exit(0)

# ===== 方案 1: fMRIPrep 自带的 fsaverage 模板 =====
print("方案 1: 检查 fMRIPrep 输出里的 freesurfer 模板...")
candidates_fmriprep = [
    Path("/mnt/e/Challenge_Dopa/fmriprep_out/sourcedata/freesurfer/fsaverage"),
    Path("/mnt/e/Challenge_Dopa/freesurfer_work"),
]
for cand in candidates_fmriprep:
    if cand.exists():
        print(f"  找到: {cand}")
        # fMRIPrep 输出的是 freesurfer 格式（surf/lh.midthickness 等），
        # 不是 GIFTI 格式，需要转换。但这里我们改用方案 3 更直接

# ===== 方案 2: 从一个 dscalar 文件中导出几何 =====
print("\n方案 2: 检查现成 dlabel 文件（你的 atlas 包含表面信息）...")
atlas_candidates = [
    Path("./atlas/Schaefer2018_400Parcels_7Networks_order.dlabel.nii"),
    Path("./atlas/Schaefer2018_400Parcels_7Networks_order_64k.dlabel.nii"),
]
# atlas 是 dlabel 而非 surf，里面没有几何，跳过

# ===== 方案 3: 多源下载 =====
print("\n方案 3: 从多个备用源下载 fsLR 32k midthickness...")

URLS_LEFT = [
    # CBIG 仓库（最稳定）
    "https://github.com/ThomasYeoLab/CBIG/raw/master/data/templates/surface/fs_LR_32k/fsaverage.L.midthickness_orig.32k_fs_LR.surf.gii",
    # Diedrichsen Lab 仓库
    "https://github.com/DiedrichsenLab/fs_LR_32/raw/master/fs_LR.32k.L.midthickness.surf.gii",
    # ciftify 仓库
    "https://github.com/edickie/ciftify/raw/master/ciftify/data/standard_mesh_atlases/L.midthickness.32k_fs_LR.surf.gii",
]

URLS_RIGHT = [
    "https://github.com/ThomasYeoLab/CBIG/raw/master/data/templates/surface/fs_LR_32k/fsaverage.R.midthickness_orig.32k_fs_LR.surf.gii",
    "https://github.com/DiedrichsenLab/fs_LR_32/raw/master/fs_LR.32k.R.midthickness.surf.gii",
    "https://github.com/edickie/ciftify/raw/master/ciftify/data/standard_mesh_atlases/R.midthickness.32k_fs_LR.surf.gii",
]

def download_with_fallback(urls, output, name):
    """逐个尝试 URL，第一个成功的就用"""
    if output.exists():
        print(f"  ✓ {name} 已存在")
        return True
    
    for i, url in enumerate(urls, 1):
        print(f"  尝试源 {i}/{len(urls)}: {url[:80]}...")
        try:
            urllib.request.urlretrieve(url, output)
            # 验证下载的文件
            if output.stat().st_size > 100000:  # surf.gii 通常 700KB+
                print(f"  ✓ {name} 下载成功 ({output.stat().st_size//1024} KB)")
                return True
            else:
                print(f"  ⚠ 文件太小，可能是错误页面，删除重试")
                output.unlink()
        except Exception as e:
            print(f"  ✗ 失败: {type(e).__name__}: {str(e)[:80]}")
            if output.exists():
                output.unlink()
    return False

success_l = download_with_fallback(URLS_LEFT, LEFT_OUT, "左半球")
success_r = download_with_fallback(URLS_RIGHT, RIGHT_OUT, "右半球")

if success_l and success_r:
    print(f"\n✅ 表面文件全部就绪:")
    print(f"   {LEFT_OUT}")
    print(f"   {RIGHT_OUT}")
else:
    print(f"\n❌ 自动下载失败")
    print(f"\n替代方案：手动下载")
    print(f"")
    print(f"  请在浏览器打开下面这两个链接，分别保存为:")
    print(f"")
    print(f"  左半球（保存为 {LEFT_OUT.name}）:")
    print(f"    https://github.com/ThomasYeoLab/CBIG/raw/master/data/templates/surface/fs_LR_32k/fsaverage.L.midthickness_orig.32k_fs_LR.surf.gii")
    print(f"")
    print(f"  右半球（保存为 {RIGHT_OUT.name}）:")
    print(f"    https://github.com/ThomasYeoLab/CBIG/raw/master/data/templates/surface/fs_LR_32k/fsaverage.R.midthickness_orig.32k_fs_LR.surf.gii")
    print(f"")
    print(f"  下载后放到: {SURFACE_DIR.resolve()}")
