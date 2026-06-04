"""
Stage 3 - Step 3 v2: FC 矩阵 + 网络对比（修复多进程兼容性）
==========================================
v2 改动:
  - 加 if __name__ == '__main__': 守卫，修复 Windows/WSL 多进程报错
  - 限制 BLAS 线程，避免嵌套并行
  - 多进程崩溃时降级单线程

用法:
  python stage3_step3_fc.py --qc lenient                # 自动并行
  python stage3_step3_fc.py --qc lenient --single-thread # 单线程兜底
"""

import os

# ⚠️ 必须在 import numpy 之前
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

import sys
import argparse
import urllib.request
import shutil
import subprocess
import numpy as np
import pandas as pd
import nibabel as nib
from scipy import stats
from statsmodels.stats.multitest import multipletests
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from qc_config import get_clean_master, get_output_dir, get_qc_label, DATA_ROOT


# ===== 全局配置 =====
BOLD_DIR = DATA_ROOT / "bold_dtseries_smoothed_64k"

ATLAS_DIR = Path("./atlas")
ATLAS_DIR.mkdir(exist_ok=True)
ATLAS_URL = "https://github.com/ThomasYeoLab/CBIG/raw/master/stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/HCP/fslr32k/cifti/Schaefer2018_400Parcels_7Networks_order.dlabel.nii"
ATLAS_FILE = ATLAS_DIR / "Schaefer2018_400Parcels_7Networks_order_64k.dlabel.nii"


# ===== 工具函数（顶层定义，方便多进程 pickle）=====
def extract_roi_ts(dts_path, atlas, n_rois):
    """从 dtseries 提取 ROI 平均时间序列"""
    img = nib.load(str(dts_path))
    data = img.get_fdata()
    if data.shape[1] != atlas.shape[0]:
        return None
    roi_ts = np.zeros((data.shape[0], n_rois))
    for i in range(1, n_rois + 1):
        mask = atlas == i
        if mask.sum() > 0:
            roi_ts[:, i-1] = data[:, mask].mean(axis=1)
    return roi_ts


def compute_fc_one(args_tuple):
    """单个被试的 FC 计算（用于多进程）"""
    bids_id, bold_file, fc_file, atlas, n_rois = args_tuple
    if fc_file.exists():
        return ('skip', bids_id, None)
    if not bold_file.exists():
        return ('miss', bids_id, 'bold not exist')
    try:
        roi_ts = extract_roi_ts(bold_file, atlas, n_rois)
        if roi_ts is None:
            return ('miss', bids_id, 'shape mismatch')
        fc = np.corrcoef(roi_ts.T)
        np.fill_diagonal(fc, 0)
        fc_z = np.arctanh(np.clip(fc, -0.999, 0.999))
        np.save(fc_file, fc_z)
        return ('done', bids_id, None)
    except Exception as e:
        return ('error', bids_id, str(e))


# ===== 主流程 =====
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--qc', choices=['lenient', 'strict'], default='lenient')
    parser.add_argument('--single-thread', action='store_true', help='单线程模式')
    parser.add_argument('--n-workers', type=int, default=8, help='并行进程数')
    args = parser.parse_args()
    
    print(f"\n{'='*70}\nStage 3 - Step 3 v2: FC 分析 [{get_qc_label(args.qc)}]\n{'='*70}\n")
    
    OUTPUT_DIR = get_output_dir("fc_analysis", args.qc)
    (OUTPUT_DIR / "fc_matrices").mkdir(exist_ok=True)
    (OUTPUT_DIR / "group_fc").mkdir(exist_ok=True)
    
    # ===== 准备 atlas =====
    if not ATLAS_FILE.exists():
        atlas_32k = ATLAS_DIR / "Schaefer2018_400Parcels_7Networks_order.dlabel.nii"
        if not atlas_32k.exists():
            print(f"📥 下载 Schaefer 400 atlas...")
            urllib.request.urlretrieve(ATLAS_URL, atlas_32k)
        shutil.copy(atlas_32k, ATLAS_FILE)
    print(f"✓ Atlas: {ATLAS_FILE}")
    
    master_clean, _ = get_clean_master(args.qc)
    
    print("📂 加载 atlas...")
    atlas_img = nib.load(str(ATLAS_FILE))
    atlas_data = atlas_img.get_fdata().squeeze().astype(int)
    n_rois = atlas_data.max()
    print(f"   ROI 数: {n_rois}")
    
    # ===== Step 3.1: 多进程构建 FC =====
    n_workers = 1 if args.single_thread else args.n_workers
    print(f"\n--- Step 3.1: 构建 FC 矩阵（{n_workers} 进程）---")
    
    tasks = []
    for _, row in master_clean.iterrows():
        bids_id = row['bids_id']
        fc_file = OUTPUT_DIR / "fc_matrices" / f"{bids_id}_fc.npy"
        bold_file = BOLD_DIR / f"{bids_id}_task-rest_space-fsLR_den-64k-denoisedSmoothed_bold.dtseries.nii"
        tasks.append((bids_id, bold_file, fc_file, atlas_data, n_rois))
    
    print(f"   任务数: {len(tasks)}")
    
    n_done = 0
    n_skip = 0
    n_miss = 0
    errors = []
    
    def process_result(result):
        nonlocal n_done, n_skip, n_miss
        status, bids_id, info = result
        if status == 'done': n_done += 1
        elif status == 'skip': n_skip += 1
        elif status in ('miss', 'error'):
            n_miss += 1
            errors.append(f"  [{status}] {bids_id}: {info}")
    
    multiprocess_failed = False
    if n_workers > 1:
        try:
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                futures = [ex.submit(compute_fc_one, t) for t in tasks]
                completed = 0
                for fut in as_completed(futures):
                    process_result(fut.result())
                    completed += 1
                    if completed % 20 == 0:
                        print(f"   进度: {completed}/{len(tasks)}")
        except Exception as e:
            print(f"\n   ❌ 多进程失败: {type(e).__name__}: {e}")
            print(f"   降级到单线程继续...")
            multiprocess_failed = True
            n_done = n_skip = n_miss = 0
            errors = []
    
    if n_workers == 1 or multiprocess_failed:
        for i, t in enumerate(tasks, 1):
            process_result(compute_fc_one(t))
            if i % 20 == 0:
                print(f"   进度: {i}/{len(tasks)}")
    
    print(f"\n   新生成: {n_done}, 已存在: {n_skip}, 缺失/失败: {n_miss}")
    if errors:
        print(f"   ⚠️ 错误（前 10 个）:")
        for e in errors[:10]:
            print(e)
    
    # ===== Step 3.2: 三组对比 =====
    print(f"\n--- Step 3.2: 三组对比 ---")
    
    def load_group_fc(rows):
        fcs = []
        for _, r in rows.iterrows():
            f = OUTPUT_DIR / "fc_matrices" / f"{r['bids_id']}_fc.npy"
            if f.exists():
                fcs.append(np.load(f))
        return np.stack(fcs) if fcs else None
    
    contrasts = [
        {
            'name': 'PDOFF_vs_PDON', 'paired': True,
            'a': master_clean[(master_clean['group']=='PD') & (master_clean['session']=='OFF')].sort_values('pair_id'),
            'b': master_clean[(master_clean['group']=='PD') & (master_clean['session']=='ON')].sort_values('pair_id'),
        },
        {
            'name': 'PDOFF_vs_HC', 'paired': False,
            'a': master_clean[(master_clean['group']=='PD') & (master_clean['session']=='OFF')],
            'b': master_clean[master_clean['group']=='HC'],
        },
        {
            'name': 'PDON_vs_HC', 'paired': False,
            'a': master_clean[(master_clean['group']=='PD') & (master_clean['session']=='ON')],
            'b': master_clean[master_clean['group']=='HC'],
        },
    ]
    
    iu = np.triu_indices(n_rois, k=1)
    
    for c in contrasts:
        print(f"\n🔬 {c['name']}:")
        fc_a = load_group_fc(c['a'])
        fc_b = load_group_fc(c['b'])
        if fc_a is None or fc_b is None:
            print(f"   ⚠ 数据不足，跳过")
            continue
        print(f"   GroupA: {fc_a.shape}, GroupB: {fc_b.shape}")
        
        t_mat = np.zeros((n_rois, n_rois))
        p_mat = np.ones((n_rois, n_rois))
        
        for i, j in zip(*iu):
            if c['paired']:
                # 配对样本数应一致
                n_min = min(len(fc_a), len(fc_b))
                t, p = stats.ttest_rel(fc_a[:n_min, i, j], fc_b[:n_min, i, j])
            else:
                t, p = stats.ttest_ind(fc_a[:, i, j], fc_b[:, i, j])
            t_mat[i, j] = t_mat[j, i] = t
            p_mat[i, j] = p_mat[j, i] = p
        
        # FDR 校正
        p_flat = p_mat[iu]
        # 处理 NaN
        valid = ~np.isnan(p_flat)
        p_fdr_flat = np.ones_like(p_flat)
        if valid.sum() > 0:
            _, p_fdr_valid, _, _ = multipletests(p_flat[valid], alpha=0.05, method='fdr_bh')
            p_fdr_flat[valid] = p_fdr_valid
        p_fdr_mat = np.ones_like(p_mat)
        p_fdr_mat[iu] = p_fdr_flat
        p_fdr_mat[(iu[1], iu[0])] = p_fdr_flat
        
        n_sig = (p_fdr_flat < 0.05).sum()
        n_total = len(iu[0])
        print(f"   FDR 显著边: {n_sig}/{n_total} ({100*n_sig/n_total:.1f}%)")
        
        np.save(OUTPUT_DIR / "group_fc" / f"{c['name']}_t.npy", t_mat)
        np.save(OUTPUT_DIR / "group_fc" / f"{c['name']}_p.npy", p_mat)
        np.save(OUTPUT_DIR / "group_fc" / f"{c['name']}_p_fdr.npy", p_fdr_mat)
    
    print(f"\n✅ Step 3 完成 [{get_qc_label(args.qc)}]")
    print(f"输出: {OUTPUT_DIR}/")


# ⭐ 关键：Windows/WSL 多进程必须的入口守卫
if __name__ == '__main__':
    main()
