"""
Stage 3 - Step 1 v3: 标准化 + 个体 ΔT-map（健壮版）
==========================================
v3 更新（针对 BrokenProcessPool 错误）:
  - 自动检测可用内存，动态调整进程数
  - 子进程崩溃时降级到单线程模式
  - 详细错误诊断（哪个文件读不出、哪个被试出问题）
  - BLAS 线程数限制，避免嵌套并行冲突

用法:
  python stage3_step1_normalize.py --qc lenient                # 自动模式
  python stage3_step1_normalize.py --qc lenient --single-thread # 强制单线程
  python stage3_step1_normalize.py --qc lenient --n-workers 4  # 手动指定 4 进程
"""

import os

# ⚠️ 必须在 import numpy 之前设置 BLAS 线程数
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

import sys
import argparse
import subprocess
import pandas as pd
import numpy as np
import nibabel as nib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from qc_config import get_clean_master, get_output_dir, get_qc_label, DATA_ROOT

# ===== 自定义参数解析 =====
parser = argparse.ArgumentParser()
parser.add_argument('--qc', choices=['lenient', 'strict'], default='lenient')
parser.add_argument('--single-thread', action='store_true',
                    help='强制单线程模式')
parser.add_argument('--n-workers', type=int, default=0,
                    help='手动指定进程数 (0=自动)')
args = parser.parse_args()

# 尝试导入 psutil（不一定装了）
try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

def get_safe_n_workers(default_max=8):
    """根据可用内存动态决定进程数"""
    if args.single_thread:
        return 1
    if args.n_workers > 0:
        return args.n_workers
    
    if HAS_PSUTIL:
        available_gb = psutil.virtual_memory().available / (1024**3)
        # 每个进程预留 1 GB（保守，因为 cifti 文件可能很大）
        safe = int(available_gb / 1.0)
        safe = max(1, min(safe, default_max, os.cpu_count()))
        print(f"   可用内存: {available_gb:.1f} GB → 进程数: {safe}")
        return safe
    else:
        print(f"   未装 psutil，默认 4 进程")
        return 4

ALFF_DIR = DATA_ROOT / "alff_64k"
REHO_DIR = DATA_ROOT / "reho_64k"

print(f"\n{'='*70}\nStage 3 - Step 1 v3: 标准化 + ΔT-map [{get_qc_label(args.qc)}]\n{'='*70}\n")

OUTPUT_DIR = get_output_dir("normalized_metrics", args.qc)
(OUTPUT_DIR / "alff_z").mkdir(exist_ok=True)
(OUTPUT_DIR / "reho_z").mkdir(exist_ok=True)
(OUTPUT_DIR / "individual_delta").mkdir(exist_ok=True)

master_clean, _ = get_clean_master(args.qc)
print(f"\n开始处理 {len(master_clean)} 个 session...")

def zscore_dscalar_safe(in_file, out_file):
    """单个被试的 z-score（带详细错误处理）"""
    try:
        img = nib.load(str(in_file))
        data = img.get_fdata().squeeze()
        
        valid = ~(np.isnan(data) | (data == 0))
        if valid.sum() == 0:
            return ('error', "无有效值")
        
        mean = data[valid].mean()
        std = data[valid].std()
        if std == 0 or np.isnan(std):
            return ('error', "std=0 或 NaN")
        
        z = np.zeros_like(data)
        z[valid] = (data[valid] - mean) / std
        
        new_img = nib.Cifti2Image(z.reshape(1, -1).astype(np.float32),
                                  header=img.header, nifti_header=img.nifti_header)
        new_img.to_filename(str(out_file))
        return ('done', None)
    except Exception as e:
        return ('error', f"{type(e).__name__}: {str(e)[:200]}")

def process_one(task):
    """worker 函数"""
    bids_id, metric, in_file, out_file = task
    if out_file.exists():
        return ('skip', bids_id, metric, None)
    if not in_file.exists():
        return ('miss', bids_id, metric, str(in_file.name))
    
    status, err = zscore_dscalar_safe(in_file, out_file)
    return (status, bids_id, metric, err)

# ===== Step 1.1 =====
print(f"\n--- Step 1.1: ALFF/ReHo z-score 标准化 ---")

tasks = []
for _, row in master_clean.iterrows():
    bids_id = row['bids_id']
    for metric, src_dir in [('alff', ALFF_DIR), ('reho', REHO_DIR)]:
        if metric == 'alff':
            in_file = src_dir / f"{bids_id}_task-rest_space-fsLR_den-64k_stat-alff_desc-smooth_boldmap.dscalar.nii"
        else:
            in_file = src_dir / f"{bids_id}_task-rest_space-fsLR_den-64k_stat-reho_boldmap.dscalar.nii"
        out_file = OUTPUT_DIR / f"{metric}_z" / f"{bids_id}_{metric}_z.dscalar.nii"
        tasks.append((bids_id, metric, in_file, out_file))

print(f"   总任务数: {len(tasks)}")
n_workers = get_safe_n_workers()
print(f"   并行进程: {n_workers}")

n_done = {'alff': 0, 'reho': 0}
n_skip = {'alff': 0, 'reho': 0}
n_miss = {'alff': 0, 'reho': 0}
n_err  = {'alff': 0, 'reho': 0}
errors = []

def process_result(result):
    status, bids_id, metric, info = result
    if status == 'done':   n_done[metric] += 1
    elif status == 'skip': n_skip[metric] += 1
    elif status == 'miss':
        n_miss[metric] += 1
        errors.append(f"  [缺失] {bids_id} {metric}: {info}")
    elif status == 'error':
        n_err[metric] += 1
        errors.append(f"  [错误] {bids_id} {metric}: {info}")

def run_serial(tasks):
    """单线程执行"""
    for i, t in enumerate(tasks, 1):
        process_result(process_one(t))
        if i % 20 == 0:
            print(f"   进度: {i}/{len(tasks)}")

# 尝试多进程，失败则降级
multiprocess_succeeded = False
if n_workers > 1:
    try:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futures = [ex.submit(process_one, t) for t in tasks]
            completed = 0
            for fut in as_completed(futures):
                process_result(fut.result())
                completed += 1
                if completed % 20 == 0:
                    print(f"   进度: {completed}/{len(tasks)}")
        multiprocess_succeeded = True
    except Exception as e:
        print(f"\n   ❌ 多进程失败: {type(e).__name__}: {e}")
        print(f"   切换单线程模式继续...")
        # 重置统计
        n_done = {'alff': 0, 'reho': 0}
        n_skip = {'alff': 0, 'reho': 0}
        n_miss = {'alff': 0, 'reho': 0}
        n_err  = {'alff': 0, 'reho': 0}
        errors = []
        run_serial(tasks)
else:
    run_serial(tasks)

print(f"\n   ALFF: {n_done['alff']} 新, {n_skip['alff']} 跳过, {n_miss['alff']} 缺失, {n_err['alff']} 错误")
print(f"   ReHo: {n_done['reho']} 新, {n_skip['reho']} 跳过, {n_miss['reho']} 缺失, {n_err['reho']} 错误")

if errors:
    print(f"\n   ⚠️ 详细错误（前 10 个）:")
    for e in errors[:10]:
        print(e)
    if len(errors) > 10:
        print(f"   ... 还有 {len(errors)-10} 个")

# ===== Step 1.2: 个体 ΔT-map =====
print(f"\n--- Step 1.2: 个体 ΔT-map (ON - OFF) ---")
pd_off = master_clean[(master_clean['group']=='PD') & (master_clean['session']=='OFF')]
pd_on  = master_clean[(master_clean['group']=='PD') & (master_clean['session']=='ON')]
complete_pairs = sorted(set(pd_off['pair_id']) & set(pd_on['pair_id']))
print(f"  完整 PD 配对: {len(complete_pairs)} 对")

def make_delta_safe(args_tuple):
    pair_id, metric, off_f, on_f, out_f = args_tuple
    if out_f.exists():
        return ('skip', pair_id, metric, None)
    if not (off_f.exists() and on_f.exists()):
        return ('miss', pair_id, metric, 'OFF/ON 缺失')
    try:
        cmd = ['wb_command', '-cifti-math', '"on - off"', str(out_f),
               '-var', 'on', str(on_f), '-var', 'off', str(off_f)]
        r = subprocess.run(' '.join(cmd), shell=True,
                          stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if r.returncode != 0:
            return ('error', pair_id, metric, r.stderr.decode()[:200])
        return ('done', pair_id, metric, None)
    except Exception as e:
        return ('error', pair_id, metric, str(e)[:200])

delta_tasks = []
for pair_id in complete_pairs:
    off_id = pd_off[pd_off['pair_id']==pair_id].iloc[0]['bids_id']
    on_id  = pd_on[pd_on['pair_id']==pair_id].iloc[0]['bids_id']
    for metric in ['alff', 'reho']:
        off_f = OUTPUT_DIR / f"{metric}_z" / f"{off_id}_{metric}_z.dscalar.nii"
        on_f  = OUTPUT_DIR / f"{metric}_z" / f"{on_id}_{metric}_z.dscalar.nii"
        out_f = OUTPUT_DIR / "individual_delta" / f"{pair_id}_d{metric.upper()}.dscalar.nii"
        delta_tasks.append((pair_id, metric, off_f, on_f, out_f))

n_delta = {'alff': 0, 'reho': 0}
delta_errors = []

# Δmap 计算更轻量，用单线程也很快
for t in delta_tasks:
    status, pair_id, metric, info = make_delta_safe(t)
    if status == 'done': n_delta[metric] += 1
    elif status == 'error':
        delta_errors.append(f"  [错误] {pair_id} {metric}: {info}")

print(f"  生成 ΔALFF: {n_delta['alff']}, ΔReHo: {n_delta['reho']}")
if delta_errors:
    print(f"  ⚠️ 错误（前 5 个）:")
    for e in delta_errors[:5]:
        print(e)

# ===== 总结 =====
print(f"\n✅ Step 1 完成 [{get_qc_label(args.qc)}]")
print(f"输出目录: {OUTPUT_DIR}/")
n_alff = len(list((OUTPUT_DIR/'alff_z').glob('*.dscalar.nii')))
n_reho = len(list((OUTPUT_DIR/'reho_z').glob('*.dscalar.nii')))
n_delta_files = len(list((OUTPUT_DIR/'individual_delta').glob('*.dscalar.nii')))
print(f"  alff_z/             {n_alff} 文件")
print(f"  reho_z/             {n_reho} 文件")
print(f"  individual_delta/   {n_delta_files} 文件")

total_errors = sum(n_err.values()) + sum(n_miss.values()) + len(delta_errors)
if total_errors > 0:
    print(f"\n⚠️ 共 {total_errors} 个错误/缺失")
