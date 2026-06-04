"""
PALM 并行调度器 - 一次性跑完所有 PALM 任务
========================================
针对 AMD 9950X3D (16 核 32 线程, 128 GB) 优化:
  - 8 个 MATLAB 进程并行
  - 每实例 BLAS 限制 2 线程
  - 总任务: step2 (12) + step4 (20) = 32 个
  - 预计时长: 45-60 分钟

特性:
  - 自动跳过已完成任务（看 fwep 文件存在）
  - 每个任务独立日志
  - 实时进度监控
  - 任意任务失败不影响其他

用法:
  python run_all_palm.py --qc lenient
  python run_all_palm.py --qc lenient --workers 8     # 自定义并行数
  python run_all_palm.py --qc lenient --dry-run       # 只列出任务不实际跑
"""

import os
import sys
import re
import argparse
import subprocess
import time
import datetime
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from qc_config import get_output_dir, get_qc_label

# ===== 路径配置 =====
WINDOWS_WORKING_DIR = r"E:\Challenge_Dopa\Stage3_workdir"
PALM_MATLAB_DIR = r"D:\PALM\PALM_master"
SURFACES_DIR = r"E:\Challenge_Dopa\Stage3_workdir\surfaces"

# MATLAB 可执行文件路径（如果你的 MATLAB 在别处，改这里）
MATLAB_EXE = r"C:\Program Files\MATLAB\R2024b\bin\matlab.exe"

# ===== 任务发现 =====
def discover_step2_tasks(qc):
    """扫描 step2 group_stats 目录，找出未完成的任务"""
    base = get_output_dir("group_stats", qc)
    tasks = []
    
    analyses = [
        {'name': 'PDOFF_vs_PDON', 'metric': 'alff', 'paired': True},
        {'name': 'PDOFF_vs_PDON', 'metric': 'reho', 'paired': True},
        {'name': 'PDOFF_vs_HC',   'metric': 'alff', 'paired': False},
        {'name': 'PDOFF_vs_HC',   'metric': 'reho', 'paired': False},
        {'name': 'PDON_vs_HC',    'metric': 'alff', 'paired': False},
        {'name': 'PDON_vs_HC',    'metric': 'reho', 'paired': False},
    ]
    
    for ana in analyses:
        d = base / f"{ana['name']}_{ana['metric']}"
        if not d.exists(): continue
        
        for hemi in ['L', 'R']:
            merged = d / f"merged_{hemi}_{ana['metric']}.func.gii"
            if not merged.exists(): continue
            
            prefix = d / f"palm_{ana['metric']}_{hemi}"
            
            # 检查是否已完成（_fwep 文件是最后输出之一）
            done = list(d.glob(f"palm_{ana['metric']}_{hemi}_tfce_?stat_fwep*"))
            if done:
                continue
            
            tasks.append({
                'kind': 'step2',
                'name': f"{ana['name']}_{ana['metric']}_{hemi}",
                'merged': merged,
                'design': d / "design.mat",
                'contrast': d / "design.con",
                'prefix': prefix,
                'surface_L': SURFACES_DIR + r"\fsLR_L_midthickness_32k.surf.gii",
                'surface_R': SURFACES_DIR + r"\fsLR_R_midthickness_32k.surf.gii",
                'area_L': SURFACES_DIR + r"\fsLR_L_midthickness_32k_va.shape.gii",
                'area_R': SURFACES_DIR + r"\fsLR_R_midthickness_32k_va.shape.gii",
                'hemi': hemi,
                'paired': ana['paired'],
                'eb_file': d / "exchange_block.csv" if ana['paired'] else None,
            })
    
    return tasks


def discover_step4_tasks(qc):
    """扫描 step4 symptom_correlation 目录"""
    base = get_output_dir("symptom_correlation", qc)
    if not base.exists():
        return []
    
    tasks = []
    symptoms = ['total', 'tremor', 'rigidity', 'bradykinesia', 'axial']
    metrics = ['alff', 'reho']
    
    for symptom in symptoms:
        for metric in metrics:
            d = base / f"{symptom}_{metric}"
            if not d.exists(): continue
            
            for hemi in ['L', 'R']:
                merged = d / f"merged_{hemi}_d{metric}.func.gii"
                if not merged.exists(): continue
                
                prefix = d / f"palm_{symptom}_{metric}_{hemi}"
                done = list(d.glob(f"palm_{symptom}_{metric}_{hemi}_tfce_?stat_fwep*"))
                if done:
                    continue
                
                tasks.append({
                    'kind': 'step4',
                    'name': f"{symptom}_{metric}_{hemi}",
                    'merged': merged,
                    'design': d / "design.mat",
                    'contrast': d / "design.con",
                    'prefix': prefix,
                    'surface_L': SURFACES_DIR + r"\fsLR_L_midthickness_32k.surf.gii",
                    'surface_R': SURFACES_DIR + r"\fsLR_R_midthickness_32k.surf.gii",
                    'area_L': SURFACES_DIR + r"\fsLR_L_midthickness_32k_va.shape.gii",
                    'area_R': SURFACES_DIR + r"\fsLR_R_midthickness_32k_va.shape.gii",
                    'hemi': hemi,
                    'paired': False,  # step4 都是相关分析，不是配对
                    'eb_file': None,
                })
    
    return tasks


def to_windows_path(path):
    """Path -> Windows 风格字符串"""
    if isinstance(path, str):
        return path
    p_str = str(path).replace('/', '\\')
    if p_str.startswith('.\\'):
        # 相对路径转绝对
        p_str = p_str.replace('.\\', WINDOWS_WORKING_DIR + '\\', 1)
    return p_str


def build_matlab_script(task, log_file):
    """生成单任务 MATLAB 脚本"""
    surf = task['surface_L'] if task['hemi'] == 'L' else task['surface_R']
    area = task['area_L'] if task['hemi'] == 'L' else task['area_R']
    
    palm_args = [
        f"'-i', '{to_windows_path(task['merged'])}'",
        f"'-d', '{to_windows_path(task['design'])}'",
        f"'-t', '{to_windows_path(task['contrast'])}'",
        f"'-o', '{to_windows_path(task['prefix'])}'",
        "'-T'",
        "'-tfce2D'",
        f"'-s', '{surf}', '{area}'",
        "'-n', '5000'",
        "'-accel', 'tail'",
        "'-fdr'",
        "'-logp'",
    ]
    if task['eb_file']:
        palm_args.append(f"'-eb', '{to_windows_path(task['eb_file'])}'")
        palm_args.append("'-vg', 'auto'")
    
    palm_call = ', '.join(palm_args)
    
    script = f"""% Auto-generated PALM task: {task['name']}
% Started: {datetime.datetime.now()}
maxNumCompThreads(2);  % 限制 BLAS 线程
restoredefaultpath; rehash toolboxcache;
addpath('{PALM_MATLAB_DIR}\\\\lib\\\\cifti-matlab\\\\ft_cifti', '-begin');
addpath(genpath('{PALM_MATLAB_DIR}'));
addpath('{PALM_MATLAB_DIR}\\\\lib\\\\cifti-matlab\\\\ft_cifti', '-begin');
fprintf('Task: {task['name']}\\n');
fprintf('Started: %s\\n', datestr(now));
total_tic = tic;
try
    palm({palm_call});
    fprintf('SUCCESS: %.1f minutes\\n', toc(total_tic)/60);
    exit(0);
catch ME
    fprintf('FAILED: %s\\n', ME.message);
    fprintf('%s\\n', getReport(ME));
    exit(1);
end
"""
    return script


def run_one_task(args_tuple):
    """在子进程里跑一个 PALM 任务（启动一个 MATLAB 实例）"""
    task, log_dir = args_tuple
    
    log_file = log_dir / f"{task['name']}.log"
    script_file = log_dir / f"{task['name']}.m"
    
    # 写 .m 脚本
    script = build_matlab_script(task, log_file)
    script_file.write_text(script, encoding='utf-8')
    
    # 启动 MATLAB（无 GUI、无桌面、无 splash）
    cmd = [
        MATLAB_EXE,
        '-batch',
        f"run('{script_file}')",
    ]
    
    start = time.time()
    try:
        with open(log_file, 'w', encoding='utf-8') as f:
            f.write(f"Command: {' '.join(cmd)}\n")
            f.write(f"Started: {datetime.datetime.now()}\n\n")
            f.flush()
            
            result = subprocess.run(
                cmd,
                stdout=f,
                stderr=subprocess.STDOUT,
                timeout=3600,  # 1 小时超时单任务
            )
        
        elapsed = (time.time() - start) / 60
        return {
            'name': task['name'],
            'success': result.returncode == 0,
            'elapsed_min': elapsed,
            'log': str(log_file),
        }
    except subprocess.TimeoutExpired:
        return {
            'name': task['name'],
            'success': False,
            'elapsed_min': 60,
            'log': str(log_file),
            'error': 'TIMEOUT (>60min)'
        }
    except Exception as e:
        return {
            'name': task['name'],
            'success': False,
            'elapsed_min': (time.time() - start) / 60,
            'log': str(log_file),
            'error': str(e),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--qc', choices=['lenient', 'strict'], default='lenient')
    parser.add_argument('--workers', type=int, default=8, help='并行 MATLAB 实例数')
    parser.add_argument('--dry-run', action='store_true', help='只列出任务不实际跑')
    parser.add_argument('--only-step2', action='store_true')
    parser.add_argument('--only-step4', action='store_true')
    args = parser.parse_args()
    
    print(f"\n{'='*70}")
    print(f"PALM 并行调度器 [{get_qc_label(args.qc)}]")
    print(f"并行数: {args.workers}, MATLAB: {MATLAB_EXE}")
    print(f"{'='*70}\n")
    
    # 检查 MATLAB
    if not Path(MATLAB_EXE).exists():
        print(f"❌ 找不到 MATLAB: {MATLAB_EXE}")
        print(f"   请编辑脚本顶部的 MATLAB_EXE 路径")
        sys.exit(1)
    
    # 收集任务
    tasks = []
    if not args.only_step4:
        s2 = discover_step2_tasks(args.qc)
        print(f"Step 2 待跑任务: {len(s2)}")
        tasks.extend(s2)
    if not args.only_step2:
        s4 = discover_step4_tasks(args.qc)
        print(f"Step 4 待跑任务: {len(s4)}")
        tasks.extend(s4)
    
    if not tasks:
        print("\n✅ 所有任务都已完成！")
        return
    
    print(f"\n总任务数: {len(tasks)}")
    print(f"预计时长: {len(tasks) * 12 / args.workers:.0f}-{len(tasks) * 15 / args.workers:.0f} 分钟\n")
    
    print("待跑任务:")
    for i, t in enumerate(tasks, 1):
        print(f"  {i:2d}. [{t['kind']}] {t['name']}")
    
    if args.dry_run:
        print("\n--dry-run 模式，未实际启动")
        return
    
    # 准备日志目录
    log_dir = Path(WINDOWS_WORKING_DIR.replace('\\', '/')) / "palm_logs"
    log_dir.mkdir(exist_ok=True)
    
    print(f"\n日志目录: {log_dir}")
    print(f"开始时间: {datetime.datetime.now()}")
    print(f"\n{'='*70}\n")
    
    # 并行执行
    start = time.time()
    completed = 0
    failed = []
    
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(run_one_task, (t, log_dir)): t for t in tasks}
        
        for fut in as_completed(futures):
            result = fut.result()
            completed += 1
            
            elapsed_total = (time.time() - start) / 60
            status = "✓" if result['success'] else "✗"
            
            print(f"[{completed:2d}/{len(tasks)}] {status} {result['name']}: "
                  f"{result['elapsed_min']:.1f} 分钟  "
                  f"(总进度: {elapsed_total:.1f} min)")
            
            if not result['success']:
                failed.append(result)
                print(f"        日志: {result['log']}")
                if 'error' in result:
                    print(f"        错误: {result['error']}")
    
    total = (time.time() - start) / 60
    print(f"\n{'='*70}")
    print(f"全部结束！总耗时: {total:.1f} 分钟")
    print(f"成功: {len(tasks) - len(failed)}, 失败: {len(failed)}")
    if failed:
        print(f"\n失败任务（看日志诊断）:")
        for f in failed:
            print(f"  - {f['name']}: {f['log']}")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    main()
