"""
Stage 3 - Step 2 v6: PALM 官方推荐方案
==========================================
v6 关键改动:
  - 严格按 PALM 官方文档语法（来自 fsl.fmrib.ox.ac.uk/fsl/docs/statistics/palm/examples.html）
  - 用 GIFTI (.func.gii) 而不是 fake-NIFTI
  - 必须的参数:
      -tfce2D    告诉 PALM 这是表面分析（缺这个会出 "data" 字段错误）
      -s surface area     表面文件 + 顶点面积文件（PALM 官方要求两个）
  - 在 .m 脚本里强制 cifti-matlab gifti 路径优先（解决工具箱冲突）

参考语法:
  palm -i data_L.func.gii -d design.mat -t design.con -o results -T -tfce2D \
       -s L_midthickness.surf.gii L_area.func.gii -logp -n 5000 -accel tail
"""

import os
import subprocess
import urllib.request
import pandas as pd
import numpy as np
import nibabel as nib
from pathlib import Path
from qc_config import parse_args, get_clean_master, get_output_dir, get_qc_label

args = parse_args()
print(f"\n{'='*70}\nStage 3 - Step 2 v6: PALM 官方语法 [{get_qc_label(args.qc)}]\n{'='*70}\n")

NORM_DIR = get_output_dir("normalized_metrics", args.qc)
OUTPUT_DIR = get_output_dir("group_stats", args.qc)
N_PERM = 5000

WINDOWS_WORKING_DIR = r"E:\Challenge_Dopa\Stage3_workdir"
PALM_MATLAB_DIR = r"D:\PALM\PALM_master"

SURFACE_DIR = Path("./surfaces")
LEFT_SURF = SURFACE_DIR / "fsLR_L_midthickness_32k.surf.gii"
RIGHT_SURF = SURFACE_DIR / "fsLR_R_midthickness_32k.surf.gii"

# 顶点面积文件（PALM 推荐用，但可选；不用的话需要省略 -s 的第二个参数）
LEFT_AREA = SURFACE_DIR / "fsLR_L_midthickness_32k_va.shape.gii"
RIGHT_AREA = SURFACE_DIR / "fsLR_R_midthickness_32k_va.shape.gii"

# ===== 自动生成顶点面积文件（如果还没有）=====
if not LEFT_AREA.exists() or not RIGHT_AREA.exists():
    print("📐 生成 fsLR midthickness 顶点面积文件...")
    for surf_in, area_out in [(LEFT_SURF, LEFT_AREA), (RIGHT_SURF, RIGHT_AREA)]:
        cmd = ['wb_command', '-surface-vertex-areas', str(surf_in), str(area_out)]
        subprocess.run(' '.join(cmd), shell=True, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"   ✓ {area_out.name}")

print(f"✓ 表面文件就绪")

master_clean, _ = get_clean_master(args.qc)

def write_design_mat(design, file_path):
    with open(file_path, 'w') as f:
        f.write(f"/NumWaves\t{design.shape[1]}\n")
        f.write(f"/NumPoints\t{design.shape[0]}\n/Matrix\n")
        for row in design:
            f.write('\t'.join([f"{v:.6f}" for v in row]) + '\n')

def write_contrast(contrast, file_path):
    with open(file_path, 'w') as f:
        f.write(f"/NumWaves\t{contrast.shape[1]}\n")
        f.write(f"/NumContrasts\t{contrast.shape[0]}\n/Matrix\n")
        for row in contrast:
            f.write('\t'.join([f"{v:.6f}" for v in row]) + '\n')

def to_windows_path(path):
    p_str = str(path).replace('\\', '/')
    if p_str.startswith('./'):
        p_str = p_str[2:]
    return f"{WINDOWS_WORKING_DIR}\\{p_str.replace('/', chr(92))}"

def cifti_to_gifti(dscalar_file, out_dir, sub_id, metric):
    out_l = out_dir / f"{sub_id}_{metric}_L.func.gii"
    out_r = out_dir / f"{sub_id}_{metric}_R.func.gii"
    if out_l.exists() and out_r.exists():
        return out_l, out_r
    cmd = ['wb_command', '-cifti-separate', str(dscalar_file), 'COLUMN',
           '-metric', 'CORTEX_LEFT', str(out_l),
           '-metric', 'CORTEX_RIGHT', str(out_r)]
    subprocess.run(' '.join(cmd), shell=True, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # 关键：转成 BASE64_BINARY（PALM 兼容格式）
    for f in [out_l, out_r]:
        cmd2 = ['wb_command', '-gifti-convert', 'BASE64_BINARY', str(f), str(f)]
        subprocess.run(' '.join(cmd2), shell=True, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out_l, out_r

def merge_giftis(file_list, output_path):
    if output_path.exists(): return
    cmd = ['wb_command', '-metric-merge', str(output_path)]
    for f in file_list:
        cmd.extend(['-metric', str(f)])
    subprocess.run(' '.join(cmd), shell=True, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cmd2 = ['wb_command', '-gifti-convert', 'BASE64_BINARY', str(output_path), str(output_path)]
    subprocess.run(' '.join(cmd2), shell=True, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

# ====================================================================
print("="*70)
print("阶段 1: 准备所有 6 个分析（每个 × 左右半球 = 12 个 PALM 任务）")
print("="*70)

analyses = [
    {'name': 'PDOFF_vs_PDON',  'metric': 'alff', 'paired': True},
    {'name': 'PDOFF_vs_PDON',  'metric': 'reho', 'paired': True},
    {'name': 'PDOFF_vs_HC',    'metric': 'alff', 'paired': False, 'group': 'OFF'},
    {'name': 'PDOFF_vs_HC',    'metric': 'reho', 'paired': False, 'group': 'OFF'},
    {'name': 'PDON_vs_HC',     'metric': 'alff', 'paired': False, 'group': 'ON'},
    {'name': 'PDON_vs_HC',     'metric': 'reho', 'paired': False, 'group': 'ON'},
]

palm_jobs = []
split_cache_dir = OUTPUT_DIR / "_split_cache"
split_cache_dir.mkdir(exist_ok=True)

for ana in analyses:
    name, metric, paired = ana['name'], ana['metric'], ana['paired']
    print(f"\n📋 准备: {name} ({metric.upper()})")
    
    out_dir = OUTPUT_DIR / f"{name}_{metric}"
    out_dir.mkdir(exist_ok=True)
    
    if list(out_dir.glob(f"palm_*_L_tfce_tstat_fwep*")) and \
       list(out_dir.glob(f"palm_*_R_tfce_tstat_fwep*")):
        print(f"   ⏭  已跑过，跳过")
        continue
    
    if name == 'PDOFF_vs_PDON':
        off_rows = master_clean[(master_clean['group']=='PD') & (master_clean['session']=='OFF')].sort_values('pair_id')
        on_rows  = master_clean[(master_clean['group']=='PD') & (master_clean['session']=='ON')].sort_values('pair_id')
        pair_ids = sorted(set(off_rows['pair_id']) & set(on_rows['pair_id']))
        n_pairs = len(pair_ids)
        print(f"   配对 n={n_pairs}")
        
        sub_ids = []
        for pid in pair_ids:
            off_id = off_rows[off_rows['pair_id']==pid].iloc[0]['bids_id']
            on_id  = on_rows[on_rows['pair_id']==pid].iloc[0]['bids_id']
            sub_ids.append(off_id)
            sub_ids.append(on_id)
        
        fd_off = off_rows.set_index('pair_id').loc[pair_ids, 'mean_fd'].values
        fd_on  = on_rows.set_index('pair_id').loc[pair_ids, 'mean_fd'].values
        fd = np.empty(2*n_pairs); fd[0::2] = fd_off; fd[1::2] = fd_on
        
        group = np.empty(2*n_pairs); group[0::2] = 1; group[1::2] = -1
        design = np.column_stack([group, fd - fd.mean()])
        contrast = np.array([[1, 0]])
        eb = np.repeat(np.arange(1, n_pairs+1), 2)
        eb_file = out_dir / "exchange_block.csv"
        np.savetxt(eb_file, eb, fmt='%d')
    else:
        pd_rows = master_clean[(master_clean['group']=='PD') & (master_clean['session']==ana['group'])]
        hc_rows = master_clean[master_clean['group']=='HC']
        n_pd, n_hc = len(pd_rows), len(hc_rows)
        print(f"   PD-{ana['group']} n={n_pd}, HC n={n_hc}")
        
        sub_ids = list(pd_rows['bids_id']) + list(hc_rows['bids_id'])
        
        group = np.concatenate([np.ones(n_pd), -np.ones(n_hc)])
        age = np.concatenate([pd_rows['age'].values, hc_rows['age'].values])
        sex = np.concatenate([pd_rows['sex'].values, hc_rows['sex'].values])
        fd  = np.concatenate([pd_rows['mean_fd'].values, hc_rows['mean_fd'].values])
        
        design = np.column_stack([group, age - age.mean(), sex - sex.mean(), fd - fd.mean()])
        contrast = np.array([[1, 0, 0, 0]])
        eb_file = None
    
    print(f"   拆分 {len(sub_ids)} 个被试 GIFTI...")
    left_files = []
    right_files = []
    for sub_id in sub_ids:
        z_file = NORM_DIR / f"{metric}_z" / f"{sub_id}_{metric}_z.dscalar.nii"
        if not z_file.exists():
            print(f"   ⚠ 缺失: {z_file.name}")
            left_files = right_files = None
            break
        l, r = cifti_to_gifti(z_file, split_cache_dir, sub_id, metric)
        left_files.append(l)
        right_files.append(r)
    
    if left_files is None:
        continue
    
    merged_L = out_dir / f"merged_L_{metric}.func.gii"
    merged_R = out_dir / f"merged_R_{metric}.func.gii"
    merge_giftis(left_files, merged_L)
    merge_giftis(right_files, merged_R)
    
    design_file = out_dir / "design.mat"
    contrast_file = out_dir / "design.con"
    write_design_mat(design, design_file)
    write_contrast(contrast, contrast_file)
    
    for hemi, merged, surf, area in [
        ('L', merged_L, LEFT_SURF, LEFT_AREA),
        ('R', merged_R, RIGHT_SURF, RIGHT_AREA),
    ]:
        prefix = out_dir / f"palm_{metric}_{hemi}"
        if list(out_dir.glob(f"palm_{metric}_{hemi}_tfce_tstat_fwep*")):
            continue
        palm_jobs.append({
            'name': f"{name}_{metric}_{hemi}",
            'merged': merged,
            'design': design_file,
            'contrast': contrast_file,
            'surface': surf,
            'area': area,
            'prefix': prefix,
            'eb_file': eb_file,
        })

# ====================================================================
print(f"\n{'='*70}")
print(f"阶段 2: 生成 MATLAB 脚本（{len(palm_jobs)} 个任务）")
print(f"{'='*70}")

if not palm_jobs:
    print("\n所有任务都已跑过")
    exit(0)

matlab_script = OUTPUT_DIR / f"run_palm_step2_{args.qc}.m"

with open(matlab_script, 'w', encoding='utf-8') as f:
    f.write(f"% PALM Step 2 v6 (官方语法): [{get_qc_label(args.qc)}]\n")
    f.write(f"% 共 {len(palm_jobs)} 个任务\n\n")
    
    # ⭐ 关键：先彻底清除路径，然后按正确顺序加载
    f.write(f"% 步骤 1: 清除所有路径（避免 SPM/REST/SUIT 等冲突）\n")
    f.write(f"restoredefaultpath; rehash toolboxcache;\n\n")
    
    f.write(f"% 步骤 2: 先加 cifti-matlab（让它的 gifti 优先）\n")
    f.write(f"addpath('{PALM_MATLAB_DIR}\\\\lib\\\\cifti-matlab\\\\ft_cifti', '-begin');\n\n")
    
    f.write(f"% 步骤 3: 加载 PALM 主体\n")
    f.write(f"addpath(genpath('{PALM_MATLAB_DIR}'));\n\n")
    
    f.write(f"% 步骤 4: 强制 cifti-matlab 在最前\n")
    f.write(f"addpath('{PALM_MATLAB_DIR}\\\\lib\\\\cifti-matlab\\\\ft_cifti', '-begin');\n\n")
    
    f.write(f"% 验证\n")
    f.write(f"fprintf('使用的 gifti 工具：\\n');\n")
    f.write(f"which gifti -all\n\n")
    
    f.write(f"fprintf('开始 {len(palm_jobs)} 个 PALM 任务...\\n');\n")
    f.write(f"total_tic = tic;\n\n")
    
    for i, job in enumerate(palm_jobs, 1):
        f.write(f"\n% ============ {i}/{len(palm_jobs)}: {job['name']} ============\n")
        f.write(f"fprintf('\\n[{i}/{len(palm_jobs)}] {job['name']}...\\n');\n")
        f.write(f"task_tic = tic;\n")
        f.write(f"try\n")
        
        merged_w = to_windows_path(job['merged'])
        design_w = to_windows_path(job['design'])
        contr_w  = to_windows_path(job['contrast'])
        surf_w   = to_windows_path(job['surface'])
        area_w   = to_windows_path(job['area'])
        prefix_w = to_windows_path(job['prefix'])
        
        # ⭐ PALM 官方完整语法：-tfce2D 必须有，-s 跟 surface + area 两个文件
        cmd_parts = [
            f"'-i', '{merged_w}'",
            f"'-d', '{design_w}'",
            f"'-t', '{contr_w}'",
            f"'-o', '{prefix_w}'",
            "'-T'",
            "'-tfce2D'",  # ⭐ 关键：表面 TFCE 标志
            f"'-s', '{surf_w}', '{area_w}'",  # ⭐ 关键：surface + area 两个文件
            f"'-n', '{N_PERM}'",
            "'-accel', 'tail'",
            "'-logp'",
        ]
        if job['eb_file'] is not None:
            eb_w = to_windows_path(job['eb_file'])
            cmd_parts.append(f"'-eb', '{eb_w}'")
            cmd_parts.append(f"'-vg', 'auto'")
        
        f.write(f"    palm({', '.join(cmd_parts)});\n")
        f.write(f"    fprintf('  ✓ 完成，耗时 %.1f 分钟\\n', toc(task_tic)/60);\n")
        f.write(f"catch ME\n")
        f.write(f"    fprintf('  ✗ 失败: %s\\n', ME.message);\n")
        f.write(f"end\n")
    
    f.write(f"\nfprintf('\\n所有任务结束！总耗时 %.1f 分钟\\n', toc(total_tic)/60);\n")

print(f"\n✅ MATLAB 脚本: {matlab_script}")
print(f"\n📌 在 MATLAB 命令窗口执行:")
print(f"   run('{to_windows_path(matlab_script)}')")
print(f"\n⚠️ 注意：如果第一次执行报路径错误，先在 MATLAB 里执行：")
print(f"   restoredefaultpath; rehash toolboxcache;")
