"""
Stage 3 - Step 4 v5: 症状-脑改变相关分析（PALM 官方语法）
==========================================
v5 关键修复（与 step2 v6 同步）:
  - 加 -tfce2D 参数（必需！否则 TFCE 用错算法）
  - -s 跟两个文件: surface + area（PALM 官方要求）
  - 自动生成顶点面积文件（如果还没有）
  - 加 restoredefaultpath + 强制 cifti-matlab 优先（避免 SPM 冲突）
  - 加 BASE64_BINARY 转换（PALM 兼容格式）

设计:
  对每个 PD 患者，用其 ΔT-map（dalff/dreho = ON-OFF 改变）做
  vertex-wise 与症状改善（symptom_change）的相关分析。
  
  设计矩阵: [symptom_rate, age, sex, duration, LEDD] (5 列)
  对比: [1, 0, 0, 0, 0] (检验症状改善与脑改变的相关性)
"""

import os
import sys
import subprocess
import pandas as pd
import numpy as np
from pathlib import Path
from qc_config import parse_args, get_clean_master, get_output_dir, get_qc_label, DATA_ROOT

args = parse_args()
print(f"\n{'='*70}\nStage 3 - Step 4 v5: 症状相关 [{get_qc_label(args.qc)}]\n{'='*70}\n")

# ===== 配置 =====
NORM_DIR = get_output_dir("normalized_metrics", args.qc)
DELTA_DIR = NORM_DIR / "individual_delta"  # ΔT-map 目录
OUTPUT_DIR = get_output_dir("symptom_correlation", args.qc)
N_PERM = 5000

WINDOWS_WORKING_DIR = r"E:\Challenge_Dopa\Stage3_workdir"
PALM_MATLAB_DIR = r"D:\PALM\PALM_master"

SURFACE_DIR = Path("./surfaces")
LEFT_SURF = SURFACE_DIR / "fsLR_L_midthickness_32k.surf.gii"
RIGHT_SURF = SURFACE_DIR / "fsLR_R_midthickness_32k.surf.gii"
LEFT_AREA = SURFACE_DIR / "fsLR_L_midthickness_32k_va.shape.gii"
RIGHT_AREA = SURFACE_DIR / "fsLR_R_midthickness_32k_va.shape.gii"

# ===== 自动生成顶点面积文件（若缺失） =====
if not LEFT_AREA.exists() or not RIGHT_AREA.exists():
    print("📐 生成 fsLR midthickness 顶点面积文件...")
    for surf_in, area_out in [(LEFT_SURF, LEFT_AREA), (RIGHT_SURF, RIGHT_AREA)]:
        if area_out.exists(): continue
        cmd = ['wb_command', '-surface-vertex-areas', str(surf_in), str(area_out)]
        subprocess.run(' '.join(cmd), shell=True, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"   ✓ {area_out.name}")

# ===== 加载临床数据 =====
master_clean, _ = get_clean_master(args.qc)

# 宽表用于症状数据（包含 OFF/ON 各亚分量表）
WIDE_TABLE = DATA_ROOT / "Clinical data" / "master_clinical_wide.csv"
master_wide = pd.read_csv(WIDE_TABLE)
print(f"📋 宽表 QC 方案: {args.qc}, {len(master_wide)} → ", end="")

# 与 master_clean 的 PD 配对求交集
pd_pair_ids = set(master_clean[master_clean['group']=='PD']['pair_id'].dropna().unique())
master_wide = master_wide[master_wide['pair_id'].isin(pd_pair_ids)].copy()
print(len(master_wide))

n_pd_total = len(master_wide)
print(f"有效 PD 患者: {n_pd_total} 例")

# ===== 工具函数 =====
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
    """拆分 dscalar.nii 为 L/R GIFTI，并转 BASE64_BINARY"""
    out_l = out_dir / f"{sub_id}_d{metric}_L.func.gii"
    out_r = out_dir / f"{sub_id}_d{metric}_R.func.gii"
    if out_l.exists() and out_r.exists():
        return out_l, out_r
    cmd = ['wb_command', '-cifti-separate', str(dscalar_file), 'COLUMN',
           '-metric', 'CORTEX_LEFT', str(out_l),
           '-metric', 'CORTEX_RIGHT', str(out_r)]
    subprocess.run(' '.join(cmd), shell=True, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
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
print(f"{'='*70}")
print("阶段 1: 准备 5 症状 × 2 指标 × 2 半球 = 20 个相关分析")
print(f"{'='*70}")

symptoms = [
    ('total',        'UPDRS_III_improvement_rate'),  # 总分用特殊名
    ('tremor',       'tremor_improvement_rate'),
    ('rigidity',     'rigidity_improvement_rate'),
    ('bradykinesia', 'bradykinesia_improvement_rate'),
    ('axial',        'axial_improvement_rate'),
]
metrics = ['alff', 'reho']

palm_jobs = []
split_cache_dir = OUTPUT_DIR / "_split_cache"
split_cache_dir.mkdir(parents=True, exist_ok=True)

for symptom, rate_col in symptoms:
    if rate_col not in master_wide.columns:
        print(f"⚠ 缺少 {rate_col}，跳过")
        continue
    
    # 过滤掉该症状缺失的病例
    df_sym = master_wide.dropna(subset=[rate_col]).copy()
    n_sym = len(df_sym)
    print(f"📋 {symptom} ({rate_col}): {n_sym} 例")
    
    if n_sym < 15:
        print(f"   ⚠ 样本太少，跳过")
        continue
    
    for metric in metrics:
        out_dir = OUTPUT_DIR / f"{symptom}_{metric}"
        out_dir.mkdir(exist_ok=True)
        
        # 已跑过则跳过
        if list(out_dir.glob(f"palm_*_L_tfce_tstat_fwep*")) and \
           list(out_dir.glob(f"palm_*_R_tfce_tstat_fwep*")):
            continue
        
        # 拆分每个病例的 ΔT-map
        left_files = []
        right_files = []
        valid_rows = []
        for _, row in df_sym.iterrows():
            pair_id = row['pair_id']
            
            # 兼容多种 pair_id 类型 (int/float/str)
            # 尝试格式化为 PD01, PD02 风格
            try:
                pid_int = int(float(pair_id))  # 先转 float 再转 int，兼容 "1.0" 等
                pid_str = f"PD{pid_int:02d}"
            except (ValueError, TypeError):
                # pair_id 已经是字符串
                pid_str = str(pair_id)
                if not pid_str.startswith('PD'):
                    pid_str = f"PD{pid_str}"
            
            # 找 ΔT-map（pair-level）
            delta_file = DELTA_DIR / f"{pid_str}_d{metric}.dscalar.nii"
            if not delta_file.exists():
                # 尝试备用命名格式
                alt_files = list(DELTA_DIR.glob(f"*{pid_str}*_d{metric}.dscalar.nii"))
                if alt_files:
                    delta_file = alt_files[0]
                else:
                    continue
            l, r = cifti_to_gifti(delta_file, split_cache_dir, pid_str, metric)
            left_files.append(l)
            right_files.append(r)
            valid_rows.append(row)
        
        if not valid_rows:
            print(f"   ⚠ {symptom}_{metric}: 找不到 ΔT-map，跳过")
            continue
        
        df_valid = pd.DataFrame(valid_rows)
        n_valid = len(df_valid)
        
        # ===== 设计矩阵: [symptom_rate, age, sex, duration, LEDD] =====
        rate = df_valid[rate_col].values
        age = df_valid['age'].values
        sex = df_valid['sex'].values
        # 兼容多种命名
        if 'disease_duration_years' in df_valid.columns:
            duration = df_valid['disease_duration_years'].values
        elif 'duration_y' in df_valid.columns:
            duration = df_valid['duration_y'].values
        else:
            duration = np.zeros(n_valid)
        if 'LEDD_mg' in df_valid.columns:
            ledd = df_valid['LEDD_mg'].values
        elif 'LEDD' in df_valid.columns:
            ledd = df_valid['LEDD'].values
        else:
            ledd = np.zeros(n_valid)
        
        # demean 协变量
        design = np.column_stack([
            rate - rate.mean(),
            age - age.mean(),
            sex - sex.mean(),
            duration - np.nanmean(duration),
            ledd - np.nanmean(ledd),
        ])
        # 处理 NaN (用 0 替代)
        design = np.nan_to_num(design, nan=0.0)
        
        contrast = np.array([[1, 0, 0, 0, 0]])  # 检验 symptom_rate 系数
        
        # 合并
        merged_L = out_dir / f"merged_L_d{metric}.func.gii"
        merged_R = out_dir / f"merged_R_d{metric}.func.gii"
        merge_giftis(left_files, merged_L)
        merge_giftis(right_files, merged_R)
        
        # 设计文件
        design_file = out_dir / "design.mat"
        contrast_file = out_dir / "design.con"
        write_design_mat(design, design_file)
        write_contrast(contrast, contrast_file)
        
        # 添加 L/R 任务
        for hemi, merged, surf, area in [
            ('L', merged_L, LEFT_SURF, LEFT_AREA),
            ('R', merged_R, RIGHT_SURF, RIGHT_AREA),
        ]:
            prefix = out_dir / f"palm_{symptom}_{metric}_{hemi}"
            if list(out_dir.glob(f"palm_{symptom}_{metric}_{hemi}_tfce_tstat_fwep*")):
                continue
            palm_jobs.append({
                'name': f"{symptom}_{metric}_{hemi}",
                'merged': merged,
                'design': design_file,
                'contrast': contrast_file,
                'surface': surf,
                'area': area,
                'prefix': prefix,
                'n': n_valid,
            })

# ====================================================================
print(f"\n{'='*70}")
print(f"阶段 2: 生成 MATLAB 脚本（{len(palm_jobs)} 个任务）")
print(f"{'='*70}")

if not palm_jobs:
    print("\n所有任务都已跑过")
    sys.exit(0)

matlab_script = OUTPUT_DIR / f"run_palm_step4_{args.qc}.m"

with open(matlab_script, 'w', encoding='utf-8') as f:
    f.write(f"% PALM Step 4 v5 (官方语法): [{get_qc_label(args.qc)}]\n")
    f.write(f"% 共 {len(palm_jobs)} 个任务\n")
    f.write(f"% 预计耗时 2-3 小时\n\n")
    
    # ⭐ 关键：路径清理 + cifti-matlab 优先
    f.write(f"% 步骤 1: 清除所有路径（避免 SPM/REST/SUIT 等冲突）\n")
    f.write(f"restoredefaultpath; rehash toolboxcache;\n\n")
    
    f.write(f"% 步骤 2: 先加 cifti-matlab（让它的 gifti 优先）\n")
    f.write(f"addpath('{PALM_MATLAB_DIR}\\\\lib\\\\cifti-matlab\\\\ft_cifti', '-begin');\n\n")
    
    f.write(f"% 步骤 3: 加载 PALM 主体\n")
    f.write(f"addpath(genpath('{PALM_MATLAB_DIR}'));\n\n")
    
    f.write(f"% 步骤 4: 强制 cifti-matlab 在最前\n")
    f.write(f"addpath('{PALM_MATLAB_DIR}\\\\lib\\\\cifti-matlab\\\\ft_cifti', '-begin');\n\n")
    
    f.write(f"fprintf('开始 {len(palm_jobs)} 个 PALM 相关分析...\\n');\n")
    f.write(f"total_tic = tic;\n\n")
    
    for i, job in enumerate(palm_jobs, 1):
        f.write(f"\n% ============ {i}/{len(palm_jobs)}: {job['name']} (n={job['n']}) ============\n")
        f.write(f"fprintf('\\n[{i}/{len(palm_jobs)}] {job['name']}...\\n');\n")
        f.write(f"task_tic = tic;\n")
        f.write(f"try\n")
        
        merged_w = to_windows_path(job['merged'])
        design_w = to_windows_path(job['design'])
        contr_w  = to_windows_path(job['contrast'])
        surf_w   = to_windows_path(job['surface'])
        area_w   = to_windows_path(job['area'])
        prefix_w = to_windows_path(job['prefix'])
        
        # ⭐ PALM 官方完整语法（与 step2 v6 一致）
        cmd_parts = [
            f"'-i', '{merged_w}'",
            f"'-d', '{design_w}'",
            f"'-t', '{contr_w}'",
            f"'-o', '{prefix_w}'",
            "'-T'",
            "'-tfce2D'",  # ⭐ 关键：表面 TFCE
            f"'-s', '{surf_w}', '{area_w}'",  # ⭐ surface + area
            f"'-n', '{N_PERM}'",
            "'-accel', 'tail'",
            "'-fdr'",
            "'-logp'",
        ]
        
        f.write(f"    palm({', '.join(cmd_parts)});\n")
        f.write(f"    fprintf('  ✓ 完成 %.1f 分钟\\n', toc(task_tic)/60);\n")
        f.write(f"catch ME\n")
        f.write(f"    fprintf('  ✗ 失败: %s\\n', ME.message);\n")
        f.write(f"end\n")
    
    f.write(f"\nfprintf('\\n所有任务结束！总耗时 %.1f 分钟\\n', toc(total_tic)/60);\n")

print(f"\n✅ MATLAB 脚本: {matlab_script}")
print(f"\n📌 在 MATLAB 执行: run('{to_windows_path(matlab_script)}')")
print(f"\n⚠️ 注意: 必须等 step2 的 12 个 PALM 任务跑完后再启动 step4！")
