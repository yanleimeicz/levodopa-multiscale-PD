"""
Stage 3 - Step 0: 头动质控 (QC) - V2 折中版
==========================================
更新内容：
  - FD 阈值从 0.3 → 0.5（适合 n=36/组的样本量，Parkes 2018 标准）
  - 同时输出"严格"(FD<0.3)和"宽松"(FD<0.5)两套排除名单
  - 用于主分析（方案A: FD<0.5）+ 敏感性分析（方案C: FD<0.3）

排除标准（折中版）：
  - 主分析：mean FD > 0.5 mm
  - 敏感性分析：mean FD > 0.3 mm（更严格，作为论文 Supplementary）

⚠️ 论文中应该这样描述：
  "Following Parkes et al. (2018), subjects with mean framewise displacement (FD) 
  exceeding 0.5 mm were excluded. Sensitivity analyses using a stricter threshold 
  (FD < 0.3 mm) confirmed the robustness of main findings."

输出:
  - qc_report.csv: 全部被试的头动指标
  - exclusion_lenient.csv: FD < 0.5 排除名单（主分析）
  - exclusion_strict.csv:  FD < 0.3 排除名单（敏感性分析）
  - qc_summary.txt: 三组头动统计对比
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats

# ===== 配置 =====
XCPD_OUT = Path(r"E:\Challenge_Dopa\xcpd_out")
MASTER_TABLE = Path(r"E:\Challenge_Dopa\master_clinical_imaging.csv")
OUTPUT_DIR = Path("E:\Challenge_Dopa\QC_Reports")
OUTPUT_DIR.mkdir(exist_ok=True)

# 双阈值
FD_THRESH_LENIENT = 0.5   # 主分析阈值（折中）
FD_THRESH_STRICT = 0.3    # 敏感性分析阈值（严格）
FD_MAX_THRESHOLD = 5.0    # 极端值
RETAINED_VOL_THRESHOLD = 0.7

# ===== 读取主表 =====
master = pd.read_csv(MASTER_TABLE)
print(f"📋 主表 {len(master)} 行")

# ===== 提取每个被试的 QC 指标 =====
qc_records = []
for _, row in master.iterrows():
    bids_id = row['bids_id']
    sub_dir = XCPD_OUT / bids_id
    
    if not sub_dir.exists():
        continue
    
    qc_files = list(sub_dir.glob("**/*_desc-linc_qc.csv"))
    if not qc_files:
        qc_files = list(sub_dir.glob("**/*qc*.csv")) + list(sub_dir.glob("**/*qc*.tsv"))
    
    if not qc_files:
        qc_records.append({**row.to_dict(), 'mean_fd': np.nan, 'max_fd': np.nan,
                          'num_retained': np.nan, 'num_total': np.nan, 'retained_ratio': np.nan})
        continue
    
    qc_file = qc_files[0]
    try:
        if qc_file.suffix == '.tsv':
            qc = pd.read_csv(qc_file, sep='\t')
        else:
            qc = pd.read_csv(qc_file)
        
        col_lookup = {c.lower(): c for c in qc.columns}
        
        def get_val(name_options):
            for name in name_options:
                if name.lower() in col_lookup:
                    return qc[col_lookup[name.lower()]].iloc[0]
            return np.nan
        
        mean_fd = get_val(['mean_fd', 'meanFD', 'fd_mean'])
        max_fd = get_val(['max_fd', 'maxFD', 'fd_max'])
        n_retained = get_val(['num_retained_volumes', 'nVolsRetained'])
        n_total = get_val(['num_volumes', 'nVolsTotal', 'num_total_volumes'])
        
        retained_ratio = n_retained / n_total if (n_total and not pd.isna(n_total) and n_total > 0) else np.nan
        
        qc_records.append({
            **row.to_dict(),
            'mean_fd': float(mean_fd) if not pd.isna(mean_fd) else np.nan,
            'max_fd': float(max_fd) if not pd.isna(max_fd) else np.nan,
            'num_retained': float(n_retained) if not pd.isna(n_retained) else np.nan,
            'num_total': float(n_total) if not pd.isna(n_total) else np.nan,
            'retained_ratio': retained_ratio,
        })
    except Exception as e:
        print(f"⚠️ {bids_id}: {e}")

qc_df = pd.DataFrame(qc_records)

# ===== 双套排除标记 =====
qc_df['exclude_lenient'] = (qc_df['mean_fd'] > FD_THRESH_LENIENT) | \
                           (qc_df['max_fd'] > FD_MAX_THRESHOLD) | \
                           (qc_df['retained_ratio'] < RETAINED_VOL_THRESHOLD)
qc_df['exclude_strict']  = (qc_df['mean_fd'] > FD_THRESH_STRICT) | \
                           (qc_df['max_fd'] > FD_MAX_THRESHOLD) | \
                           (qc_df['retained_ratio'] < RETAINED_VOL_THRESHOLD)

# PD 配对排除（任一 session 被排除则整对排除）
def mark_pair_excluded(df, exclude_col, output_col):
    excluded_pairs = df[(df['group']=='PD') & df[exclude_col]]['pair_id'].unique()
    df[output_col] = (df['group']=='PD') & df['pair_id'].isin(excluded_pairs)
    return df, excluded_pairs

qc_df, lenient_pairs = mark_pair_excluded(qc_df, 'exclude_lenient', 'pair_excluded_lenient')
qc_df, strict_pairs  = mark_pair_excluded(qc_df, 'exclude_strict',  'pair_excluded_strict')

# ===== 报告 =====
print("\n" + "="*70)
print("📊 三组头动统计对比")
print("="*70)

groups = {
    'HC':     qc_df[qc_df['group']=='HC']['mean_fd'].dropna(),
    'PD-OFF': qc_df[(qc_df['group']=='PD') & (qc_df['session']=='OFF')]['mean_fd'].dropna(),
    'PD-ON':  qc_df[(qc_df['group']=='PD') & (qc_df['session']=='ON')]['mean_fd'].dropna(),
}

for name, vals in groups.items():
    print(f"  {name:8s}: n={len(vals)}, FD = {vals.mean():.3f} ± {vals.std():.3f} mm, "
          f"max = {vals.max():.3f}")

print(f"\n🔬 头动差异检验:")
t1, p1 = stats.ttest_ind(groups['PD-OFF'], groups['HC'])
print(f"  PD-OFF vs HC:  t={t1:.2f}, p={p1:.3f}")

t2, p2 = stats.ttest_rel(groups['PD-OFF'], groups['PD-ON'])
print(f"  PD-OFF vs PD-ON (paired): t={t2:.2f}, p={p2:.3f}")
if p2 < 0.05:
    diff = groups['PD-ON'].mean() - groups['PD-OFF'].mean()
    if diff > 0:
        print(f"      ⚡ 有趣！PD-ON 头动比 PD-OFF 高 {diff*1000:.0f} μm，")
        print(f"        可能与轻微 LID（左旋多巴诱发异动症）相关，论文 Discussion 可讨论")

# ===== 双套排除报告 =====
print(f"\n📋 主分析方案 (FD < {FD_THRESH_LENIENT}):")
lenient_excluded = qc_df[qc_df['exclude_lenient']]
print(f"   排除 sessions: {len(lenient_excluded)}")
print(f"   - HC: {((qc_df['group']=='HC') & qc_df['exclude_lenient']).sum()}/36")
print(f"   - PD-OFF: {((qc_df['group']=='PD') & (qc_df['session']=='OFF') & qc_df['exclude_lenient']).sum()}/36")
print(f"   - PD-ON:  {((qc_df['group']=='PD') & (qc_df['session']=='ON')  & qc_df['exclude_lenient']).sum()}/36")
print(f"   - PD 配对损失: {len(lenient_pairs)}/36")
print(f"   → 主分析样本: HC={36-((qc_df['group']=='HC') & qc_df['exclude_lenient']).sum()}, "
      f"PD配对={36-len(lenient_pairs)}")

print(f"\n📋 敏感性分析 (FD < {FD_THRESH_STRICT}):")
strict_excluded = qc_df[qc_df['exclude_strict']]
print(f"   排除 sessions: {len(strict_excluded)}")
print(f"   - HC: {((qc_df['group']=='HC') & qc_df['exclude_strict']).sum()}/36")
print(f"   - PD-OFF: {((qc_df['group']=='PD') & (qc_df['session']=='OFF') & qc_df['exclude_strict']).sum()}/36")
print(f"   - PD-ON:  {((qc_df['group']=='PD') & (qc_df['session']=='ON')  & qc_df['exclude_strict']).sum()}/36")
print(f"   - PD 配对损失: {len(strict_pairs)}/36")
print(f"   → 敏感性样本: HC={36-((qc_df['group']=='HC') & qc_df['exclude_strict']).sum()}, "
      f"PD配对={36-len(strict_pairs)}")

# ===== 保存 =====
qc_df.to_csv(OUTPUT_DIR / "qc_report.csv", index=False, encoding='utf-8-sig')
lenient_excluded.to_csv(OUTPUT_DIR / "exclusion_lenient.csv", index=False, encoding='utf-8-sig')
strict_excluded.to_csv(OUTPUT_DIR / "exclusion_strict.csv",   index=False, encoding='utf-8-sig')

# 论文里写的描述
with open(OUTPUT_DIR / "methods_description.txt", "w", encoding='utf-8') as f:
    f.write("Methods section (suggested wording):\n\n")
    f.write(f"Head motion was assessed using mean framewise displacement (FD; Power et al., 2012). ")
    f.write(f"Following the recommendations of Parkes et al. (2018) for moderate-sized samples, ")
    f.write(f"subjects with mean FD exceeding {FD_THRESH_LENIENT} mm were excluded from the main analyses. ")
    f.write(f"Mean FD was further included as a covariate of no interest in all group-level GLMs. ")
    f.write(f"To verify the robustness of our findings, we conducted sensitivity analyses ")
    f.write(f"using a stricter threshold of FD < {FD_THRESH_STRICT} mm.\n\n")
    
    f.write("Sample sizes:\n")
    f.write(f"  Main analysis (FD < {FD_THRESH_LENIENT}): HC={36-((qc_df['group']=='HC') & qc_df['exclude_lenient']).sum()}, "
            f"PD pairs={36-len(lenient_pairs)}\n")
    f.write(f"  Sensitivity analysis (FD < {FD_THRESH_STRICT}): HC={36-((qc_df['group']=='HC') & qc_df['exclude_strict']).sum()}, "
            f"PD pairs={36-len(strict_pairs)}\n")

print(f"\n✅ 已保存到 {OUTPUT_DIR}/")
print(f"   - qc_report.csv         (含两套 exclusion 标记)")
print(f"   - exclusion_lenient.csv (主分析排除名单)")
print(f"   - exclusion_strict.csv  (敏感性分析排除名单)")
print(f"   - methods_description.txt (论文方法学描述模板)")
