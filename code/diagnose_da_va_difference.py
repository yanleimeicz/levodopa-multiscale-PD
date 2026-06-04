"""
诊断: 比较两次 DA-VA r 计算的差异
=============================================================
之前 (400 ROI, fc_viz_step6_panelE.py): r=0.374, p=0.029
现在 (432 ROI, day1_6_panelE_v2.py):    r=0.202, p=0.251

可能的原因:
  1. 元数据排序不同 → 索引错
  2. 用的 FC 矩阵不同 (旧 400 vs 新 432)
  3. 计算方式不同 (subj 平均 vs 直接 ΔFC)
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

# 用旧的 400 元数据
META_400 = pd.read_csv(WORKDIR / "fc_visualization" / "shared" / "roi_metadata.csv")
META_400 = META_400.sort_values('roi_id').reset_index(drop=True)

# 旧 400 ROI 的 FC 矩阵
FC_DIR_400 = WORKDIR / "fc_analysis_lenient" / "fc_matrices"

# 新 432 ROI 的 FC 矩阵 (前 400 行/列应该和 400 ROI 等价, 因为 atlas 和数据相同)
FC_DIR_432 = WORKDIR / "fc_analysis_432" / "fc_matrices"

master_long = pd.read_csv(WORKDIR / "Clinical data" / "master_clinical_imaging.csv")
master_wide = pd.read_csv(WORKDIR / "Clinical data" / "master_clinical_wide.csv")

pd_off = master_long[(master_long['group']=='PD') & (master_long['session']=='OFF')]
pd_on  = master_long[(master_long['group']=='PD') & (master_long['session']=='ON')]
pair_ids = sorted(set(pd_off['pair_id']) & set(pd_on['pair_id']))

# 找 DA / VA 索引 (roi_id - 1, 0-indexed)
DA_idx = META_400[META_400['network'] == 'DorsAttn'].index.tolist()
VA_idx = META_400[META_400['network'] == 'SalVentAttn'].index.tolist()
print(f"DA: {len(DA_idx)} 个, 索引范围 [{min(DA_idx)}, {max(DA_idx)}]")
print(f"VA: {len(VA_idx)} 个, 索引范围 [{min(VA_idx)}, {max(VA_idx)}]")
print(f"前 5 个 DA: {DA_idx[:5]}")
print(f"前 5 个 VA: {VA_idx[:5]}")


def compute_da_va_delta(fc_off, fc_on):
    """计算 DA-VA 的 ΔFC"""
    delta_off = fc_off[np.ix_(DA_idx, VA_idx)].mean()
    delta_on  = fc_on[np.ix_(DA_idx, VA_idx)].mean()
    return delta_off - delta_on


# 方法 A: 用 400 ROI FC 矩阵
print("\n" + "="*60)
print("方法 A: 用旧 400 ROI 的 FC 矩阵")
print("="*60)
delta_a_list = []
for pid in pair_ids:
    bid_off = pd_off[pd_off['pair_id'] == pid].iloc[0]['bids_id']
    bid_on  = pd_on[pd_on['pair_id'] == pid].iloc[0]['bids_id']
    
    fc_off_file = FC_DIR_400 / f"{bid_off}_fc.npy"
    fc_on_file  = FC_DIR_400 / f"{bid_on}_fc.npy"
    if not (fc_off_file.exists() and fc_on_file.exists()):
        continue
    
    fc_off = np.load(fc_off_file)
    fc_on  = np.load(fc_on_file)
    
    if fc_off.shape[0] != 400:
        print(f"  ⚠ {bid_off}: shape={fc_off.shape}")
        continue
    
    delta = compute_da_va_delta(fc_off, fc_on)
    delta_a_list.append({'pair_id': pid, 'delta_DA_VA_400': delta})

df_a = pd.DataFrame(delta_a_list).merge(master_wide, on='pair_id')
x_a = df_a['UPDRS_III_improvement_rate'].values
y_a = df_a['delta_DA_VA_400'].values
mask = ~(np.isnan(x_a) | np.isnan(y_a))
r_a, p_a = stats.pearsonr(x_a[mask], y_a[mask])
print(f"\nDA-VA (从 400 ROI FC 算): r={r_a:+.3f}, p={p_a:.3f}, n={mask.sum()}")


# 方法 B: 用 432 ROI FC 矩阵, 但只取前 400×400
print("\n" + "="*60)
print("方法 B: 用新 432 ROI 的 FC 矩阵 (取前 400)")
print("="*60)
delta_b_list = []
for pid in pair_ids:
    bid_off = pd_off[pd_off['pair_id'] == pid].iloc[0]['bids_id']
    bid_on  = pd_on[pd_on['pair_id'] == pid].iloc[0]['bids_id']
    
    fc_off_file = FC_DIR_432 / f"{bid_off}_fc.npy"
    fc_on_file  = FC_DIR_432 / f"{bid_on}_fc.npy"
    if not (fc_off_file.exists() and fc_on_file.exists()):
        continue
    
    fc_off = np.load(fc_off_file)[:400, :400]
    fc_on  = np.load(fc_on_file)[:400, :400]
    
    delta = compute_da_va_delta(fc_off, fc_on)
    delta_b_list.append({'pair_id': pid, 'delta_DA_VA_432': delta})

df_b = pd.DataFrame(delta_b_list).merge(master_wide, on='pair_id')
x_b = df_b['UPDRS_III_improvement_rate'].values
y_b = df_b['delta_DA_VA_432'].values
mask = ~(np.isnan(x_b) | np.isnan(y_b))
r_b, p_b = stats.pearsonr(x_b[mask], y_b[mask])
print(f"\nDA-VA (从 432 ROI FC 取前 400 算): r={r_b:+.3f}, p={p_b:.3f}, n={mask.sum()}")


# 方法 C: 看 ΔFC 数值是否一致
print("\n" + "="*60)
print("方法 C: 比较两种方法的 ΔFC 是否一致")
print("="*60)
df_compare = df_a[['pair_id', 'delta_DA_VA_400']].merge(
    df_b[['pair_id', 'delta_DA_VA_432']], on='pair_id'
)
print(f"\n配对样本: {len(df_compare)}")
print(f"\n400 ROI 计算的 ΔFC:")
print(f"  范围: [{df_compare['delta_DA_VA_400'].min():.3f}, {df_compare['delta_DA_VA_400'].max():.3f}]")
print(f"  均值: {df_compare['delta_DA_VA_400'].mean():.3f}")

print(f"\n432 ROI (前 400) 计算的 ΔFC:")
print(f"  范围: [{df_compare['delta_DA_VA_432'].min():.3f}, {df_compare['delta_DA_VA_432'].max():.3f}]")
print(f"  均值: {df_compare['delta_DA_VA_432'].mean():.3f}")

# 相关性
r_compare, _ = stats.pearsonr(df_compare['delta_DA_VA_400'], df_compare['delta_DA_VA_432'])
print(f"\n两种方法的 ΔFC 之间的相关: r={r_compare:.3f}")
print("  如果 r=1.0 → 完全一致 (旧 400 没问题, 432 也没问题)")
print("  如果 r<1.0 → ROI 时间序列提取方式不同导致")


print("\n" + "="*60)
print("结论")
print("="*60)
print(f"  方法 A (旧 400):  r={r_a:+.3f}, p={p_a:.3f}")
print(f"  方法 B (新 432):  r={r_b:+.3f}, p={p_b:.3f}")
print(f"  ΔFC 一致性:       r={r_compare:.3f}")

if abs(r_a - r_b) < 0.05:
    print("\n→ 两种方法结果一致, r 没变")
elif r_compare < 0.95:
    print(f"\n→ ⚠ 432 ROI 提取方法和 400 ROI 提取方法生成的 DA-VA ΔFC 不一致 (r={r_compare:.3f})")
    print(f"   这就是 r 变化的原因 - 时间序列提取方式不同")
else:
    print("\n→ ΔFC 一致, 但 r 不同 - 可能是 NaN 处理或样本不同")
