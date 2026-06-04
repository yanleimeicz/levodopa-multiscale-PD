"""
通用 QC 配置模块
==========================================
所有 step 脚本都 import 这个模块，避免重复代码。

用法:
  在脚本里写:
    from qc_config import parse_args, get_clean_master, get_output_dir
    args = parse_args()
    master_clean, qc_df = get_clean_master(args.qc)
    output_dir = get_output_dir("normalized_metrics", args.qc)

命令行调用:
  python stage3_step1_normalize.py --qc lenient   (主分析 FD<0.5)
  python stage3_step1_normalize.py --qc strict    (敏感性 FD<0.3)
"""

import argparse
import pandas as pd
from pathlib import Path

# ===== 全局路径配置（你只需要改这里）=====
DATA_ROOT = Path(r"E:\Challenge_Dopa")
MASTER_TABLE = DATA_ROOT / "Clinical data" / "master_clinical_imaging.csv"
WIDE_TABLE   = DATA_ROOT / "Clinical data" / "master_clinical_wide.csv"
QC_REPORT = DATA_ROOT / "QC_Reports" / "qc_report.csv"

# ===== 命令行参数 =====
def parse_args():
    parser = argparse.ArgumentParser(
        description="Stage 3 分析脚本（支持双套 QC 方案）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
QC 方案对比:
  lenient (默认): FD < 0.5，主分析，n损失少
  strict:         FD < 0.3，敏感性分析，更严格

例:
  python this_script.py --qc lenient
  python this_script.py --qc strict
""")
    parser.add_argument('--qc', choices=['lenient', 'strict'], default='lenient',
                       help='QC 排除方案 (默认: lenient = FD<0.5)')
    return parser.parse_args()

# ===== 核心函数：根据 QC 方案返回干净主表 =====
def get_clean_master(qc_scheme='lenient'):
    """
    返回 (master_clean, qc_df)
    master_clean: 已剔除 QC 不合格被试的主表（PD 整对排除原则）
    qc_df: 完整 QC 报告（含 mean_fd 等指标）
    """
    master = pd.read_csv(MASTER_TABLE)
    qc = pd.read_csv(QC_REPORT)
    
    # 选择对应的排除列
    if qc_scheme == 'lenient':
        exclude_col = 'exclude_lenient'
        pair_excl_col = 'pair_excluded_lenient'
    else:  # strict
        exclude_col = 'exclude_strict'
        pair_excl_col = 'pair_excluded_strict'
    
    # 合并 QC 列
    cols_to_merge = ['bids_id', 'mean_fd', exclude_col, pair_excl_col]
    master = master.merge(qc[cols_to_merge], on='bids_id', how='left')
    
    # 应用排除规则
    # PD: 整对排除（任一 session 不合格就整对排除）
    # HC: 单独排除
    n_before = len(master)
    master_clean = master[~(
        ((master['group']=='PD') & (master[pair_excl_col]==True)) |
        ((master['group']=='HC') & (master[exclude_col]==True))
    )].copy()
    n_after = len(master_clean)
    
    print(f"📋 QC 方案: {qc_scheme} (FD<{0.5 if qc_scheme=='lenient' else 0.3})")
    print(f"   样本: {n_before} → {n_after} ({n_before-n_after} 排除)")
    
    # 报告分组
    by_group = master_clean.groupby(['group', 'session']).size()
    print(f"   分布:")
    for (grp, sess), n in by_group.items():
        print(f"     {grp}-{sess}: {n}")
    
    return master_clean, qc


def get_clean_wide(qc_scheme='lenient'):
    """返回宽格式主表（每人一行），已应用 QC"""
    wide = pd.read_csv(WIDE_TABLE)
    qc = pd.read_csv(QC_REPORT)
    
    if qc_scheme == 'lenient':
        exclude_col = 'exclude_lenient'
    else:
        exclude_col = 'exclude_strict'
    
    # 找出被排除的 PD 配对
    pd_excluded_pairs = qc[(qc['group']=='PD') & qc[exclude_col]]['pair_id'].unique()
    
    # 找出被排除的 HC
    hc_excluded = qc[(qc['group']=='HC') & qc[exclude_col]]['pair_id'].unique()
    
    excluded_ids = list(pd_excluded_pairs) + list(hc_excluded)
    wide_clean = wide[~wide['pair_id'].isin(excluded_ids)].copy()
    
    print(f"📋 宽表 QC 方案: {qc_scheme}, {len(wide)} → {len(wide_clean)}")
    return wide_clean


def get_output_dir(base_name, qc_scheme='lenient'):
    """统一的输出目录命名规则: base_name_lenient 或 base_name_strict"""
    out = Path(f"./{base_name}_{qc_scheme}")
    out.mkdir(exist_ok=True)
    return out


def get_qc_label(qc_scheme):
    """返回 QC 方案的描述字符串，用于日志"""
    if qc_scheme == 'lenient':
        return "FD<0.5 (主分析)"
    else:
        return "FD<0.3 (敏感性)"


# ===== 自检 =====
if __name__ == "__main__":
    args = parse_args()
    print(f"测试 QC 方案: {get_qc_label(args.qc)}")
    master_clean, _ = get_clean_master(args.qc)
    print(f"\n输出目录将是: {get_output_dir('test', args.qc)}")
