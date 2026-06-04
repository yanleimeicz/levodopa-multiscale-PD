"""
Table 1 v4: 简洁 4 列布局 (Brain/Mov Disord 期刊风格)
=============================================================
列: Variable | PD (n=34) | HC (n=36) | p value

设计原则:
  - UPDRS-III: PD 列里写 "OFF / ON" 合并格式
  - p value: 单一列 (PD vs HC 或 OFF vs ON paired)
  - 改善率单独 section
  - 表注里说明所有缩写和统计方法
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

try:
    from docx import Document
    from docx.shared import Pt, Cm
    from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    DOCX_OK = True
except ImportError:
    DOCX_OK = False

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

OUTPUT_DIR = WORKDIR / "manuscript_tables"
OUTPUT_DIR.mkdir(exist_ok=True)


# ===== 加载数据 =====
print("="*70)
print("Table 1 v4: 简洁 4 列布局")
print("="*70)

master = pd.read_csv(WORKDIR / "Clinical data" / "master_clinical_imaging.csv")
master_wide = pd.read_csv(WORKDIR / "Clinical data" / "master_clinical_wide.csv")

fc_dir = WORKDIR / "fc_analysis_432" / "fc_matrices"
pd_off_s = master[(master['group']=='PD') & (master['session']=='OFF')]
pd_on_s = master[(master['group']=='PD') & (master['session']=='ON')]
hc_subj = master[master['group']=='HC']

# QC 过滤
all_pd_pairs = sorted(set(pd_off_s['pair_id']) & set(pd_on_s['pair_id']))
valid_pd = []
for pid in all_pd_pairs:
    bid_off = pd_off_s[pd_off_s['pair_id']==pid].iloc[0]['bids_id']
    bid_on = pd_on_s[pd_on_s['pair_id']==pid].iloc[0]['bids_id']
    if (fc_dir / f"{bid_off}_fc.npy").exists() and (fc_dir / f"{bid_on}_fc.npy").exists():
        valid_pd.append(pid)

valid_hc = [row['pair_id'] for _, row in hc_subj.iterrows()
            if (fc_dir / f"{row['bids_id']}_fc.npy").exists()]

pd_df = master_wide[(master_wide['group']=='PD') & (master_wide['pair_id'].isin(valid_pd))].copy()
hc_df = master_wide[(master_wide['group']=='HC') & (master_wide['pair_id'].isin(valid_hc))].copy()
n_pd = len(pd_df)
n_hc = len(hc_df)

print(f"\n   PD = {n_pd}, HC = {n_hc}")


# ===== Helper =====
def desc(values, fmt='{:.1f}'):
    v = pd.Series(values).dropna().values
    if len(v) == 0: return '—'
    return f'{fmt.format(v.mean())} ± {fmt.format(v.std(ddof=1))}'


def desc_pct(values):
    v = pd.Series(values).dropna().values
    if len(v) == 0: return '—'
    return f'{v.mean()*100:.1f} ± {v.std(ddof=1)*100:.1f}'


def test_2(g1, g2):
    g1 = pd.Series(g1).dropna().values
    g2 = pd.Series(g2).dropna().values
    if len(g1) < 3 or len(g2) < 3:
        return np.nan
    _, p1 = stats.shapiro(g1)
    _, p2 = stats.shapiro(g2)
    if p1 > 0.05 and p2 > 0.05:
        _, p = stats.ttest_ind(g1, g2)
    else:
        _, p = stats.mannwhitneyu(g1, g2, alternative='two-sided')
    return p


def test_pair(off, on):
    df = pd.DataFrame({'off': off, 'on': on}).dropna()
    if len(df) < 3: return np.nan
    diffs = df['off'] - df['on']
    _, p_n = stats.shapiro(diffs)
    if p_n > 0.05:
        _, p = stats.ttest_rel(df['off'], df['on'])
    else:
        _, p = stats.wilcoxon(df['off'], df['on'])
    return p


def fmt_p(p):
    if pd.isna(p): return '—'
    if p < 0.001: return '< 0.001'
    return f'{p:.3f}'


def sig(p):
    if pd.isna(p): return ''
    if p < 0.001: return ' ***'
    if p < 0.01: return ' **'
    if p < 0.05: return ' *'
    return ''


# ===== 构建 4 列表格 =====
rows = []

# === Demographics ===
rows.append(('header', 'Demographics', '', '', ''))

# Age
p = test_2(pd_df['age'], hc_df['age'])
rows.append(('data', 'Age (years)',
    desc(pd_df['age']), desc(hc_df['age']), fmt_p(p) + sig(p)))

# Sex
pd_m, pd_f = (pd_df['sex']==1).sum(), (pd_df['sex']==2).sum()
hc_m, hc_f = (hc_df['sex']==1).sum(), (hc_df['sex']==2).sum()
try:
    _, p_sex, _, _ = stats.chi2_contingency([[pd_m, pd_f], [hc_m, hc_f]])
except:
    p_sex = np.nan
rows.append(('data', 'Sex (male/female)',
    f'{pd_m}/{pd_f}', f'{hc_m}/{hc_f}', fmt_p(p_sex) + sig(p_sex)))

# Education
p = test_2(pd_df['education_years'], hc_df['education_years'])
rows.append(('data', 'Education (years)',
    desc(pd_df['education_years']), desc(hc_df['education_years']),
    fmt_p(p) + sig(p)))

# MMSE
p = test_2(pd_df['MMSE'], hc_df['MMSE'])
rows.append(('data', 'MMSE',
    desc(pd_df['MMSE']), desc(hc_df['MMSE']), fmt_p(p) + sig(p)))


# === PD clinical features ===
rows.append(('header', 'PD clinical features', '', '', ''))

pd_only = [
    ('Disease duration (years)', 'disease_duration_years', '{:.1f}'),
    ('Hoehn-Yahr stage',          'HY_stage',              '{:.1f}'),
    ('LEDD (mg)',                 'LEDD_mg',                '{:.1f}'),
    ('MoCA',                      'MoCA',                    '{:.1f}'),
    ('HAMA',                      'HAMA',                    '{:.1f}'),
    ('HAMD',                      'HAMD',                    '{:.1f}'),
    ('NMS score',                 'NMS_score',              '{:.1f}'),
    ('PDSS',                      'PDSS',                    '{:.1f}'),
]
for name, col, fmt in pd_only:
    if col in pd_df.columns:
        rows.append(('data', name, desc(pd_df[col], fmt), '—', '—'))


# === UPDRS-III: OFF / ON 合并显示 + paired p ===
rows.append(('header', 'UPDRS-III (OFF / ON)', '', '', ''))

updrs_pairs = [
    ('Total',         'UPDRS_III_OFF',      'UPDRS_III_ON'),
    ('Tremor',        'tremor_OFF',         'tremor_ON'),
    ('Rigidity',      'rigidity_OFF',       'rigidity_ON'),
    ('Bradykinesia',  'bradykinesia_OFF',   'bradykinesia_ON'),
    ('Axial',         'axial_OFF',          'axial_ON'),
]
for name, col_off, col_on in updrs_pairs:
    if col_off not in pd_df.columns or col_on not in pd_df.columns:
        continue
    off_str = desc(pd_df[col_off])
    on_str = desc(pd_df[col_on])
    p_pair = test_pair(pd_df[col_off], pd_df[col_on])
    combined = f'{off_str}  /  {on_str}'
    rows.append(('data', name, combined, '—', fmt_p(p_pair) + sig(p_pair)))


# === Improvement rates ===
rows.append(('header', 'Improvement rate (%)', '', '', ''))

improvement_vars = [
    ('Total',         'UPDRS_III_improvement_rate'),
    ('Tremor',        'tremor_improvement_rate'),
    ('Rigidity',      'rigidity_improvement_rate'),
    ('Bradykinesia',  'bradykinesia_improvement_rate'),
    ('Axial',         'axial_improvement_rate'),
]
for name, col in improvement_vars:
    if col in pd_df.columns:
        rows.append(('data', name, desc_pct(pd_df[col]), '—', '—'))


# ===== 终端打印 =====
print(f"\n{'='*100}")
print(f"Table 1 v4 内容")
print(f"{'='*100}\n")

print(f"{'Variable':<32} {'PD (n='+str(n_pd)+')':<28} {'HC (n='+str(n_hc)+')':<16} {'p value':<14}")
print("-"*92)

for row in rows:
    if row[0] == 'header':
        print(f"\n  *** {row[1]} ***")
    else:
        print(f"  {row[1]:<30} {row[2]:<28} {row[3]:<16} {row[4]:<14}")


# ===== CSV =====
print("\n💾 保存 CSV...")
csv_rows = []
for row in rows:
    if row[0] == 'header':
        csv_rows.append({
            'Variable': row[1].upper(),
            f'PD (n={n_pd})': '',
            f'HC (n={n_hc})': '',
            'p value': '',
        })
    else:
        csv_rows.append({
            'Variable': row[1],
            f'PD (n={n_pd})': row[2],
            f'HC (n={n_hc})': row[3],
            'p value': row[4],
        })

df_csv = pd.DataFrame(csv_rows)
df_csv.to_csv(OUTPUT_DIR / "table1_v4_demographics.csv", index=False, encoding='utf-8-sig')
print(f"   ✓ {OUTPUT_DIR / 'table1_v4_demographics.csv'}")


# ===== Word 三线表 =====
if DOCX_OK:
    print("\n💾 Word 三线表 (4 列)...")
    doc = Document()
    
    title = doc.add_paragraph()
    run = title.add_run('Table 1. Demographic and clinical characteristics')
    run.font.name = 'Times New Roman'
    run.font.size = Pt(11)
    run.bold = True
    doc.add_paragraph()
    
    n_table_rows = len(rows) + 1
    n_cols = 4
    table = doc.add_table(rows=n_table_rows, cols=n_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    
    col_widths = [Cm(5.5), Cm(5.5), Cm(3.0), Cm(2.5)]
    for i, w in enumerate(col_widths):
        for cell in table.columns[i].cells:
            cell.width = w
    
    def set_border(cell, **kwargs):
        tc = cell._tc
        tcPr = tc.get_or_add_tcPr()
        tcBorders = OxmlElement('w:tcBorders')
        for bn in ['top', 'left', 'bottom', 'right', 'insideH', 'insideV']:
            b = OxmlElement(f'w:{bn}')
            if bn in kwargs:
                b.set(qn('w:val'), kwargs[bn])
                b.set(qn('w:sz'), '6')
                b.set(qn('w:color'), '000000')
            else:
                b.set(qn('w:val'), 'nil')
            tcBorders.append(b)
        tcPr.append(tcBorders)
    
    # Header
    headers = ['Variable', f'PD (n = {n_pd})', f'HC (n = {n_hc})', 'p value']
    for i, (cell, text) in enumerate(zip(table.rows[0].cells, headers)):
        cell.text = ''
        para = cell.paragraphs[0]
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER if i > 0 else WD_ALIGN_PARAGRAPH.LEFT
        run = para.add_run(text)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(10)
        run.bold = True
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_border(cell, top='single', bottom='single')
    
    # Data rows
    for i, row in enumerate(rows):
        cells = table.rows[i+1].cells
        if row[0] == 'header':
            cells[0].text = ''
            p = cells[0].paragraphs[0]
            r = p.add_run(row[1])
            r.font.name = 'Times New Roman'
            r.font.size = Pt(10)
            r.italic = True
            r.bold = True
            merged = cells[0]
            for j in range(1, n_cols):
                merged = merged.merge(cells[j])
            for c in cells:
                set_border(c)
        else:
            values = [row[1], row[2], row[3], row[4]]
            for j, (cell, text) in enumerate(zip(cells, values)):
                cell.text = ''
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
                r = p.add_run(str(text))
                r.font.name = 'Times New Roman'
                r.font.size = Pt(10)
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                set_border(cell)
    
    for cell in table.rows[-1].cells:
        set_border(cell, bottom='single')
    
    # Footnote
    doc.add_paragraph()
    fn = doc.add_paragraph()
    fn_text = (
        'Data are presented as mean ± standard deviation for continuous variables '
        'and as count for categorical variables. UPDRS-III scores are displayed as '
        'OFF / ON with p values from paired t-test or Wilcoxon signed-rank test '
        '(based on Shapiro-Wilk normality assessment). Group comparisons between '
        "PD and HC used Student's t-test for normally distributed variables, "
        'Mann-Whitney U test for non-normally distributed variables, or chi-square '
        'test for categorical variables. Improvement rate was computed as '
        '(OFF − ON) / OFF × 100%. Significance: * p < 0.05, ** p < 0.01, '
        '*** p < 0.001. '
        'PD = Parkinson\'s disease; HC = healthy controls; OFF = state after '
        'overnight (≥ 12 h) withdrawal of dopaminergic medication; ON = state at '
        'peak response approximately 60 min after 1.5 × usual morning '
        'levodopa-equivalent dose; MMSE = Mini-Mental State Examination; '
        'MoCA = Montreal Cognitive Assessment; LEDD = levodopa equivalent daily '
        'dose; HAMA = Hamilton Anxiety Rating Scale; HAMD = Hamilton Depression '
        'Rating Scale; NMS = Non-Motor Symptoms Scale; PDSS = Parkinson\'s Disease '
        'Sleep Scale; UPDRS-III = Unified Parkinson\'s Disease Rating Scale Part III. '
        '— = not applicable.'
    )
    r = fn.add_run(fn_text)
    r.font.name = 'Times New Roman'
    r.font.size = Pt(9)
    r.italic = True
    
    docx_path = OUTPUT_DIR / "table1_v4_demographics.docx"
    doc.save(str(docx_path))
    print(f"   ✓ {docx_path}")


print(f"\n{'='*70}")
print("✅ 完成")
print(f"{'='*70}")
print(f"\n📂 输出:")
print(f"   table1_v4_demographics.docx  (4 列, 顶刊风格)")
print(f"   table1_v4_demographics.csv")
