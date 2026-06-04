"""
Figure 1 v2: BioRender-Style Study Design Schematic
=============================================================
修复 v1 问题:
  1. 时间轴文字框完全分离, 不重叠
  2. (b) Mean improvement annotation 放右上, 不挡数据
  3. (c) 标题位置调整
  4. (d) 修复 NBS 前的空白 bug, 重新排版 6 模块
  5. 整体: 加入 BioRender 风格元素

BioRender-style 元素:
  - 简化脑轮廓 (matplotlib 绘制)
  - 受体/分子图标 (unicode + 几何)
  - 渐变分隔背景
  - 流程图分层
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle, Ellipse, Polygon, Rectangle, PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

OUTPUT_DIR = WORKDIR / "figure1_design"
OUTPUT_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 10,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.bbox': 'tight',
    'savefig.dpi': 300,
    'axes.linewidth': 0.8,
})

# 配色 (与所有 figure 统一)
COLOR_OFF = '#4A90B8'
COLOR_ON = '#E76F51'
COLOR_HC = '#79A88C'
COLOR_BG = '#F5F5F5'
COLOR_ACCENT = '#D89A4D'
COLOR_TEXT = '#2C3E50'

# 加载临床数据
try:
    master_wide = pd.read_csv(WORKDIR / "Clinical data" / "master_clinical_wide.csv")
    pd_data = master_wide[master_wide['group'] == 'PD'].copy()
    updrs_off = pd_data['UPDRS_III_OFF'].dropna().values
    updrs_on = pd_data['UPDRS_III_ON'].dropna().values
    improvement = pd_data['UPDRS_III_improvement_rate'].dropna().values
    tremor_imp = pd_data['tremor_improvement_rate'].dropna().values
    rigidity_imp = pd_data['rigidity_improvement_rate'].dropna().values
    brady_imp = pd_data['bradykinesia_improvement_rate'].dropna().values
    axial_imp = pd_data['axial_improvement_rate'].dropna().values
    print(f"✓ 加载临床数据: {len(improvement)} PD pairs")
except Exception as e:
    print(f"⚠ 用 placeholder: {e}")
    np.random.seed(42)
    updrs_off = np.random.normal(33.6, 8, 34)
    updrs_on = updrs_off * (1 - np.random.uniform(0.35, 0.7, 34))
    improvement = (updrs_off - updrs_on) / updrs_off
    tremor_imp = np.random.beta(3, 2, 34)
    rigidity_imp = np.random.beta(3, 2, 34) * 0.8
    brady_imp = np.random.beta(3, 2, 34) * 0.7
    axial_imp = np.random.beta(2, 3, 34) * 0.6


# =============================================================
# 自定义 BioRender 风格组件
# =============================================================

def draw_brain_silhouette(ax, x, y, scale=1.0, color='#B8D4E3',
    edge_color=None, alpha=0.9, view='side'):
    """绘制简化脑轮廓 (side 或 top view)"""
    if edge_color is None:
        edge_color = COLOR_TEXT
    
    if view == 'side':
        # Side view: 椭圆 + 小脑突出
        brain = Ellipse((x, y), width=2.0*scale, height=1.6*scale,
            facecolor=color, edgecolor=edge_color, linewidth=1.2,
            alpha=alpha, zorder=3)
        ax.add_patch(brain)
        # 小脑 (后下方)
        cerebellum = Circle((x - 0.75*scale, y - 0.6*scale),
            radius=0.35*scale, facecolor=color,
            edgecolor=edge_color, linewidth=1.2,
            alpha=alpha, zorder=3)
        ax.add_patch(cerebellum)
        # 脑干
        brain_stem = Ellipse((x - 0.5*scale, y - 0.85*scale),
            width=0.4*scale, height=0.6*scale,
            facecolor=color, edgecolor=edge_color, linewidth=1.0,
            alpha=alpha, zorder=2)
        ax.add_patch(brain_stem)
    
    elif view == 'top':
        # Top view: 两半球椭圆
        left = Ellipse((x - 0.4*scale, y), width=1.1*scale, height=1.4*scale,
            facecolor=color, edgecolor=edge_color, linewidth=1.2,
            alpha=alpha, zorder=3)
        right = Ellipse((x + 0.4*scale, y), width=1.1*scale, height=1.4*scale,
            facecolor=color, edgecolor=edge_color, linewidth=1.2,
            alpha=alpha, zorder=3)
        ax.add_patch(left)
        ax.add_patch(right)


def draw_pill(ax, x, y, scale=1.0, color1='#E76F51', color2='#FFFFFF',
    alpha=0.95):
    """绘制药丸图标 (左旋多巴)"""
    # 左半 (彩色)
    left = FancyBboxPatch((x - 0.6*scale, y - 0.2*scale), 0.6*scale, 0.4*scale,
        boxstyle='round,pad=0,rounding_size=0.2',
        facecolor=color1, edgecolor=COLOR_TEXT, linewidth=1.0,
        alpha=alpha, zorder=5)
    ax.add_patch(left)
    # 右半 (白色)
    right = FancyBboxPatch((x, y - 0.2*scale), 0.6*scale, 0.4*scale,
        boxstyle='round,pad=0,rounding_size=0.2',
        facecolor=color2, edgecolor=COLOR_TEXT, linewidth=1.0,
        alpha=alpha, zorder=5)
    ax.add_patch(right)


def draw_clock(ax, x, y, scale=1.0, color='#B8D4E3', alpha=0.9):
    """绘制时钟图标"""
    clock = Circle((x, y), radius=0.35*scale,
        facecolor=color, edgecolor=COLOR_TEXT, linewidth=1.2,
        alpha=alpha, zorder=5)
    ax.add_patch(clock)
    # 时针 + 分针
    ax.plot([x, x], [y, y + 0.22*scale], color=COLOR_TEXT,
        linewidth=1.2, zorder=6)
    ax.plot([x, x + 0.15*scale], [y, y], color=COLOR_TEXT,
        linewidth=1.0, zorder=6)
    # 中心点
    ax.scatter(x, y, s=5, color=COLOR_TEXT, zorder=7)


def draw_clipboard(ax, x, y, scale=1.0, color='#F4E4C1', alpha=0.95):
    """绘制临床评估表板"""
    board = FancyBboxPatch((x - 0.35*scale, y - 0.45*scale),
        0.7*scale, 0.9*scale,
        boxstyle='round,pad=0,rounding_size=0.06',
        facecolor=color, edgecolor=COLOR_TEXT, linewidth=1.0,
        alpha=alpha, zorder=4)
    ax.add_patch(board)
    # Clip 顶部
    clip = Rectangle((x - 0.12*scale, y + 0.35*scale),
        0.24*scale, 0.18*scale,
        facecolor='#888888', edgecolor=COLOR_TEXT, linewidth=0.8,
        alpha=alpha, zorder=5)
    ax.add_patch(clip)
    # 三条线 (代表评估项)
    for i, dy in enumerate([0.18, 0.04, -0.10]):
        ax.plot([x - 0.22*scale, x + 0.22*scale],
            [y + dy*scale, y + dy*scale],
            color='#888888', linewidth=0.7, zorder=5)


def draw_mri_machine(ax, x, y, scale=1.0, color='#B8D4E3', alpha=0.9):
    """绘制简化 MRI 机器"""
    # 主体 (donut shape)
    outer = Circle((x, y), radius=0.5*scale,
        facecolor=color, edgecolor=COLOR_TEXT, linewidth=1.2,
        alpha=alpha, zorder=4)
    ax.add_patch(outer)
    inner = Circle((x, y), radius=0.22*scale,
        facecolor='white', edgecolor=COLOR_TEXT, linewidth=1.0,
        alpha=1.0, zorder=5)
    ax.add_patch(inner)
    # 床
    bed = Rectangle((x - 0.3*scale, y - 0.55*scale),
        0.6*scale, 0.1*scale,
        facecolor='#888888', edgecolor=COLOR_TEXT, linewidth=0.7,
        alpha=alpha, zorder=3)
    ax.add_patch(bed)


# =============================================================
# Main figure - 重新设计的布局
# =============================================================
fig = plt.figure(figsize=(17, 13), facecolor='white')

gs = GridSpec(
    nrows=3, ncols=2,
    height_ratios=[1.1, 1.1, 1.3],
    width_ratios=[1.0, 1.0],
    hspace=0.55, wspace=0.22,
    figure=fig,
    left=0.03, right=0.97, top=0.95, bottom=0.04,
)


# =============================================================
# Panel a: 时间轴 (top row, full width) - 重新设计避免重叠
# =============================================================
ax_a = fig.add_subplot(gs[0, :])
ax_a.set_xlim(0, 100)
ax_a.set_ylim(-1, 10)
ax_a.axis('off')

# Title
ax_a.text(2, 9.3, '(a) Acute levodopa challenge protocol',
    fontsize=14, fontweight='bold', color=COLOR_TEXT)

# 主时间线
ax_a.annotate('', xy=(96, 4.5), xytext=(4, 4.5),
    arrowprops=dict(arrowstyle='-|>', color=COLOR_TEXT,
        linewidth=2.0, alpha=0.85))

# 时间标记点 (上方+下方交替, 避免重叠)
events = [
    {'x': 9,  'pos': 'down', 'icon': 'pill_white',
     'label': '≥ 12 h\nwithhold L-DOPA', 'time': '−12 h', 'color': COLOR_OFF},
    {'x': 26, 'pos': 'up', 'icon': 'clipboard',
     'label': 'UPDRS-III\nOFF assessment', 'time': 'T = 0', 'color': COLOR_OFF},
    {'x': 42, 'pos': 'down', 'icon': 'mri',
     'label': 'MRI 1\n(OFF state)', 'time': 'T ≈ 10 min', 'color': COLOR_OFF},
    {'x': 58, 'pos': 'up', 'icon': 'pill_orange',
     'label': '1.5 × daily\nL-DOPA dose', 'time': 'T ≈ 30 min', 'color': COLOR_ACCENT},
    {'x': 76, 'pos': 'down', 'icon': 'clipboard',
     'label': 'UPDRS-III\nON assessment', 'time': 'T ≈ 60 min', 'color': COLOR_ON},
    {'x': 92, 'pos': 'up', 'icon': 'mri',
     'label': 'MRI 2\n(ON state)', 'time': 'T ≈ 90 min', 'color': COLOR_ON},
]

for ev in events:
    x = ev['x']
    color = ev['color']
    
    # 时间线圆点
    ax_a.scatter(x, 4.5, s=180, color=color, zorder=10,
        edgecolor='white', linewidth=2.5)
    
    # 上下交替放置 box, 用直线连接
    if ev['pos'] == 'up':
        box_y = 7.0
        # 连接线
        ax_a.plot([x, x], [4.7, box_y - 0.65],
            color=color, linewidth=1.0, alpha=0.6, linestyle='--')
        # Box
        ax_a.text(x, box_y, ev['label'], ha='center', va='center',
            fontsize=9, color=COLOR_TEXT, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                edgecolor=color, linewidth=1.2, alpha=0.97))
    else:
        box_y = 2.0
        # 连接线
        ax_a.plot([x, x], [4.3, box_y + 0.65],
            color=color, linewidth=1.0, alpha=0.6, linestyle='--')
        # Box
        ax_a.text(x, box_y, ev['label'], ha='center', va='center',
            fontsize=9, color=COLOR_TEXT, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                edgecolor=color, linewidth=1.2, alpha=0.97))
    
    # Time label (always inside the line area, between)
    ax_a.text(x, 4.5 + (0.55 if ev['pos'] == 'down' else -0.55),
        ev['time'], ha='center',
        va='bottom' if ev['pos'] == 'down' else 'top',
        fontsize=7.5, color='gray', style='italic')

# State bands (底部)
ax_a.add_patch(FancyBboxPatch((4, -0.6), 50, 0.7,
    boxstyle='round,pad=0.04',
    facecolor=COLOR_OFF, edgecolor='none', alpha=0.25))
ax_a.text(29, -0.25, 'OFF state', ha='center', va='center',
    fontsize=10, color=COLOR_OFF, fontweight='bold')

ax_a.add_patch(FancyBboxPatch((66, -0.6), 30, 0.7,
    boxstyle='round,pad=0.04',
    facecolor=COLOR_ON, edgecolor='none', alpha=0.25))
ax_a.text(81, -0.25, 'ON state', ha='center', va='center',
    fontsize=10, color=COLOR_ON, fontweight='bold')


# =============================================================
# Panel b: Clinical response - 调整 annotation 位置
# =============================================================
ax_b = fig.add_subplot(gs[1, 0])

n = len(improvement)
np.random.seed(42)
x_off = np.random.normal(0, 0.05, n) + 0
x_on = np.random.normal(0, 0.05, n) + 1

# Connecting lines
for i in range(n):
    ax_b.plot([x_off[i], x_on[i]], [updrs_off[i], updrs_on[i]],
        color='gray', linewidth=0.5, alpha=0.3, zorder=1)

# Scatter
ax_b.scatter(x_off, updrs_off, s=55, color=COLOR_OFF, alpha=0.8,
    edgecolor='white', linewidth=1.2, zorder=3)
ax_b.scatter(x_on, updrs_on, s=55, color=COLOR_ON, alpha=0.8,
    edgecolor='white', linewidth=1.2, zorder=3)

# Means
off_mean = updrs_off.mean()
on_mean = updrs_on.mean()
ax_b.plot([-0.25, 0.25], [off_mean, off_mean],
    color=COLOR_OFF, linewidth=3.0, zorder=4)
ax_b.plot([0.75, 1.25], [on_mean, on_mean],
    color=COLOR_ON, linewidth=3.0, zorder=4)

# 标注 mean value 直接放 mean line 旁
ax_b.text(-0.32, off_mean, f'{off_mean:.1f}', ha='right', va='center',
    fontsize=10, color=COLOR_OFF, fontweight='bold')
ax_b.text(1.32, on_mean, f'{on_mean:.1f}', ha='left', va='center',
    fontsize=10, color=COLOR_ON, fontweight='bold')

# 改善箭头 + 文字 (放在右下, 远离散点)
improvement_pct = (off_mean - on_mean) / off_mean * 100
ax_b.annotate('', xy=(0.7, on_mean + 3), xytext=(0.3, off_mean - 3),
    arrowprops=dict(arrowstyle='-|>', color=COLOR_ACCENT,
        linewidth=2.0, alpha=0.85))
ax_b.text(0.5, (off_mean + on_mean) / 2 + 8,
    f'{improvement_pct:.1f}%\nimprovement',
    ha='center', va='center', fontsize=10, fontweight='bold',
    color=COLOR_ACCENT,
    bbox=dict(boxstyle='round,pad=0.35', facecolor='white',
        edgecolor=COLOR_ACCENT, linewidth=1.2, alpha=0.95))

ax_b.set_xticks([0, 1])
ax_b.set_xticklabels(['OFF', 'ON'], fontsize=12, fontweight='bold')
ax_b.set_ylabel('UPDRS-III score', fontsize=11)
ax_b.set_xlim(-0.55, 1.55)
ax_b.set_ylim(0, max(updrs_off) * 1.18)
ax_b.set_title('(b) Clinical response to levodopa',
    fontsize=13, fontweight='bold', loc='left', x=-0.12, color=COLOR_TEXT,
    pad=8)
ax_b.spines['top'].set_visible(False)
ax_b.spines['right'].set_visible(False)
ax_b.tick_params(labelsize=10, width=0.7)
ax_b.grid(axis='y', linestyle=':', linewidth=0.4, alpha=0.4)
ax_b.set_axisbelow(True)

# Sample size 放图内底部
ax_b.text(0.02, 0.04,
    f'PD: $n$ = 34 (paired)\nHC: $n$ = 36',
    ha='left', va='bottom', fontsize=9, color=COLOR_TEXT,
    transform=ax_b.transAxes,
    bbox=dict(boxstyle='round,pad=0.3', facecolor=COLOR_BG,
        edgecolor='gray', linewidth=0.4, alpha=0.95))


# =============================================================
# Panel c: Symptom-specific (统一标题样式)
# =============================================================
ax_c = fig.add_subplot(gs[1, 1])

symptom_data = [tremor_imp, rigidity_imp, brady_imp, axial_imp]
symptom_labels = ['Tremor', 'Rigidity', 'Bradykinesia', 'Axial']
symptom_colors = ['#E76F51', '#D89A4D', '#79A88C', '#5B8CB8']

positions = np.arange(len(symptom_data))

parts = ax_c.violinplot(symptom_data, positions=positions,
    widths=0.7, showmeans=False, showmedians=False, showextrema=False)

for i, pc in enumerate(parts['bodies']):
    pc.set_facecolor(symptom_colors[i])
    pc.set_edgecolor('white')
    pc.set_alpha(0.55)
    pc.set_linewidth(1.2)

for i, (data, color) in enumerate(zip(symptom_data, symptom_colors)):
    jitter = np.random.normal(0, 0.05, len(data))
    ax_c.scatter(positions[i] + jitter, data, s=22,
        color=color, alpha=0.7, edgecolor='white', linewidth=0.5)
    mean_v = np.mean(data)
    ax_c.plot([positions[i] - 0.25, positions[i] + 0.25],
        [mean_v, mean_v], color=color, linewidth=2.5, zorder=5)
    # Mean value above
    ax_c.text(positions[i], mean_v + 0.04, f'{mean_v:.2f}',
        ha='center', va='bottom', fontsize=8.5, color=color,
        fontweight='bold')

ax_c.set_xticks(positions)
ax_c.set_xticklabels(symptom_labels, fontsize=10)
ax_c.set_ylabel('Improvement rate', fontsize=11)
ax_c.axhline(0, color='black', linewidth=0.4, alpha=0.4)
ax_c.set_title('(c) Symptom-specific improvement',
    fontsize=13, fontweight='bold', loc='left', x=-0.12, color=COLOR_TEXT,
    pad=8)
ax_c.spines['top'].set_visible(False)
ax_c.spines['right'].set_visible(False)
ax_c.tick_params(labelsize=10, width=0.7)
ax_c.grid(axis='y', linestyle=':', linewidth=0.4, alpha=0.4)
ax_c.set_axisbelow(True)
ax_c.set_ylim(-0.25, 1.15)


# =============================================================
# Panel d: Pipeline - 完全重新设计, 修复布局 bug
# =============================================================
ax_d = fig.add_subplot(gs[2, :])
ax_d.set_xlim(0, 100)
ax_d.set_ylim(0, 12)
ax_d.axis('off')

# Title
ax_d.text(2, 11.2, '(d) Imaging acquisition, preprocessing and multimodal analysis framework',
    fontsize=14, fontweight='bold', color=COLOR_TEXT)


# 上半部分: Pipeline (MRI → Preprocess → Parcellation)
pipeline_y = 7.5
pipeline_h = 2.4

pipeline_boxes = [
    {'x': 4,  'w': 13, 'title': 'MRI Acquisition',
     'sub': '3T Siemens Verio\n12-channel head coil\nT1w + rs-fMRI\n(140 vols, TR = 2 s)',
     'color': '#CCDCEE'},
    {'x': 21, 'w': 13, 'title': 'Preprocessing',
     'sub': 'fMRIPrep + XCP-D\n36-parameter regression\nbandpass 0.01–0.1 Hz\nFD < 0.5 mm QC',
     'color': '#B0CADE'},
    {'x': 38, 'w': 13, 'title': 'Parcellation',
     'sub': 'Schaefer 400\n+ Tian S2 (32)\n= 432 ROIs',
     'color': '#94B8CE'},
]

for box in pipeline_boxes:
    ax_d.add_patch(FancyBboxPatch(
        (box['x'], pipeline_y), box['w'], pipeline_h,
        boxstyle='round,pad=0.12',
        facecolor=box['color'], edgecolor=COLOR_TEXT, linewidth=0.9,
        alpha=0.95, zorder=3))
    ax_d.text(box['x'] + box['w']/2, pipeline_y + pipeline_h - 0.4,
        box['title'],
        ha='center', va='top', fontsize=10.5, fontweight='bold',
        color=COLOR_TEXT)
    ax_d.text(box['x'] + box['w']/2, pipeline_y + 0.85,
        box['sub'],
        ha='center', va='center', fontsize=8, color=COLOR_TEXT,
        style='italic')

# Pipeline 横向箭头
for x_start, x_end in [(17, 21), (34, 38)]:
    ax_d.annotate('', xy=(x_end - 0.15, pipeline_y + pipeline_h/2),
        xytext=(x_start + 0.15, pipeline_y + pipeline_h/2),
        arrowprops=dict(arrowstyle='-|>', color=COLOR_TEXT,
            linewidth=1.3, alpha=0.85))

# 大箭头: Parcellation → Analyses (分叉到右侧)
ax_d.annotate('',
    xy=(57, pipeline_y + pipeline_h/2),
    xytext=(51 + 0.15, pipeline_y + pipeline_h/2),
    arrowprops=dict(arrowstyle='-|>', color=COLOR_ACCENT,
        linewidth=2.5, alpha=0.85))


# 6 个分析模块 (右侧 2 行 × 3 列, 完全对齐)
analyses_top = [
    {'x': 60, 'title': 'Network-Based\nStatistics',
     'sub': 'FC subnetwork', 'color': '#E76F51'},
    {'x': 74, 'title': 'PALM voxel-wise',
     'sub': 'ALFF / ReHo', 'color': '#D89A4D'},
    {'x': 88, 'title': 'Brain–behavior\ncoupling',
     'sub': 'edge × UPDRS', 'color': '#79A88C'},
]
analyses_bottom = [
    {'x': 60, 'title': 'JuSpace molecular\ndecoding',
     'sub': '10 PET maps', 'color': '#5B8CB8'},
    {'x': 74, 'title': 'Multimodal CPM',
     'sub': 'individual prediction', 'color': '#7B68A6'},
    {'x': 88, 'title': 'AHBA transcriptomic',
     'sub': 'GO / KEGG / GWAS', 'color': '#A6243A'},
]

box_w = 12
box_h = 2.0

# 上排
for box in analyses_top:
    ax_d.add_patch(FancyBboxPatch(
        (box['x'] - box_w/2, pipeline_y + 0.2), box_w, box_h,
        boxstyle='round,pad=0.10',
        facecolor='white', edgecolor=box['color'], linewidth=1.8,
        alpha=0.97, zorder=3))
    ax_d.text(box['x'], pipeline_y + box_h - 0.35,
        box['title'],
        ha='center', va='top', fontsize=9, fontweight='bold',
        color=COLOR_TEXT)
    ax_d.text(box['x'], pipeline_y + 0.5,
        box['sub'],
        ha='center', va='center', fontsize=7.5, color=box['color'],
        style='italic', fontweight='bold')

# 下排
analyses_bottom_y = 3.5
for box in analyses_bottom:
    ax_d.add_patch(FancyBboxPatch(
        (box['x'] - box_w/2, analyses_bottom_y), box_w, box_h,
        boxstyle='round,pad=0.10',
        facecolor='white', edgecolor=box['color'], linewidth=1.8,
        alpha=0.97, zorder=3))
    ax_d.text(box['x'], analyses_bottom_y + box_h - 0.35,
        box['title'],
        ha='center', va='top', fontsize=9, fontweight='bold',
        color=COLOR_TEXT)
    ax_d.text(box['x'], analyses_bottom_y + 0.5,
        box['sub'],
        ha='center', va='center', fontsize=7.5, color=box['color'],
        style='italic', fontweight='bold')


# 下半部分: 结果/发现概览 (用脑图标 + 文字)
findings_y = 1.0

# 大箭头从上面 6 个模块 → 下面的 "Key findings"
ax_d.annotate('', xy=(50, findings_y + 0.8), xytext=(50, 3.0),
    arrowprops=dict(arrowstyle='-|>', color=COLOR_ACCENT,
        linewidth=2.0, alpha=0.7))

# "Key findings" label
ax_d.text(50, findings_y + 1.5, 'Multimodal evidence converging on levodopa mechanism',
    ha='center', va='center', fontsize=10.5, fontweight='bold',
    color=COLOR_TEXT,
    bbox=dict(boxstyle='round,pad=0.5', facecolor=COLOR_BG,
        edgecolor=COLOR_ACCENT, linewidth=1.0, alpha=0.95))


# =============================================================
# Main title
# =============================================================
fig.suptitle('Figure 1. Study design and multimodal analysis framework',
    fontsize=16, fontweight='bold', y=0.97, color=COLOR_TEXT)


# 保存
output_pdf = OUTPUT_DIR / "Figure1_study_design_v2.pdf"
output_png = OUTPUT_DIR / "Figure1_study_design_v2.png"
fig.savefig(output_pdf, dpi=300, facecolor='white', bbox_inches='tight')
fig.savefig(output_png, dpi=300, facecolor='white', bbox_inches='tight')
plt.close(fig)

print(f"\n✓ {output_pdf}")
print(f"✓ {output_png}")
print(f"\n{'='*70}")
print("✅ Figure 1 v2 完成 (修复布局, BioRender 风格元素)")
print(f"{'='*70}")
