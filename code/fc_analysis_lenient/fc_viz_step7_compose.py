"""
FC 网络可视化 - 最终步骤: 合成 Figure 3 (Nat Med 标准布局)
=============================================================
合成主图布局:
  ┌──────────────────┬────────────────┐
  │   A: 7×7 矩阵    │   B: 弦图 D3    │
  │   (核心数字)      │   (核心视觉)     │
  ├──────────────────┴────────────────┤
  │   C: Glass brain top 50            │
  │   (解剖位置)                        │
  ├──────────────────┬────────────────┤
  │   D: Scatter E1a │   E: Scatter E1b│
  │   DA-VA correl   │   VA-DM correl  │
  └──────────────────┴────────────────┘

每个 panel 用 PNG 图片合成 (高质量), 不是重新画
"""

import os
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.gridspec as gridspec

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

VIZ_DIR = WORKDIR / "fc_visualization"
OUT_DIR = VIZ_DIR / "FINAL_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'Arial',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

contrasts = [
    'PDOFF_vs_PDON',
    'PDOFF_vs_HC',
    'PDON_vs_HC',
]

def safe_load(path):
    """读图, 不存在返回 None"""
    if Path(path).exists():
        return mpimg.imread(str(path))
    return None


def compose_figure(contrast, output_path):
    """合成一个对比的完整 Figure"""
    src_dir = VIZ_DIR / f"figure_{contrast}"
    
    # 列出可能的 panel 文件
    panel_b   = src_dir / f"panelB_network7x7_{contrast}.png"
    panel_d3  = src_dir / f"panelD3_chord_network_{contrast}.png"
    panel_c1  = src_dir / f"panelC1_glassbrain_top50_{contrast}.png"
    panel_e1  = src_dir / "panelE1_corr_main.png"  # 只有 PDOFF_vs_PDON 有
    
    # 检查文件存在
    print(f"\n📊 合成 Figure for {contrast}")
    for label, p in [('B', panel_b), ('D3', panel_d3), ('C1', panel_c1), ('E1', panel_e1)]:
        status = '✓' if p.exists() else '✗'
        print(f"   {status} Panel {label}: {p.name}")
    
    has_e1 = panel_e1.exists() and contrast == 'PDOFF_vs_PDON'
    
    # 创建大图
    if has_e1:
        fig = plt.figure(figsize=(13, 14))
        gs = gridspec.GridSpec(3, 2, figure=fig, height_ratios=[1, 0.85, 1],
                               hspace=0.18, wspace=0.10)
    else:
        fig = plt.figure(figsize=(13, 10))
        gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1, 0.85],
                               hspace=0.15, wspace=0.10)
    
    # Panel A: 7×7 网络矩阵
    ax_a = fig.add_subplot(gs[0, 0])
    img_b = safe_load(panel_b)
    if img_b is not None:
        ax_a.imshow(img_b)
    ax_a.axis('off')
    ax_a.text(-0.02, 1.0, 'a', transform=ax_a.transAxes,
              fontsize=18, fontweight='bold', va='top', ha='right')
    
    # Panel B: 弦图 D3
    ax_b = fig.add_subplot(gs[0, 1])
    img_d3 = safe_load(panel_d3)
    if img_d3 is not None:
        ax_b.imshow(img_d3)
    ax_b.axis('off')
    ax_b.text(-0.02, 1.0, 'b', transform=ax_b.transAxes,
              fontsize=18, fontweight='bold', va='top', ha='right')
    
    # Panel C: 玻璃脑 (跨两列)
    ax_c = fig.add_subplot(gs[1, :])
    img_c1 = safe_load(panel_c1)
    if img_c1 is not None:
        ax_c.imshow(img_c1)
    ax_c.axis('off')
    ax_c.text(-0.01, 1.0, 'c', transform=ax_c.transAxes,
              fontsize=18, fontweight='bold', va='top', ha='right')
    
    # Panel D & E: 散点图 (只有 PDOFF_vs_PDON)
    if has_e1:
        # E1 是已经合并的两个图, 直接占两列
        ax_de = fig.add_subplot(gs[2, :])
        img_e1 = safe_load(panel_e1)
        if img_e1 is not None:
            ax_de.imshow(img_e1)
        ax_de.axis('off')
        ax_de.text(-0.01, 1.0, 'd', transform=ax_de.transAxes,
                   fontsize=18, fontweight='bold', va='top', ha='right')
    
    # 总标题
    title_map = {
        'PDOFF_vs_PDON': 'Levodopa-induced functional connectivity reorganization in PD',
        'PDOFF_vs_HC':   'PD-OFF vs healthy controls: disease-state functional connectivity',
        'PDON_vs_HC':    'PD-ON vs healthy controls: treated-state functional connectivity',
    }
    fig.suptitle(title_map.get(contrast, contrast),
                 fontsize=14, fontweight='bold', y=0.995)
    
    # 保存
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(str(output_path).replace('.pdf', '.png'),
                dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  ✓ 输出: {output_path.name}")


# ===== 主流程 =====
print(f"\n{'='*60}")
print("合成最终 Figure (Nat Med 布局)")
print(f"{'='*60}")

for contrast in contrasts:
    output = OUT_DIR / f"FIGURE_{contrast}.pdf"
    compose_figure(contrast, output)

print(f"\n{'='*60}")
print(f"✅ 全部完成")
print(f"{'='*60}")
print(f"\n最终输出位置: {OUT_DIR}/")
print(f"\n💡 主图 (PD-OFF vs PD-ON) 是论文 Figure 3:")
print(f"   - Panel a: 7×7 网络矩阵 (核心数字)")
print(f"   - Panel b: 弦图 (网络间核心关系视觉)")
print(f"   - Panel c: 玻璃脑 Top 50 (解剖位置)")
print(f"   - Panel d: 散点图 (脑-临床相关 = 论文灵魂)")
print(f"\n💡 PD-OFF/ON vs HC 各 1 张 (Figure 2 / Figure 4):")
print(f"   - 同样布局, 没有散点图 (因为相关分析在配对内做)")
