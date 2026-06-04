"""
Plan C++: 直接用 plotly 画 surface mesh, 绕开 nilearn bug
=============================================================
nilearn 的 PlotlySurfaceFigure 类在 nilearn 0.10.x 有 bug:
  - "name 'go' is not defined"
  - 是 nilearn 自身 import 错误, 不是用户问题

解决方案: 直接用 plotly.graph_objects.Mesh3d, 完全绕过 nilearn.

工作流:
  1. 加载 fsLR 32k surface mesh (vertices + faces)
  2. 加载 PALM t 值 + fwep 阈值化
  3. 用 plotly Mesh3d 渲染:
     - intensity = t 值
     - colorscale = 自定义 hot
     - 不显著 vertex 透明
  4. plotly write_image 导出 PNG
  
特性:
  - WebGL 渲染, 抗锯齿
  - NaN 自动透明
  - Lateral / Medial 视角自由设置 camera angle
"""

import os
import sys
import subprocess
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.gridspec import GridSpec
from collections import Counter
from pathlib import Path

# 检查 plotly + kaleido
try:
    import plotly.graph_objects as go
except ImportError:
    print("⚠ plotly 未安装, 装一下...")
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'plotly'])
    import plotly.graph_objects as go

try:
    import kaleido
except ImportError:
    print("⚠ kaleido 未安装, 装一下...")
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'kaleido==0.1.0.post1'])
    import kaleido

#print(f"✓ plotly {go.__module__.split('.')[0]} ready")


WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

VIZ_DIR = WORKDIR / "fc_visualization_432"
PANELS_DIR = VIZ_DIR / "FINAL_brain_style" / "figure2_panels_planC"
TEMP_DIR = PANELS_DIR / "_temp"
PANELS_DIR.mkdir(exist_ok=True, parents=True)
TEMP_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    'font.family': 'Arial',
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.bbox': 'tight',
})

SURF_DIR = WORKDIR / "surfaces"
SURF_R = SURF_DIR / "fsLR_R_midthickness_32k.surf.gii"
SURF_L = SURF_DIR / "fsLR_L_midthickness_32k.surf.gii"
ATLAS = WORKDIR / "atlas" / "Schaefer2018_400Parcels_7Networks_order_64k.dlabel.nii"

TASKS = [
    {
        'panel': 'a',
        'short': 'PDOFF_vs_HC_ALFF',
        'title': 'PD-OFF vs HC',
        'fwep_path': WORKDIR / "group_stats_lenient" / "PDOFF_vs_HC_alff" / "palm_alff_R_tfce_tstat_fwep.gii",
        't_path': WORKDIR / "group_stats_lenient" / "PDOFF_vs_HC_alff" / "palm_alff_R_dpv_tstat.gii",
        'hemi': 'R',
    },
    {
        'panel': 'b',
        'short': 'PDON_vs_HC_ALFF',
        'title': 'PD-ON vs HC',
        'fwep_path': WORKDIR / "group_stats_lenient" / "PDON_vs_HC_alff" / "palm_alff_R_tfce_tstat_fwep.gii",
        't_path': WORKDIR / "group_stats_lenient" / "PDON_vs_HC_alff" / "palm_alff_R_dpv_tstat.gii",
        'hemi': 'R',
    },
    {
        'panel': 'c',
        'short': 'Rigidity_ALFF',
        'title': 'Rigidity correlation',
        'fwep_path': WORKDIR / "symptom_correlation_lenient" / "rigidity_alff" / "palm_rigidity_alff_R_tfce_tstat_fwep.gii",
        't_path': WORKDIR / "symptom_correlation_lenient" / "rigidity_alff" / "palm_rigidity_alff_R_dpv_tstat.gii",
        'hemi': 'R',
    },
]

NETWORK_COLORS = {
    'Vis': '#781286', 'SomMot': '#4682B4', 'DorsAttn': '#00760E',
    'SalVentAttn': '#C43AFA', 'Limbic': '#DCF8A4', 'Cont': '#E69422',
    'Default': '#CD3E4E',
}


# ===== 加载 surface mesh =====
print("\n📂 加载 surface mesh...")
def load_gii_surface(path):
    img = nib.load(str(path))
    coords = img.darrays[0].data  # (N, 3) vertices
    faces = img.darrays[1].data   # (M, 3) triangles
    return coords, faces

coords_R, faces_R = load_gii_surface(SURF_R)
coords_L, faces_L = load_gii_surface(SURF_L)
print(f"   R: {coords_R.shape[0]} vertices, {faces_R.shape[0]} faces")


# ===== 加载 atlas =====
print("📂 加载 Schaefer atlas...")
atlas_img = nib.load(str(ATLAS))
atlas_data = atlas_img.get_fdata().squeeze().astype(int)
label_dict = atlas_img.header.get_axis(0).label[0]
roi_id_to_name = {k: v[0] for k, v in label_dict.items() if k > 0}
sch_ax1 = atlas_img.header.get_axis(1)


def slice_to_array(s, total_size):
    if isinstance(s, slice):
        start = s.start if s.start is not None else 0
        stop = s.stop if s.stop is not None else total_size
        return np.arange(start, stop)
    return np.asarray(s)


sch_lh = sch_rh = None
for name, indices, model in sch_ax1.iter_structures():
    if name == 'CIFTI_STRUCTURE_CORTEX_LEFT':
        idx = slice_to_array(indices, len(atlas_data))
        v = getattr(model, 'vertex', None)
        sch_lh = {'idx': idx, 'vertex': np.asarray(v) if v is not None else np.arange(len(idx))}
    elif name == 'CIFTI_STRUCTURE_CORTEX_RIGHT':
        idx = slice_to_array(indices, len(atlas_data))
        v = getattr(model, 'vertex', None)
        sch_rh = {'idx': idx, 'vertex': np.asarray(v) if v is not None else np.arange(len(idx))}


def vertex_to_roi(hemi_data):
    sch_roi = atlas_data[hemi_data['idx']]
    vertex_roi = np.zeros(32492, dtype=int)
    for i, v in enumerate(hemi_data['vertex']):
        vertex_roi[v] = sch_roi[i]
    return vertex_roi


vertex_roi_R = vertex_to_roi(sch_rh)


# ===== Plotly 渲染核心 =====

# Custom hot colorscale (亮黄→深红)
HOT_COLORSCALE = [
    [0.0, '#FFE5B4'],
    [0.4, '#FF6B35'],
    [1.0, '#7C0707'],
]


def render_plotly_surface(coords, faces, t_data, output_png,
                          vmin, vmax, view='lateral', hemi='R',
                          width=1600, height=1200):
    """直接用 plotly Mesh3d 渲染 surface"""
    
    # 不显著 (NaN) 的处理: 设为底色, 用 mask 控制透明度
    intensity = t_data.copy().astype(float)
    nan_mask = np.isnan(intensity)
    intensity[nan_mask] = vmin - 1  # 设为 colorscale 之下, 会显示为最低色
    
    # 计算每个 face 的最大 intensity (决定面是否显示色彩)
    face_intensity = np.array([
        max(intensity[i], intensity[j], intensity[k])
        for i, j, k in faces
    ])
    
    # 创建两层 mesh:
    # 1. 灰色底 (所有 vertex), 显示脑皮层 surface
    # 2. 显著区彩色覆盖 (只有显著 vertex 的 face)
    
    fig = go.Figure()
    
    # 第一层: 灰色脑皮层
    fig.add_trace(go.Mesh3d(
        x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        color='lightgray',
        opacity=1.0,
        lighting=dict(ambient=0.6, diffuse=0.6, specular=0.05),
        lightposition=dict(x=0, y=0, z=10000),
        showscale=False,
        hoverinfo='skip',
    ))
    
    # 第二层: 显著区彩色
    sig_faces_mask = face_intensity > vmin
    if sig_faces_mask.sum() > 0:
        sig_faces = faces[sig_faces_mask]
        face_colors = face_intensity[sig_faces_mask]
        face_colors = np.clip(face_colors, vmin, vmax)
        
        fig.add_trace(go.Mesh3d(
            x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
            i=sig_faces[:, 0], j=sig_faces[:, 1], k=sig_faces[:, 2],
            facecolor=[
                _interpolate_colorscale(HOT_COLORSCALE, (v - vmin) / (vmax - vmin))
                for v in face_colors
            ],
            opacity=1.0,
            lighting=dict(ambient=0.7, diffuse=0.7, specular=0.1),
            lightposition=dict(x=0, y=0, z=10000),
            showscale=False,
            hoverinfo='skip',
        ))
    
    # 设置 camera
    cameras = {
        ('R', 'lateral'): dict(eye=dict(x=2.0, y=0, z=0)),
        ('R', 'medial'):  dict(eye=dict(x=-2.0, y=0, z=0)),
        ('L', 'lateral'): dict(eye=dict(x=-2.0, y=0, z=0)),
        ('L', 'medial'):  dict(eye=dict(x=2.0, y=0, z=0)),
    }
    camera = cameras.get((hemi, view), cameras[('R', 'lateral')])
    
    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            bgcolor='white',
            camera=camera,
            aspectmode='data',
        ),
        paper_bgcolor='white',
        margin=dict(l=0, r=0, t=0, b=0),
        showlegend=False,
        width=width, height=height,
    )
    
    # 导出 PNG
    fig.write_image(str(output_png), width=width, height=height, scale=1)


def _interpolate_colorscale(colorscale, t):
    """colorscale 插值: t in [0, 1] → '#XXXXXX'"""
    t = max(0.0, min(1.0, t))
    
    # 找到包围 t 的两个 stop
    for i in range(len(colorscale) - 1):
        s1, c1 = colorscale[i]
        s2, c2 = colorscale[i + 1]
        if s1 <= t <= s2:
            local_t = (t - s1) / (s2 - s1) if s2 > s1 else 0
            r1, g1, b1 = int(c1[1:3], 16), int(c1[3:5], 16), int(c1[5:7], 16)
            r2, g2, b2 = int(c2[1:3], 16), int(c2[3:5], 16), int(c2[5:7], 16)
            r = int(r1 + local_t * (r2 - r1))
            g = int(g1 + local_t * (g2 - g1))
            b = int(b1 + local_t * (b2 - b1))
            return f'#{r:02x}{g:02x}{b:02x}'
    return colorscale[-1][1]


def load_palm_data(fwep_path, t_path):
    fwep = nib.load(str(fwep_path)).darrays[0].data
    t = nib.load(str(t_path)).darrays[0].data
    sig_mask = fwep > 1.30103
    
    t_thresholded = t.copy().astype(np.float32)
    t_thresholded[~sig_mask] = np.nan
    
    if sig_mask.sum() > 0:
        t_sig = t[sig_mask]
        vmin = max(t_sig.min(), 0)
        vmax = t_sig.max()
    else:
        vmin, vmax = 0, 5
    return t_thresholded, fwep, sig_mask, vmin, vmax


def get_roi_distribution(fwep_data, atlas_vertex_roi):
    sig_mask = fwep_data > 1.30103
    sig_rois = atlas_vertex_roi[sig_mask]
    sig_rois = sig_rois[sig_rois > 0]
    counter = Counter(sig_rois)
    net_counter = Counter()
    for roi_id, cnt in counter.items():
        roi_name = roi_id_to_name.get(roi_id, '?')
        parts = roi_name.split('_')
        if len(parts) >= 3:
            net = parts[2]
            net_counter[net] += cnt
    return net_counter


# 自定义 colormap (用于 colorbar)
hot_cmap = LinearSegmentedColormap.from_list(
    'sig_hot', [(0.0, '#FFE5B4'), (0.4, '#FF6B35'), (1.0, '#7C0707')]
)


def generate_panel(task, output_basename):
    """生成 panel a/b/c"""
    if not (task['fwep_path'].exists() and task['t_path'].exists()):
        print(f"   ⚠ 文件缺失")
        return None
    
    t_thresh, fwep, sig_mask, vmin, vmax = load_palm_data(
        task['fwep_path'], task['t_path'])
    
    print(f"   显著 vertex: {sig_mask.sum()}, t 范围: [{vmin:.2f}, {vmax:.2f}]")
    
    coords = coords_R if task['hemi'] == 'R' else coords_L
    faces = faces_R if task['hemi'] == 'R' else faces_L
    
    # 渲染 lateral 和 medial
    png_lat = TEMP_DIR / f"{output_basename}_lateral.png"
    png_med = TEMP_DIR / f"{output_basename}_medial.png"
    
    print(f"   渲染 lateral...", end=' ', flush=True)
    render_plotly_surface(coords, faces, t_thresh, png_lat,
        vmin, vmax, view='lateral', hemi=task['hemi'])
    print(f"✓")
    
    print(f"   渲染 medial...", end=' ', flush=True)
    render_plotly_surface(coords, faces, t_thresh, png_med,
        vmin, vmax, view='medial', hemi=task['hemi'])
    print(f"✓")
    
    # 拼装最终 panel: lateral + medial + colorbar
    import matplotlib.image as mpimg
    
    fig = plt.figure(figsize=(6.5, 7.5), facecolor='white')
    gs = GridSpec(
        nrows=3, ncols=1,
        height_ratios=[3, 3, 0.3],
        hspace=0.05,
        figure=fig,
        left=0.04, right=0.96, top=0.97, bottom=0.05,
    )
    
    # Lateral
    ax1 = fig.add_subplot(gs[0])
    img1 = mpimg.imread(str(png_lat))
    ax1.imshow(img1)
    ax1.axis('off')
    ax1.text(0.96, 0.04, 'lateral', transform=ax1.transAxes,
        fontsize=11, color='gray', ha='right', va='bottom', style='italic')
    
    # Medial
    ax2 = fig.add_subplot(gs[1])
    img2 = mpimg.imread(str(png_med))
    ax2.imshow(img2)
    ax2.axis('off')
    ax2.text(0.96, 0.04, 'medial', transform=ax2.transAxes,
        fontsize=11, color='gray', ha='right', va='bottom', style='italic')
    
    # Colorbar
    ax_cbar = fig.add_subplot(gs[2])
    norm = Normalize(vmin=vmin, vmax=vmax)
    sm = ScalarMappable(cmap=hot_cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, cax=ax_cbar, orientation='horizontal')
    cbar.set_label(
        f"t-statistic   |   {sig_mask.sum()} vertices, max t = {vmax:.2f}, min FWE p = {10**(-fwep.max()):.3f}",
        fontsize=10,
    )
    cbar.ax.tick_params(labelsize=9, width=0.5)
    cbar.outline.set_linewidth(0.5)
    
    png_path = PANELS_DIR / f"{output_basename}.png"
    pdf_path = PANELS_DIR / f"{output_basename}.pdf"
    fig.savefig(png_path, dpi=600, facecolor='white', bbox_inches='tight')
    fig.savefig(pdf_path, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    
    print(f"   ✓ {png_path.name} (600 DPI)")
    
    return get_roi_distribution(fwep, vertex_roi_R)


def generate_panel_d(all_distributions):
    """Panel D: 7 网络分布柱状图"""
    nets_to_show = ['Cont', 'Default', 'Limbic', 'SomMot', 'Vis', 'DorsAttn', 'SalVentAttn']
    panel_short = ['PD-OFF vs HC', 'PD-ON vs HC', 'Rigidity']
    bar_colors = ['#4682B4', '#CD3E4E', '#E69422']
    
    data_matrix = np.zeros((len(panel_short), len(nets_to_show)))
    for i, dist in enumerate(all_distributions):
        total = sum(dist.values())
        for j, net in enumerate(nets_to_show):
            data_matrix[i, j] = 100 * dist.get(net, 0) / total if total > 0 else 0
    
    fig, ax = plt.subplots(figsize=(7, 5.5), facecolor='white')
    x = np.arange(len(nets_to_show))
    width = 0.27
    
    for i in range(len(panel_short)):
        offset = (i - 1) * width
        ax.bar(x + offset, data_matrix[i], width,
               color=bar_colors[i], alpha=0.88,
               edgecolor='black', linewidth=0.5,
               label=panel_short[i])
        for j, val in enumerate(data_matrix[i]):
            if val > 5:
                ax.text(x[j] + offset, val + 1.5, f'{val:.0f}%',
                    ha='center', va='bottom', fontsize=8,
                    color=bar_colors[i], fontweight='bold')
    
    ax.set_xticks(x)
    ax.set_xticklabels(nets_to_show, rotation=30, ha='right', fontsize=11)
    for i, net in enumerate(nets_to_show):
        ax.get_xticklabels()[i].set_color(NETWORK_COLORS.get(net, 'black'))
        ax.get_xticklabels()[i].set_fontweight('bold')
    
    ax.set_ylabel('% of significant vertices', fontsize=11)
    ax.legend(fontsize=10, loc='upper right', frameon=False)
    ax.tick_params(labelsize=10, width=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(0.6)
    ax.spines['bottom'].set_linewidth(0.6)
    ax.grid(axis='y', linestyle=':', linewidth=0.4, alpha=0.5)
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(data_matrix.max() * 1.15, 60))
    
    plt.tight_layout()
    
    png_path = PANELS_DIR / "Panel_d_NetworkBreakdown.png"
    pdf_path = PANELS_DIR / "Panel_d_NetworkBreakdown.pdf"
    fig.savefig(png_path, dpi=600, facecolor='white', bbox_inches='tight')
    fig.savefig(pdf_path, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    
    print(f"\n   ✓ {png_path.name} (600 DPI)")


# ===== 主流程 =====
print("\n" + "="*70)
print("Plan C++: 直接 plotly + Mesh3d (绕开 nilearn bug)")
print("="*70)

all_distributions = []

for task in TASKS:
    print(f"\n📐 Panel {task['panel']}: {task['title']}")
    output_name = f"Panel_{task['panel']}_{task['short']}"
    net_dist = generate_panel(task, output_name)
    if net_dist is not None:
        all_distributions.append(net_dist)

if len(all_distributions) >= 3:
    print(f"\n📐 Panel d: Network breakdown")
    generate_panel_d(all_distributions)

print(f"\n{'='*70}\n✅ 完成\n{'='*70}")
print(f"\n输出: {PANELS_DIR}/")
for f in sorted(PANELS_DIR.iterdir()):
    if f.suffix in ['.png', '.pdf']:
        size = f.stat().st_size / 1e6
        print(f"  {f.name}  ({size:.1f} MB)")
