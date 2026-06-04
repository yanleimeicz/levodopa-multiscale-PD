"""
Panel (e) ReHo - 100% 复用 figure2_plan_C_direct_plotly.py 渲染逻辑
=============================================================
所有渲染代码从原脚本一字不差复制
只换:
  - 数据: ALFF → ReHo
  - 半球: R → L
  - panel id: a/b/c → e

输出风格 = 100% 与 Panel a/b/c 一致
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
from pathlib import Path

# 检查 plotly + kaleido (与原脚本一致)
try:
    import plotly.graph_objects as go
except ImportError:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'plotly'])
    import plotly.graph_objects as go

try:
    import kaleido
except ImportError:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'kaleido==0.1.0.post1'])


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
SURF_L = SURF_DIR / "fsLR_L_midthickness_32k.surf.gii"


# ===== ReHo task (与 ALFF tasks 同结构, 只换路径) =====
TASK = {
    'panel': 'e',
    'short': 'ReHo_PDON_vs_HC_L',
    'title': 'PD-ON vs HC ReHo',
    'fwep_path': WORKDIR / "group_stats_lenient" / "PDON_vs_HC_reho" / "palm_reho_L_tfce_tstat_fwep.gii",
    't_path':    WORKDIR / "group_stats_lenient" / "PDON_vs_HC_reho" / "palm_reho_L_dpv_tstat.gii",
    'hemi': 'L',
}


# ===== 加载 surface mesh (与原脚本一致) =====
print("\n📂 加载 surface mesh...")
def load_gii_surface(path):
    img = nib.load(str(path))
    coords = img.darrays[0].data
    faces = img.darrays[1].data
    return coords, faces

coords_L, faces_L = load_gii_surface(SURF_L)
print(f"   L: {coords_L.shape[0]} vertices, {faces_L.shape[0]} faces")


# ===== Plotly 渲染 (一字不差从原脚本复制) =====

HOT_COLORSCALE = [
    [0.0, '#FFE5B4'],
    [0.4, '#FF6B35'],
    [1.0, '#7C0707'],
]


def render_plotly_surface(coords, faces, t_data, output_png,
                          vmin, vmax, view='lateral', hemi='R',
                          width=1600, height=1200):
    """直接用 plotly Mesh3d 渲染 surface (复用)"""
    
    intensity = t_data.copy().astype(float)
    nan_mask = np.isnan(intensity)
    intensity[nan_mask] = vmin - 1
    
    face_intensity = np.array([
        max(intensity[i], intensity[j], intensity[k])
        for i, j, k in faces
    ])
    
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
    
    fig.write_image(str(output_png), width=width, height=height, scale=1)


def _interpolate_colorscale(colorscale, t):
    """colorscale 插值"""
    t = max(0.0, min(1.0, t))
    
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
    """加载 PALM 数据"""
    fwep = nib.load(str(fwep_path)).darrays[0].data
    t = nib.load(str(t_path)).darrays[0].data
    sig_mask = fwep > 1.30103   # -log10(0.05)
    
    t_thresholded = t.copy().astype(np.float32)
    t_thresholded[~sig_mask] = np.nan
    
    if sig_mask.sum() > 0:
        t_sig = t[sig_mask]
        vmin = max(t_sig.min(), 0)
        vmax = t_sig.max()
    else:
        vmin, vmax = 0, 5
    return t_thresholded, fwep, sig_mask, vmin, vmax


# 自定义 colormap (用于 colorbar)
hot_cmap = LinearSegmentedColormap.from_list(
    'sig_hot', [(0.0, '#FFE5B4'), (0.4, '#FF6B35'), (1.0, '#7C0707')]
)


def generate_panel(task, output_basename):
    """生成 panel (与原脚本 generate_panel 完全一致)"""
    if not (task['fwep_path'].exists() and task['t_path'].exists()):
        print(f"   ⚠ 文件缺失")
        return None
    
    t_thresh, fwep, sig_mask, vmin, vmax = load_palm_data(
        task['fwep_path'], task['t_path'])
    
    print(f"   显著 vertex: {sig_mask.sum()}, t 范围: [{vmin:.2f}, {vmax:.2f}]")
    
    coords = coords_L
    faces = faces_L
    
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
    
    # 拼装最终 panel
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
    return sig_mask.sum(), vmax


# ===== 主流程 =====
print("\n" + "="*70)
print("Panel (e): ReHo PD-ON vs HC (复用 ALFF 渲染)")
print("="*70)

print(f"\n📐 Panel {TASK['panel']}: {TASK['title']}")
output_name = f"Panel_{TASK['panel']}_{TASK['short']}"
result = generate_panel(TASK, output_name)

if result:
    n_sig, vmax = result
    print(f"\n{'='*70}")
    print(f"✅ 完成")
    print(f"{'='*70}")
    print(f"\n  Panel (e) ReHo:")
    print(f"    {n_sig} significant vertices")
    print(f"    max t = {vmax:.2f}")
    print(f"    输出: {PANELS_DIR / (output_name + '.png')}")
    print(f"\n下一步: 拼接 Figure 2 v3 (5 panel)")
