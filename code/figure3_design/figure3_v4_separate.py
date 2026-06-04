"""
Figure 3 v4: 四个 panel 分别保存为独立图片 (用户自行用软件拼接)
=============================================================
基于 v3 修改:
  - 不再拼接成一张大图
  - (a) t-matrix          → Figure3a_tmatrix.png / .pdf
  - (b) glass brain        → Figure3b_glassbrain.png / .pdf
  - (c) donut             → Figure3c_donut.png / .pdf
  - (d) top hubs          → Figure3d_hubs.png / .pdf
  - glass brain 中间产物仍保留 (glass_brain_4views.png)
  - 配色 / 文字颜色 / 布局逻辑与 v3 保持一致
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.image import imread
from scipy import stats
from pathlib import Path
from nilearn import plotting

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

OUTPUT_DIR = WORKDIR / "figure3_design"
OUTPUT_DIR.mkdir(exist_ok=True)

# 单独 panel 的输出子目录
PANEL_DIR = OUTPUT_DIR / "panels_separate"
PANEL_DIR.mkdir(exist_ok=True)

NBS_DIR = WORKDIR / "fc_analysis_432" / "nbs_results"
FC_DIR = WORKDIR / "fc_analysis_432" / "fc_matrices"
SHARED_DIR = WORKDIR / "fc_visualization" / "shared"

plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 10,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.bbox': 'tight',
    'savefig.dpi': 300,
    'axes.linewidth': 0.8,
})

# 配色 (与 figure 1/2/7 统一)
COLOR_UP = '#E76F51'
COLOR_DOWN = '#4A90B8'
COLOR_NS = '#BDBDBD'
COLOR_HIGHLIGHT = '#A6243A'
COLOR_TEXT = '#2C3E50'
COLOR_BG = '#F5F5F5'

NETWORK_COLORS = {
    'Visual':       '#9B6DAA',
    'SomMot':       '#4A90B8',
    'DorsAttn':     '#5AAE61',
    'SalVentAttn':  '#C77FB4',
    'Limbic':       '#D9C66B',
    'Cont':         '#D89A4D',
    'Default':      '#E76F51',
    'Subcortex':    '#8B6F4E',
}

# === 加载数据 ===
print("\n📂 加载数据...")
roi_meta = pd.read_csv(SHARED_DIR / "roi_metadata_432.csv")
edges_df = pd.read_csv(NBS_DIR / "NBS_PDON_vs_HC_pos_T3.0_rank1_edges.csv")
print(f"   NBS edges: {len(edges_df)}")

master = pd.read_csv(WORKDIR / "Clinical data" / "master_clinical_imaging.csv")

def load_group(rows):
    fcs = []
    for _, r in rows.iterrows():
        f = FC_DIR / f"{r['bids_id']}_fc.npy"
        if f.exists():
            fcs.append(np.load(f))
    return np.stack(fcs) if fcs else None

pd_on_subj = master[(master['group']=='PD') & (master['session']=='ON')]
hc_subj = master[master['group']=='HC']
fcs_pdon = load_group(pd_on_subj)
fcs_hc = load_group(hc_subj)

n_rois = 432
iu = np.triu_indices(n_rois, k=1)
a_v = fcs_pdon[:, iu[0], iu[1]]
b_v = fcs_hc[:, iu[0], iu[1]]
t_vec, _ = stats.ttest_ind(a_v, b_v)
t_mat = np.zeros((n_rois, n_rois))
t_mat[iu] = t_vec
t_mat = t_mat + t_mat.T


# =============================================================
# 公共计算: 子网络节点 / degree / network counts
# =============================================================
sig_nodes_set = set(edges_df['roi_i'].astype(int).tolist() +
                    edges_df['roi_j'].astype(int).tolist())
sig_nodes = sorted(sig_nodes_set)

node_degree = {}
for _, edge in edges_df.iterrows():
    i, j = int(edge['roi_i']), int(edge['roi_j'])
    node_degree[i] = node_degree.get(i, 0) + 1
    node_degree[j] = node_degree.get(j, 0) + 1

roi_meta_indexed = roi_meta.set_index('roi_id')

network_order = ['Visual', 'SomMot', 'DorsAttn', 'SalVentAttn',
                 'Limbic', 'Cont', 'Default', 'Subcortex']

network_counts = {}
for nid in sig_nodes:
    if nid in roi_meta_indexed.index:
        net = roi_meta_indexed.loc[nid]['network']
        network_counts[net] = network_counts.get(net, 0) + 1


# =============================================================
# Step 1: 用 nilearn 生成 glass brain (4 views) —— 独立图片
# =============================================================
print("\n🧠 用 nilearn 渲染 glass brain (4 views)...")

sig_nodes_array = np.array(sig_nodes)
n_sig = len(sig_nodes_array)
adj_sig = np.zeros((n_sig, n_sig))
roi_to_idx = {nid: i for i, nid in enumerate(sig_nodes_array)}

for _, edge in edges_df.iterrows():
    i, j = int(edge['roi_i']), int(edge['roi_j'])
    if i in roi_to_idx and j in roi_to_idx:
        ii, jj = roi_to_idx[i], roi_to_idx[j]
        adj_sig[ii, jj] = edge['t_value']
        adj_sig[jj, ii] = edge['t_value']

coords_sig = np.array([
    [roi_meta_indexed.loc[nid]['mni_x'],
     roi_meta_indexed.loc[nid]['mni_y'],
     roi_meta_indexed.loc[nid]['mni_z']]
    for nid in sig_nodes_array
])

node_colors_sig = []
for nid in sig_nodes_array:
    net = roi_meta_indexed.loc[nid]['network']
    node_colors_sig.append(to_rgba(NETWORK_COLORS.get(net, '#888888')))
node_colors_sig = np.array(node_colors_sig)

node_sizes_sig = []
for nid in sig_nodes_array:
    deg = node_degree.get(nid, 1)
    node_sizes_sig.append(20 + deg * 8)
node_sizes_sig = np.array(node_sizes_sig)

# glass brain 单独保存 (PNG + PDF)
glass_path = OUTPUT_DIR / "glass_brain_4views.png"
fig_gb = plt.figure(figsize=(16, 4), facecolor='white')

display = plotting.plot_connectome(
    adj_sig, coords_sig,
    node_color=node_colors_sig,
    node_size=node_sizes_sig.tolist(),
    edge_cmap=plt.cm.Reds,
    edge_vmin=2.5, edge_vmax=5.5,
    edge_threshold=None,
    edge_kwargs={'linewidth': 0.7, 'alpha': 0.5},
    node_kwargs={'edgecolors': 'white', 'linewidths': 0.6},
    display_mode='lzry',
    title=None,
    figure=fig_gb,
    colorbar=False,
    annotate=False,
)
display.savefig(str(glass_path), dpi=300)
display.savefig(str(OUTPUT_DIR / "glass_brain_4views.pdf"), dpi=300)
display.close()
print(f"   ✓ {glass_path}")


# =============================================================
# Panel (a): t-matrix —— 独立图片
# =============================================================
print("\n📐 (a) t-matrix...")
fig_a = plt.figure(figsize=(6, 6), facecolor='white')
ax_a = fig_a.add_subplot(111)

roi_meta['net_rank'] = roi_meta['network'].apply(
    lambda x: network_order.index(x) if x in network_order else 99)
roi_meta_sorted = roi_meta.sort_values(['net_rank', 'hemi', 'roi_id']).reset_index(drop=True)
sort_idx = roi_meta_sorted['roi_id'].values - 1

t_mat_sorted = t_mat[np.ix_(sort_idx, sort_idx)]
vmax = np.percentile(np.abs(t_mat[t_mat != 0]), 99)

cmap_t = LinearSegmentedColormap.from_list(
    't_cmap_unified',
    [(0, COLOR_DOWN), (0.5, '#FFFFFF'), (1, COLOR_UP)]
)

im = ax_a.imshow(t_mat_sorted, cmap=cmap_t, vmin=-vmax, vmax=vmax,
    aspect='equal', interpolation='none')

boundaries = [(roi_meta_sorted['network'] == net).sum() for net in network_order]
cumulative = np.cumsum(boundaries)
for b in cumulative[:-1]:
    ax_a.axhline(b - 0.5, color='black', linewidth=0.5, alpha=0.5)
    ax_a.axvline(b - 0.5, color='black', linewidth=0.5, alpha=0.5)

positions = np.concatenate([[0], cumulative])
mid_positions = (positions[:-1] + positions[1:]) / 2
network_short = ['Vis', 'SMot', 'DAtt', 'SAtt', 'Limb', 'Cont', 'Def', 'Sub']
ax_a.set_xticks(mid_positions)
ax_a.set_xticklabels(network_short, fontsize=9)
ax_a.set_yticks(mid_positions)
ax_a.set_yticklabels(network_short, fontsize=9)

ax_a.set_title('(a) Group t-statistic matrix',
    fontsize=13, fontweight='bold', loc='left', x=-0.15, y=1.08,
    color=COLOR_TEXT)
ax_a.text(-0.15, 1.02, 'PD-ON vs HC, 432 × 432',
    transform=ax_a.transAxes, fontsize=10, style='italic',
    color=COLOR_TEXT)

cbar = plt.colorbar(im, ax=ax_a, fraction=0.046, pad=0.04)
cbar.ax.tick_params(labelsize=9)
cbar.set_label('t-value', fontsize=10)
cbar.outline.set_linewidth(0.5)

fig_a.savefig(PANEL_DIR / "Figure3a_tmatrix.png", dpi=300,
    facecolor='white', bbox_inches='tight')
fig_a.savefig(PANEL_DIR / "Figure3a_tmatrix.pdf", dpi=300,
    facecolor='white', bbox_inches='tight')
plt.close(fig_a)
print(f"   ✓ Figure3a_tmatrix.png / .pdf")


# =============================================================
# Panel (b): glass brain + legend —— 独立图片
# =============================================================
print("\n📐 (b) glass brain panel...")
fig_b = plt.figure(figsize=(12, 5), facecolor='white')
ax_b = fig_b.add_subplot(111)

glass_img = imread(str(glass_path))
ax_b.imshow(glass_img)
ax_b.axis('off')

ax_b.set_title('(b) Glass brain projection of significant subnetwork',
    fontsize=13, fontweight='bold', loc='left', x=0, y=1.08,
    color=COLOR_TEXT)
ax_b.text(0, 1.02,
    f'{len(edges_df)} edges, {len(sig_nodes)} nodes; FWE p = 0.027, FDR p = 0.012',
    transform=ax_b.transAxes, fontsize=10, style='italic',
    color=COLOR_TEXT)

legend_items = [(net, NETWORK_COLORS[net], network_counts.get(net, 0))
                for net in network_order if network_counts.get(net, 0) > 0]
legend_items.sort(key=lambda x: -x[2])

handles = [mpatches.Patch(facecolor=c, edgecolor='white', linewidth=0.5,
    label=f'{net} ({n})') for net, c, n in legend_items]
ax_b.legend(handles=handles, loc='lower center', frameon=True,
    framealpha=0.95, fontsize=9, edgecolor='lightgray',
    title='Network (n nodes)', title_fontsize=9.5,
    ncol=4, bbox_to_anchor=(0.5, -0.35))

fig_b.savefig(PANEL_DIR / "Figure3b_glassbrain.png", dpi=300,
    facecolor='white', bbox_inches='tight')
fig_b.savefig(PANEL_DIR / "Figure3b_glassbrain.pdf", dpi=300,
    facecolor='white', bbox_inches='tight')
plt.close(fig_b)
print(f"   ✓ Figure3b_glassbrain.png / .pdf")


# =============================================================
# Panel (c): Donut —— 独立图片
# =============================================================
print("\n📐 (c) donut...")
fig_c = plt.figure(figsize=(6, 5), facecolor='white')
ax_c = fig_c.add_subplot(111)

net_data = [(net, network_counts.get(net, 0)) for net in network_order
            if network_counts.get(net, 0) > 0]
net_names = [n for n, _ in net_data]
net_values = [v for _, v in net_data]
net_colors = [NETWORK_COLORS[n] for n in net_names]
total_nodes = sum(net_values)

wedges, _, autotexts = ax_c.pie(
    net_values,
    colors=net_colors,
    labels=None,
    autopct=lambda pct: f'{int(round(pct * total_nodes / 100))}' if pct > 4 else '',
    startangle=90,
    counterclock=False,
    wedgeprops=dict(width=0.42, edgecolor='white', linewidth=2.5),
    textprops=dict(fontsize=10, fontweight='bold', color='white'),
    pctdistance=0.79,
)

ax_c.text(0, 0.10, f'{total_nodes}', ha='center', va='center',
    fontsize=28, fontweight='bold', color=COLOR_TEXT)
ax_c.text(0, -0.18, 'nodes', ha='center', va='center',
    fontsize=12, color=COLOR_TEXT, style='italic')

ax_c.set_title('(c) Network composition',
    fontsize=13, fontweight='bold', loc='left', x=-0.15, y=1.08,
    color=COLOR_TEXT)

handles_c = [mpatches.Patch(facecolor=NETWORK_COLORS[net],
    edgecolor='white', linewidth=0.5,
    label=f'{net}: {network_counts.get(net, 0)}')
    for net in net_names]
ax_c.legend(handles=handles_c, loc='center left', bbox_to_anchor=(1.0, 0.5),
    frameon=False, fontsize=9.5)

fig_c.savefig(PANEL_DIR / "Figure3c_donut.png", dpi=300,
    facecolor='white', bbox_inches='tight')
fig_c.savefig(PANEL_DIR / "Figure3c_donut.pdf", dpi=300,
    facecolor='white', bbox_inches='tight')
plt.close(fig_c)
print(f"   ✓ Figure3c_donut.png / .pdf")


# =============================================================
# Panel (d): Top hubs —— 独立图片
# =============================================================
print("\n📐 (d) hubs...")
fig_d = plt.figure(figsize=(14, 7), facecolor='white')
ax_d = fig_d.add_subplot(111)

top_n = 20
sorted_hubs = sorted(node_degree.items(), key=lambda x: -x[1])[:top_n]

def clean_label(label_str):
    if 'Networks_' in label_str:
        parts = label_str.split('Networks_')[-1]
        tokens = parts.split('_')
        if len(tokens) >= 3:
            hemi = 'L' if tokens[0] == 'LH' else 'R'
            net = tokens[1]
            sub = '_'.join(tokens[2:])
            return f'{net} {sub} ({hemi})'
    if '-lh' in label_str or '-rh' in label_str:
        hemi = 'L' if '-lh' in label_str else 'R'
        clean = label_str.replace('-lh', '').replace('-rh', '')
        return f'{hemi}-{clean}'
    return label_str


def is_highlight_hub(label_str):
    label_lower = label_str.lower()
    keywords = ['cau', 'tha', 'nac', 'put', 'gp', 'hip', 'amy']
    return any(kw in label_lower for kw in keywords)


hub_info = []
for nid, deg in sorted_hubs:
    if nid in roi_meta_indexed.index:
        row = roi_meta_indexed.loc[nid]
        clean = clean_label(row['label'])
        is_high = is_highlight_hub(row['label'])
        hub_info.append({
            'id': nid,
            'label_clean': clean,
            'label_raw': row['label'],
            'network': row['network'],
            'degree': deg,
            'highlight': is_high,
        })

hub_info_plot = hub_info[::-1]

y_pos = np.arange(len(hub_info_plot))
colors_bar = [COLOR_HIGHLIGHT if h['highlight']
              else NETWORK_COLORS.get(h['network'], '#888888')
              for h in hub_info_plot]
degrees_bar = [h['degree'] for h in hub_info_plot]
labels_bar = [h['label_clean'] for h in hub_info_plot]

bars = ax_d.barh(y_pos, degrees_bar, color=colors_bar, alpha=0.88,
    edgecolor='white', linewidth=1.2)

for i, deg in enumerate(degrees_bar):
    ax_d.text(deg + 0.3, i, str(deg),
        va='center', fontsize=9, color=COLOR_TEXT, fontweight='bold')

ax_d.set_yticks(y_pos)
ax_d.set_yticklabels(labels_bar, fontsize=9.5)

for i, h in enumerate(hub_info_plot):
    if h['highlight']:
        ax_d.get_yticklabels()[i].set_fontweight('bold')
        ax_d.get_yticklabels()[i].set_color(COLOR_HIGHLIGHT)

ax_d.set_xlabel('Within-subnetwork degree', fontsize=11)
ax_d.set_title(f'(d) Top {top_n} hub nodes ranked by within-subnetwork degree',
    fontsize=13, fontweight='bold', loc='left', x=-0.03, y=1.03,
    color=COLOR_TEXT)
ax_d.spines['top'].set_visible(False)
ax_d.spines['right'].set_visible(False)
ax_d.tick_params(axis='x', labelsize=10, width=0.6)
ax_d.tick_params(axis='y', length=0)
ax_d.grid(axis='x', linestyle=':', linewidth=0.4, alpha=0.4)
ax_d.set_axisbelow(True)

hl_n = sum(1 for h in hub_info_plot if h['highlight'])
hub_legend = [
    mpatches.Patch(facecolor=COLOR_HIGHLIGHT, edgecolor='white', linewidth=0.5,
        label=f'Subcortical hub ({hl_n}/{top_n})'),
    mpatches.Patch(facecolor=COLOR_UP, edgecolor='white', linewidth=0.5,
        label='Default network'),
    mpatches.Patch(facecolor=NETWORK_COLORS['SalVentAttn'], edgecolor='white', linewidth=0.5,
        label='Salience/VentAttn'),
    mpatches.Patch(facecolor=NETWORK_COLORS['SomMot'], edgecolor='white', linewidth=0.5,
        label='Somatomotor'),
    mpatches.Patch(facecolor=NETWORK_COLORS['DorsAttn'], edgecolor='white', linewidth=0.5,
        label='DorsAttn'),
    mpatches.Patch(facecolor=NETWORK_COLORS['Cont'], edgecolor='white', linewidth=0.5,
        label='Control'),
]
ax_d.legend(handles=hub_legend, loc='lower right', frameon=True,
    framealpha=0.95, fontsize=9, edgecolor='lightgray')

fig_d.savefig(PANEL_DIR / "Figure3d_hubs.png", dpi=300,
    facecolor='white', bbox_inches='tight')
fig_d.savefig(PANEL_DIR / "Figure3d_hubs.pdf", dpi=300,
    facecolor='white', bbox_inches='tight')
plt.close(fig_d)
print(f"   ✓ Figure3d_hubs.png / .pdf")


# =============================================================
# 完成
# =============================================================
print(f"\n{'='*70}")
print(f"Figure 3 v4 完成 —— 四个 panel 已分别保存")
print(f"{'='*70}")
print(f"\n输出目录: {PANEL_DIR}")
print(f"  Figure3a_tmatrix.png    / .pdf   —— t-statistic matrix")
print(f"  Figure3b_glassbrain.png / .pdf   —— glass brain + network legend")
print(f"  Figure3c_donut.png      / .pdf   —— network composition donut")
print(f"  Figure3d_hubs.png       / .pdf   —— top 20 hub nodes")
print(f"\n中间产物 (在 {OUTPUT_DIR}):")
print(f"  glass_brain_4views.png  / .pdf   —— nilearn 4 视图原图")
print(f"\n可自行用软件 (AI / PPT / GIMP 等) 拼接四个 panel")
