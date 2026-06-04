"""
Day 1.4: 432 ROI 的 NBS 分析
=============================================================
对 3 个对比 × 2 方向 × 2 阈值 = 12 次 NBS

特别关注:
  - 显著子网络是否包含皮层下 ROI (401-432)
  - 网络组成是否包括 'Subcortex'
  - 子网络规模是否更精炼 (vs 之前 400 ROI 的 397 节点全脑)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from scipy import stats, sparse
from scipy.sparse.csgraph import connected_components
from statsmodels.stats.multitest import multipletests
from pathlib import Path
from nilearn import plotting

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

VIZ_DIR = WORKDIR / "fc_visualization"
SHARED_DIR = VIZ_DIR / "shared"
FC_MATRICES = WORKDIR / "fc_analysis_432" / "fc_matrices"   # 432 版本
NBS_DIR = WORKDIR / "fc_analysis_432" / "nbs_results"
NBS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 8,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})

T_THRESHOLDS = [2.5, 3.0]
N_PERM = 5000
P_THRESH = 0.05
SEED = 42

# ===== 加载 432 ROI 元数据 =====
print(f"📂 加载 432 ROI 元数据...")

# 皮层 400 ROI
roi_meta_400 = pd.read_csv(SHARED_DIR / "roi_metadata.csv").sort_values('roi_id').reset_index(drop=True)

# 皮层下 32 ROI
TIAN_LABELS_FILE = Path(r"E:/Challenge_Dopa/subcortex-master/Group-Parcellation/3T/Subcortex-Only/Tian_Subcortex_S2_3T_label.txt")
TIAN_FILE = Path(r"E:/Challenge_Dopa/subcortex-master/Group-Parcellation/3T/Subcortex-Only/Tian_Subcortex_S2_3T_2009cAsym.nii.gz")

import nibabel as nib
tian_img = nib.load(str(TIAN_FILE))
tian_data = tian_img.get_fdata().astype(int)
tian_affine = tian_img.affine

with open(TIAN_LABELS_FILE) as f:
    tian_labels = [l.strip() for l in f if l.strip() and not l.startswith('#')]


def parse_tian_label(label):
    """从 Tian 标签提取大区 + 子区 + 半球"""
    parts = label.split('-')
    if len(parts) < 2:
        return label, None
    
    region_map = {
        'aHIP': 'Hippocampus', 'pHIP': 'Hippocampus',
        'lAMY': 'Amygdala', 'mAMY': 'Amygdala',
        'THA': 'Thalamus',
        'PUT': 'Putamen', 'CAU': 'Caudate',
        'NAc': 'NAccumbens', 'GP': 'Pallidum',
    }
    
    region = None
    for prefix, std in region_map.items():
        if label.startswith(prefix):
            region = std
            break
    if region is None:
        region = 'Subcortex'
    
    hemi_token = parts[-1]
    hemi = 'L' if hemi_token == 'lh' else ('R' if hemi_token == 'rh' else 'Unknown')
    
    return region, hemi


# 计算每个 Tian ROI 的 MNI 中心
def compute_centroid(tian_data, affine, roi_id):
    voxels = np.argwhere(tian_data == roi_id)
    if len(voxels) == 0: return None
    centroid = voxels.mean(axis=0)
    homog = np.array([*centroid, 1])
    return (affine @ homog)[:3]


# 构建 432 ROI 元数据表
sub_rows = []
for i, label in enumerate(tian_labels):
    roi_id = i + 1
    region, hemi = parse_tian_label(label)
    centroid = compute_centroid(tian_data, tian_affine, roi_id)
    
    sub_rows.append({
        'roi_id': roi_id + 400,    # 401-432
        'label': label,
        'hemi': hemi,
        'network': 'Subcortex',
        'region': region,           # Hippocampus/Amygdala/...
        'mni_x': centroid[0] if centroid is not None else 0,
        'mni_y': centroid[1] if centroid is not None else 0,
        'mni_z': centroid[2] if centroid is not None else 0,
    })

# 合并 400 + 32 = 432
roi_meta_400_subset = roi_meta_400[['roi_id', 'label', 'hemi', 'network', 'mni_x', 'mni_y', 'mni_z']].copy()
roi_meta_400_subset['region'] = roi_meta_400_subset['network']  # 皮层 region = network

roi_meta_432 = pd.concat([
    roi_meta_400_subset,
    pd.DataFrame(sub_rows),
], ignore_index=True)

# 保存
roi_meta_432.to_csv(SHARED_DIR / "roi_metadata_432.csv", index=False)
print(f"   ✓ 432 ROI 元数据: {SHARED_DIR / 'roi_metadata_432.csv'}")
print(f"   皮层: {(roi_meta_432['network'] != 'Subcortex').sum()}")
print(f"   皮层下: {(roi_meta_432['network'] == 'Subcortex').sum()}")

# 配色: 皮层用 Yeo 7, 皮层下用一个统一颜色
network_colors = pd.read_csv(SHARED_DIR / "network_colors.csv")
NETWORK_COLORS = dict(zip(network_colors['network'], network_colors['color']))
NETWORK_COLORS['Subcortex'] = '#8B4513'   # 棕色, 醒目区分

n_rois = 432
coords = roi_meta_432[['mni_x', 'mni_y', 'mni_z']].values
node_colors_full = np.array([
    to_rgba(NETWORK_COLORS.get(net, '#888888'))
    for net in roi_meta_432['network']
])

master = pd.read_csv(WORKDIR / "Clinical data" / "master_clinical_imaging.csv")


# ===== NBS 函数 (与之前相同) =====
def load_group(rows):
    fcs = []
    for _, r in rows.iterrows():
        f = FC_MATRICES / f"{r['bids_id']}_fc.npy"
        if f.exists():
            fcs.append(np.load(f))
    return np.stack(fcs) if fcs else None


def edge_t(group_a, group_b, paired):
    iu = np.triu_indices(group_a.shape[1], k=1)
    a = group_a[:, iu[0], iu[1]]
    b = group_b[:, iu[0], iu[1]]
    if paired:
        n_min = min(a.shape[0], b.shape[0])
        diff = a[:n_min] - b[:n_min]
        t, _ = stats.ttest_1samp(diff, 0)
    else:
        t, _ = stats.ttest_ind(a, b)
    t_mat = np.zeros((n_rois, n_rois))
    t_mat[iu] = t
    return t_mat + t_mat.T


def find_components(adj):
    sparse_adj = sparse.csr_matrix(adj.astype(int))
    n_comp, labels = connected_components(sparse_adj, directed=False)
    sizes = {}
    for cid in range(n_comp):
        nodes = np.where(labels == cid)[0]
        if len(nodes) < 2: continue
        sub = adj[np.ix_(nodes, nodes)]
        n_edges = int(sub.sum() / 2)
        if n_edges > 0: sizes[cid] = n_edges
    return labels, sizes


def run_nbs(group_a, group_b, paired, t_thresh, direction, n_perm=N_PERM):
    np.random.seed(SEED)
    t_real = edge_t(group_a, group_b, paired)
    
    if direction == 'pos':
        adj = (t_real > t_thresh).astype(int)
    else:
        adj = (t_real < -t_thresh).astype(int)
    np.fill_diagonal(adj, 0)
    
    labels, sizes = find_components(adj)
    if not sizes: return t_real, labels, {}, {}, {}
    
    iu = np.triu_indices(n_rois, k=1)
    null_max = np.zeros(n_perm)
    null_all = []
    
    if paired:
        n_min = min(group_a.shape[0], group_b.shape[0])
        diff = group_a[:n_min] - group_b[:n_min]
        n_subj = n_min
    else:
        combined = np.concatenate([group_a, group_b], axis=0)
        n_a = group_a.shape[0]
    
    for k in range(n_perm):
        if (k + 1) % 1000 == 0:
            print(f"      ... {k+1}/{n_perm}")
        if paired:
            signs = np.random.choice([-1, 1], size=n_subj).reshape(-1, 1, 1)
            t_vec, _ = stats.ttest_1samp((diff * signs)[:, iu[0], iu[1]], 0)
        else:
            perm = np.random.permutation(combined.shape[0])
            t_vec, _ = stats.ttest_ind(
                combined[perm[:n_a]][:, iu[0], iu[1]],
                combined[perm[n_a:]][:, iu[0], iu[1]],
            )
        t_perm = np.zeros((n_rois, n_rois))
        t_perm[iu] = t_vec
        t_perm = t_perm + t_perm.T
        
        if direction == 'pos':
            adj_perm = (t_perm > t_thresh).astype(int)
        else:
            adj_perm = (t_perm < -t_thresh).astype(int)
        np.fill_diagonal(adj_perm, 0)
        _, sizes_perm = find_components(adj_perm)
        if sizes_perm:
            null_max[k] = max(sizes_perm.values())
            null_all.extend(sizes_perm.values())
        else:
            null_max[k] = 0
    
    null_all = np.array(null_all) if null_all else np.array([0])
    fwe_p = {cid: (null_max >= sz).mean() for cid, sz in sizes.items()}
    fdr_unc = {cid: (null_all >= sz).mean() for cid, sz in sizes.items()}
    
    cids = list(sizes.keys())
    p_unc_arr = np.array([fdr_unc[c] for c in cids])
    if len(p_unc_arr) > 1:
        _, p_fdr_arr, _, _ = multipletests(p_unc_arr, alpha=P_THRESH, method='fdr_bh')
    else:
        p_fdr_arr = p_unc_arr
    fdr_p = {c: p for c, p in zip(cids, p_fdr_arr)}
    
    return t_real, labels, sizes, fwe_p, fdr_p


def visualize(t_mat, labels, cid, ctr_name, sz, p_fwe, p_fdr,
              t_thresh, direction, output):
    nodes = np.where(labels == cid)[0]
    if len(nodes) < 2: return
    
    adj_full = np.zeros_like(t_mat)
    sub_t = t_mat[np.ix_(nodes, nodes)]
    if direction == 'pos':
        mask = sub_t > t_thresh
    else:
        mask = sub_t < -t_thresh
    np.fill_diagonal(mask, False)
    sub_masked = np.where(mask, sub_t, 0)
    for i, ni in enumerate(nodes):
        for j, nj in enumerate(nodes):
            if i != j: adj_full[ni, nj] = sub_masked[i, j]
    
    strength = np.abs(adj_full).sum(axis=1)
    involved = (strength > 0)
    if involved.sum() < 2: return
    
    coords_show = coords[involved]
    colors_show = node_colors_full[involved]
    strength_show = strength[involved]
    size_show = (12 + 70 * (strength_show / max(strength_show.max(), 1))).tolist()
    adj_show = adj_full[np.ix_(involved, involved)]
    
    nz = adj_show[adj_show != 0]
    vmax = np.percentile(np.abs(nz), 99) if len(nz) > 0 else 1
    
    direction_label = 'POSITIVE (FC↑)' if direction == 'pos' else 'NEGATIVE (FC↓)'
    title = (f'{direction_label}: {ctr_name}  |  T={t_thresh}, '
             f'{sz} edges, {involved.sum()} nodes  |  '
             f'p_FWE={p_fwe:.3f}, p_FDR={p_fdr:.3f}')
    
    fig = plt.figure(figsize=(15, 4.2))
    cmap_use = plt.cm.Reds if direction == 'pos' else plt.cm.Blues_r
    
    display = plotting.plot_connectome(
        adj_show, coords_show,
        node_color=colors_show, node_size=size_show,
        edge_cmap=cmap_use, edge_vmin=-vmax, edge_vmax=vmax,
        edge_threshold=None,
        edge_kwargs={'linewidth': 1.0, 'alpha': 0.85},
        node_kwargs={'edgecolors': 'black', 'linewidths': 0.4},
        display_mode='lzry', title=title, figure=fig, colorbar=True,
    )
    display.savefig(str(output), dpi=300)
    display.savefig(str(output).replace('.pdf', '.png'), dpi=300)
    display.close()


def export_edges(t_mat, labels, cid, t_thresh, direction, output_csv):
    nodes = np.where(labels == cid)[0]
    edges = []
    for i in nodes:
        for j in nodes:
            if i >= j: continue
            t = t_mat[i, j]
            if (direction == 'pos' and t > t_thresh) or (direction == 'neg' and t < -t_thresh):
                edges.append({
                    'roi_i': i + 1, 'roi_j': j + 1,
                    'label_i': roi_meta_432.iloc[i]['label'],
                    'label_j': roi_meta_432.iloc[j]['label'],
                    'network_i': roi_meta_432.iloc[i]['network'],
                    'network_j': roi_meta_432.iloc[j]['network'],
                    'type_i': 'cortex' if i < 400 else 'subcortex',
                    'type_j': 'cortex' if j < 400 else 'subcortex',
                    'mni_x_i': roi_meta_432.iloc[i]['mni_x'],
                    'mni_y_i': roi_meta_432.iloc[i]['mni_y'],
                    'mni_z_i': roi_meta_432.iloc[i]['mni_z'],
                    't_value': t,
                })
    df = pd.DataFrame(edges).sort_values('t_value', key=np.abs, ascending=False)
    df.to_csv(output_csv, index=False)
    return df


# ===== 主流程 =====
contrasts = [
    {'name': 'PDOFF_vs_PDON', 'paired': True,
     'a': master[(master['group']=='PD') & (master['session']=='OFF')].sort_values('pair_id'),
     'b': master[(master['group']=='PD') & (master['session']=='ON')].sort_values('pair_id')},
    {'name': 'PDOFF_vs_HC', 'paired': False,
     'a': master[(master['group']=='PD') & (master['session']=='OFF')],
     'b': master[master['group']=='HC']},
    {'name': 'PDON_vs_HC', 'paired': False,
     'a': master[(master['group']=='PD') & (master['session']=='ON')],
     'b': master[master['group']=='HC']},
]

print(f"\n{'='*70}\nDay 1.4: 432 ROI NBS\n{'='*70}")
print(f"配置: T={T_THRESHOLDS}, N_perm={N_PERM}, 双向\n")

all_results = []

for c in contrasts:
    print(f"\n{'='*70}\n📊 {c['name']}\n{'='*70}")
    fcs_a = load_group(c['a'])
    fcs_b = load_group(c['b'])
    if fcs_a is None or fcs_b is None: continue
    print(f"  A: {fcs_a.shape}, B: {fcs_b.shape}")
    
    for direction in ['pos', 'neg']:
        d_label = '正向 (a>b)' if direction == 'pos' else '负向 (a<b)'
        print(f"\n  ─── {d_label} ───")
        
        for t_thresh in T_THRESHOLDS:
            print(f"\n    边阈值 T={t_thresh}:")
            t_real, labels, sizes, fwe_p, fdr_p = run_nbs(
                fcs_a, fcs_b, paired=c['paired'],
                t_thresh=t_thresh, direction=direction,
            )
            
            if not sizes:
                print(f"      无候选边")
                continue
            
            sorted_comps = sorted(sizes.items(), key=lambda x: x[1], reverse=True)
            sig_fwe = sum(1 for cid, p in fwe_p.items() if p < P_THRESH)
            sig_fdr = sum(1 for cid, p in fdr_p.items() if p < P_THRESH)
            
            print(f"      候选: {len(sizes)}, FWE 显著: {sig_fwe}, FDR 显著: {sig_fdr}")
            
            for rank, (cid, sz) in enumerate(sorted_comps[:3], 1):
                n_nd = (labels == cid).sum()
                fwe_marker = '*FWE' if fwe_p[cid] < P_THRESH else ''
                fdr_marker = '*FDR' if fdr_p[cid] < P_THRESH else ''
                
                # 网络组成 (含皮层下统计!)
                net_counts = {}
                n_subcortex_in_subnet = 0
                for n_idx in np.where(labels == cid)[0]:
                    net = roi_meta_432.iloc[n_idx]['network']
                    net_counts[net] = net_counts.get(net, 0) + 1
                    if n_idx >= 400:
                        n_subcortex_in_subnet += 1
                net_str = ', '.join([f'{n}={v}' for n, v in
                                     sorted(net_counts.items(), key=lambda x: -x[1])])
                
                print(f"        #{rank}: {sz} edges, {n_nd} nodes "
                      f"({n_subcortex_in_subnet} subcortex), "
                      f"p_FWE={fwe_p[cid]:.3f} {fwe_marker}, "
                      f"p_FDR={fdr_p[cid]:.3f} {fdr_marker}")
                print(f"           网络组成: {net_str}")
                
                # 可视化 + 导出 (达到任一显著或 top 1)
                if rank == 1 or fwe_p[cid] < P_THRESH or fdr_p[cid] < P_THRESH:
                    sig_tag = []
                    if fwe_p[cid] < P_THRESH: sig_tag.append('FWE')
                    if fdr_p[cid] < P_THRESH: sig_tag.append('FDR')
                    if not sig_tag: sig_tag = ['top']
                    tag_str = '_'.join(sig_tag)
                    
                    out_pdf = NBS_DIR / f"NBS_{c['name']}_{direction}_T{t_thresh}_rank{rank}_{tag_str}.pdf"
                    visualize(t_real, labels, cid, c['name'], sz,
                              fwe_p[cid], fdr_p[cid], t_thresh, direction, out_pdf)
                    
                    out_csv = NBS_DIR / f"NBS_{c['name']}_{direction}_T{t_thresh}_rank{rank}_edges.csv"
                    export_edges(t_real, labels, cid, t_thresh, direction, out_csv)
                    
                    all_results.append({
                        'contrast': c['name'],
                        'direction': direction,
                        'edge_threshold': t_thresh,
                        'subnet_rank': rank,
                        'n_edges': sz,
                        'n_nodes': n_nd,
                        'n_subcortex_nodes': n_subcortex_in_subnet,
                        'p_FWE': fwe_p[cid],
                        'p_FDR': fdr_p[cid],
                        'sig_FWE': fwe_p[cid] < P_THRESH,
                        'sig_FDR': fdr_p[cid] < P_THRESH,
                        'network_composition': net_str,
                    })

if all_results:
    summary = pd.DataFrame(all_results)
    summary.to_csv(NBS_DIR / "NBS_summary_432.csv", index=False)
    
    print(f"\n\n{'='*70}\n✅ Day 1.4 完成 - 总结\n{'='*70}\n")
    print(summary.to_string(index=False))
    
    print(f"\n\n🎯 推荐 (FWE 显著 + 含皮层下节点 + 子网络合理大小):")
    sig = summary[summary['sig_FWE'] & (summary['n_subcortex_nodes'] > 0)].copy()
    if len(sig) > 0:
        sig = sig.sort_values('n_edges')
        print(sig[['contrast', 'direction', 'edge_threshold',
                   'n_edges', 'n_nodes', 'n_subcortex_nodes',
                   'p_FWE', 'p_FDR']].to_string(index=False))
    else:
        print(f"  (此条件下无结果, 看上方完整表)")

print(f"\n输出: {NBS_DIR}/")
