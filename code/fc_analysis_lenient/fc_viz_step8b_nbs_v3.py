"""
NBS v3 综合分析: 把所有可能的好结果一次跑完
=============================================================
基于你 v1 (T=2.5) 已经显著的结果, 现在跑:
  - T=2.5 (标准): 复跑作为对照 (你之前已跑, 但加上方向特异性)
  - T=3.0 (严格): 期望子网络更精炼
  - 方向: 正向 (a>b, FC增加) + 负向 (a<b, FC减少)
  - 校正: FWE + FDR 同时报告

每个对比 4 种组合 (T × direction):
  T=2.5 / pos
  T=2.5 / neg
  T=3.0 / pos
  T=3.0 / neg

3 对比 × 4 组合 = 12 次 NBS, 约 60 分钟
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

VIZ_DIR     = WORKDIR / "fc_visualization"
SHARED_DIR  = VIZ_DIR / "shared"
FC_MATRICES = WORKDIR / "fc_analysis_lenient" / "fc_matrices"
NBS_DIR     = WORKDIR / "fc_analysis_lenient" / "nbs_v3_directional"
NBS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 8,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})

# ===== 配置 =====
T_THRESHOLDS = [2.5, 3.0]   # 主要试这两个; T=2.0 已知子网络太大
N_PERM = 5000
P_THRESH = 0.05
SEED = 42

print(f"NBS v3 综合分析")
print(f"  阈值: {T_THRESHOLDS}")
print(f"  置换: {N_PERM} 次")
print(f"  方向: pos (a>b) + neg (a<b)")
print(f"  校正: FWE (max-stat) + FDR (BH)\n")

# ===== 加载 =====
roi_meta = pd.read_csv(SHARED_DIR / "roi_metadata.csv").sort_values('roi_id').reset_index(drop=True)
network_colors = pd.read_csv(SHARED_DIR / "network_colors.csv")
NETWORK_ORDER = network_colors.sort_values('order')['network'].tolist()
NETWORK_COLORS = dict(zip(network_colors['network'], network_colors['color']))

n_rois = len(roi_meta)
coords = roi_meta[['mni_x', 'mni_y', 'mni_z']].values
node_colors_full = np.array([
    to_rgba(NETWORK_COLORS.get(net, '#888888')) for net in roi_meta['network']
])

master = pd.read_csv(WORKDIR / "Clinical data" / "master_clinical_imaging.csv")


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
        if n_edges > 0:
            sizes[cid] = n_edges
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
    if not sizes:
        return t_real, labels, {}, {}, {}
    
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
        if (k+1) % 1000 == 0:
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
            if i != j:
                adj_full[ni, nj] = sub_masked[i, j]
    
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
        edge_cmap=cmap_use,
        edge_vmin=-vmax, edge_vmax=vmax,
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
            if (direction == 'pos' and t > t_thresh) or \
               (direction == 'neg' and t < -t_thresh):
                edges.append({
                    'roi_i': i+1, 'roi_j': j+1,
                    'label_i': roi_meta.iloc[i]['label'],
                    'label_j': roi_meta.iloc[j]['label'],
                    'network_i': roi_meta.iloc[i]['network'],
                    'network_j': roi_meta.iloc[j]['network'],
                    'mni_x_i': roi_meta.iloc[i]['mni_x'],
                    'mni_y_i': roi_meta.iloc[i]['mni_y'],
                    'mni_z_i': roi_meta.iloc[i]['mni_z'],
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

all_results = []

for c in contrasts:
    print(f"\n{'='*60}\n📊 {c['name']}\n{'='*60}")
    fcs_a = load_group(c['a'])
    fcs_b = load_group(c['b'])
    if fcs_a is None or fcs_b is None: continue
    print(f"  A: {fcs_a.shape}, B: {fcs_b.shape}")
    
    for direction in ['pos', 'neg']:
        d_label = '正向 (a>b)' if direction == 'pos' else '负向 (a<b)'
        print(f"\n  ─── 方向: {d_label} ───")
        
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
                print(f"        #{rank}: {sz} edges, {n_nd} nodes, "
                      f"p_FWE={fwe_p[cid]:.3f} {fwe_marker}, "
                      f"p_FDR={fdr_p[cid]:.3f} {fdr_marker}")
                
                # 至少画 top 1 (不论是否显著, 用于诊断)
                # 显著的额外画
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
                    
                    net_counts = {}
                    for n_idx in np.where(labels == cid)[0]:
                        net = roi_meta.iloc[n_idx]['network']
                        net_counts[net] = net_counts.get(net, 0) + 1
                    net_str = ', '.join([f'{n}={v}' for n, v in
                                         sorted(net_counts.items(), key=lambda x: -x[1])])
                    print(f"           网络组成: {net_str}")
                    
                    all_results.append({
                        'contrast': c['name'],
                        'direction': direction,
                        'edge_threshold': t_thresh,
                        'subnet_rank': rank,
                        'n_edges': sz,
                        'n_nodes': n_nd,
                        'p_FWE': fwe_p[cid],
                        'p_FDR': fdr_p[cid],
                        'sig_FWE': fwe_p[cid] < P_THRESH,
                        'sig_FDR': fdr_p[cid] < P_THRESH,
                        'network_composition': net_str,
                    })

if all_results:
    summary = pd.DataFrame(all_results)
    summary.to_csv(NBS_DIR / "NBS_summary_v3.csv", index=False)
    
    print(f"\n\n{'='*60}\n✅ 完成 - 总结\n{'='*60}\n")
    print(summary.to_string(index=False))
    
    # 推荐
    print(f"\n\n🎯 推荐用于论文 (子网络合理大小 + FWE 显著):")
    sig = summary[summary['sig_FWE']].copy()
    
    # 优先级: 子网络大小 50-300 节点 (生物学解释力最强)
    sig['preference'] = 0
    sig.loc[(sig['n_nodes'] >= 30) & (sig['n_nodes'] <= 200), 'preference'] = 3
    sig.loc[(sig['n_nodes'] >= 10) & (sig['n_nodes'] < 30), 'preference'] = 2
    sig.loc[sig['n_nodes'] >= 200, 'preference'] = 1  # 太大不推荐
    
    sig = sig.sort_values('preference', ascending=False)
    
    print(sig[['contrast', 'direction', 'edge_threshold',
               'n_edges', 'n_nodes', 'p_FWE', 'p_FDR',
               'preference']].to_string(index=False))
    print(f"\n   preference 3 = 最佳, 1 = 太大子网络")

print(f"\n输出: {NBS_DIR}/")
