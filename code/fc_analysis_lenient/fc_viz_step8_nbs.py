"""
Network-Based Statistic (NBS) 分析 - Zalesky et al. 2010
=============================================================
对 FC 矩阵做 NBS 检验:
  1. 每条边做 t 检验 → 候选 mask (e.g. p < 0.005)
  2. 找候选边构成的连通子网络 (graph components)
  3. 5000 次置换 → 每次重复 1-2, 记录最大子网络大小
  4. 实际子网络大小 > 95% 置换零分布 → 显著

输出:
  - 每个对比的显著子网络 .csv (含每条边的 ROI 对、t 值)
  - 每个子网络的玻璃脑可视化
  - p_FWE 值 + 子网络大小报告
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from scipy import stats, sparse
from scipy.sparse.csgraph import connected_components
from pathlib import Path
from nilearn import plotting

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

VIZ_DIR     = WORKDIR / "fc_visualization"
SHARED_DIR  = VIZ_DIR / "shared"
FC_MATRICES = WORKDIR / "fc_analysis_lenient" / "fc_matrices"
NBS_DIR     = WORKDIR / "fc_analysis_lenient" / "nbs_results"
NBS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 8,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

# ===== 配置参数 =====
N_PERM = 5000           # 置换次数
T_THRESH = 2.5          # 边水平 t 阈值 (相当于双尾 p<0.01-0.005)
P_FWE_THRESH = 0.05     # 子网络 FWE 阈值
RANDOM_SEED = 42

# ===== 加载元数据 =====
roi_meta = pd.read_csv(SHARED_DIR / "roi_metadata.csv").sort_values('roi_id').reset_index(drop=True)
network_colors = pd.read_csv(SHARED_DIR / "network_colors.csv")
NETWORK_ORDER = network_colors.sort_values('order')['network'].tolist()
NETWORK_COLORS = dict(zip(network_colors['network'], network_colors['color']))

n_rois = len(roi_meta)
coords = roi_meta[['mni_x', 'mni_y', 'mni_z']].values
node_colors_full = np.array([
    to_rgba(NETWORK_COLORS.get(net, '#888888'))
    for net in roi_meta['network']
])

# 临床数据
master = pd.read_csv(WORKDIR / "Clinical data" / "master_clinical_imaging.csv")

print(f"✓ 加载 {n_rois} 个 ROI 元数据")
print(f"配置:")
print(f"  N permutations = {N_PERM}")
print(f"  Edge threshold t = {T_THRESH}")
print(f"  FWE threshold = {P_FWE_THRESH}")


def load_group_fcs(rows):
    fcs, ids = [], []
    for _, r in rows.iterrows():
        f = FC_MATRICES / f"{r['bids_id']}_fc.npy"
        if f.exists():
            fcs.append(np.load(f))
            ids.append(r['bids_id'])
    return np.stack(fcs) if fcs else None, ids


def edge_tstats(group_a, group_b, paired=False):
    """逐边 t 检验。返回上三角 t 矩阵 (n × n, 对称)"""
    n = group_a.shape[1]  # n_rois
    
    # 把每个被试的 FC 矩阵 reshape 为向量 (上三角)
    iu = np.triu_indices(n, k=1)
    
    # group_a/b: (n_subj, n, n)
    a_flat = group_a[:, iu[0], iu[1]]  # (n_subj_a, n_edges)
    b_flat = group_b[:, iu[0], iu[1]]
    
    if paired:
        n_min = min(a_flat.shape[0], b_flat.shape[0])
        diff = a_flat[:n_min] - b_flat[:n_min]
        t_vec, _ = stats.ttest_1samp(diff, 0)
    else:
        t_vec, _ = stats.ttest_ind(a_flat, b_flat)
    
    # 转回 n×n 对称矩阵
    t_mat = np.zeros((n, n))
    t_mat[iu] = t_vec
    t_mat = t_mat + t_mat.T
    return t_mat


def find_components(adj_thresh):
    """从二值邻接矩阵找连通分量
    返回: (n_comp, sizes_dict, labels)
       sizes_dict: {comp_id: edge_count}
    """
    # 用稀疏图找连通分量
    n = adj_thresh.shape[0]
    sparse_adj = sparse.csr_matrix(adj_thresh.astype(int))
    n_comp, labels = connected_components(sparse_adj, directed=False)
    
    # 计算每个分量的边数 (而非节点数, NBS 用边数)
    sizes = {}
    iu = np.triu_indices(n, k=1)
    for comp_id in range(n_comp):
        # 该分量的节点
        nodes = np.where(labels == comp_id)[0]
        if len(nodes) < 2:
            continue
        # 该分量内的边
        sub_adj = adj_thresh[np.ix_(nodes, nodes)]
        n_edges = int(sub_adj.sum() / 2)  # 对称矩阵, 除2
        if n_edges > 0:
            sizes[comp_id] = n_edges
    
    return labels, sizes


def nbs_test(group_a, group_b, paired=False, t_thresh=T_THRESH,
             n_perm=N_PERM, direction='both', seed=RANDOM_SEED):
    """
    NBS 主函数
    
    direction: 'pos' (group_a > group_b), 'neg' (反向), 'both'
    
    返回:
      t_mat: 实际 t 值矩阵
      labels: 每个 ROI 在哪个分量 (实际数据)
      comp_sizes: dict {comp_id: edge_count}
      comp_pvalues: dict {comp_id: p_FWE}
    """
    np.random.seed(seed)
    
    # ===== 1. 实际 t 矩阵 =====
    print(f"\n  [1/4] 计算实际 t 值矩阵...")
    t_real = edge_tstats(group_a, group_b, paired=paired)
    
    # ===== 2. 阈值化 + 找分量 =====
    print(f"  [2/4] 边水平阈值 t > {t_thresh}, 找连通分量...")
    
    if direction == 'pos':
        adj = (t_real > t_thresh).astype(int)
    elif direction == 'neg':
        adj = (t_real < -t_thresh).astype(int)
    else:  # both
        adj = (np.abs(t_real) > t_thresh).astype(int)
    np.fill_diagonal(adj, 0)
    
    labels_real, sizes_real = find_components(adj)
    
    if not sizes_real:
        print(f"  ⚠ 没有候选边超过阈值, 无法做 NBS")
        return t_real, labels_real, {}, {}
    
    print(f"     找到 {len(sizes_real)} 个候选子网络")
    print(f"     最大子网络: {max(sizes_real.values())} 条边")
    
    # ===== 3. 置换分布: 每次置换记录最大子网络大小 =====
    print(f"  [3/4] 进行 {n_perm} 次置换...")
    null_max_sizes = np.zeros(n_perm)
    
    if paired:
        # 配对: 随机翻转每对的符号
        n_min = min(group_a.shape[0], group_b.shape[0])
        diff = group_a[:n_min] - group_b[:n_min]
        n_subj = n_min
    else:
        combined = np.concatenate([group_a, group_b], axis=0)
        n_a = group_a.shape[0]
    
    # 上三角索引
    iu = np.triu_indices(n_rois, k=1)
    n_edges = len(iu[0])
    
    for k in range(n_perm):
        if (k + 1) % 500 == 0:
            print(f"     ... {k+1}/{n_perm}")
        
        # 置换 t 矩阵
        if paired:
            signs = np.random.choice([-1, 1], size=n_subj).reshape(-1, 1, 1)
            diff_perm = diff * signs
            t_vec, _ = stats.ttest_1samp(diff_perm[:, iu[0], iu[1]], 0)
        else:
            perm = np.random.permutation(combined.shape[0])
            a_perm = combined[perm[:n_a]]
            b_perm = combined[perm[n_a:]]
            t_vec, _ = stats.ttest_ind(
                a_perm[:, iu[0], iu[1]],
                b_perm[:, iu[0], iu[1]],
            )
        
        # 重组 n × n 矩阵
        t_perm = np.zeros((n_rois, n_rois))
        t_perm[iu] = t_vec
        t_perm = t_perm + t_perm.T
        
        # 阈值化 + 找分量
        if direction == 'pos':
            adj_perm = (t_perm > t_thresh).astype(int)
        elif direction == 'neg':
            adj_perm = (t_perm < -t_thresh).astype(int)
        else:
            adj_perm = (np.abs(t_perm) > t_thresh).astype(int)
        np.fill_diagonal(adj_perm, 0)
        
        _, sizes_perm = find_components(adj_perm)
        null_max_sizes[k] = max(sizes_perm.values()) if sizes_perm else 0
    
    # ===== 4. 计算每个实际子网络的 p_FWE =====
    print(f"  [4/4] 计算 FWE 校正 p 值...")
    comp_pvalues = {}
    for comp_id, comp_size in sizes_real.items():
        # FWE p = P(零分布最大 >= 实际大小)
        p_fwe = (null_max_sizes >= comp_size).mean()
        comp_pvalues[comp_id] = p_fwe
    
    return t_real, labels_real, sizes_real, comp_pvalues


def visualize_subnetwork(t_mat, labels, comp_id, contrast_name, comp_size, p_fwe, output_pdf):
    """画显著子网络的玻璃脑"""
    # 提取该子网络的节点
    nodes = np.where(labels == comp_id)[0]
    if len(nodes) < 2:
        return
    
    # 子图邻接矩阵
    adj_sub = np.zeros_like(t_mat)
    sub_t = t_mat[np.ix_(nodes, nodes)]
    
    # 只保留通过阈值的边
    mask = np.abs(sub_t) > T_THRESH
    np.fill_diagonal(mask, False)
    
    # 把 t 值嵌回完整矩阵
    sub_t_masked = np.where(mask, sub_t, 0)
    for i, ni in enumerate(nodes):
        for j, nj in enumerate(nodes):
            if i != j:
                adj_sub[ni, nj] = sub_t_masked[i, j]
    
    # 节点强度
    strength = np.abs(adj_sub).sum(axis=1)
    
    # 只显示参与的节点
    involved = (strength > 0)
    coords_show = coords[involved]
    colors_show = node_colors_full[involved]
    strength_show = strength[involved]
    
    if strength_show.max() > 0:
        size_show = 12 + 70 * (strength_show / strength_show.max())
    else:
        size_show = np.ones(involved.sum()) * 15
    
    adj_show = adj_sub[np.ix_(involved, involved)]
    
    nz = adj_show[adj_show != 0]
    vmax = np.percentile(np.abs(nz), 99) if len(nz) > 0 else 1
    
    fig = plt.figure(figsize=(15, 4.2))
    title = (f'NBS subnetwork: {contrast_name}  |  '
             f'{comp_size} edges, {involved.sum()} nodes  |  '
             f'p_FWE = {p_fwe:.3f}')
    
    display = plotting.plot_connectome(
        adj_show, coords_show,
        node_color=colors_show,
        node_size=size_show.tolist(),
        edge_cmap=plt.cm.RdBu_r,
        edge_vmin=-vmax, edge_vmax=vmax,
        edge_threshold=None,
        edge_kwargs={'linewidth': 1.0, 'alpha': 0.85},
        node_kwargs={'edgecolors': 'black', 'linewidths': 0.4},
        display_mode='lzry',
        title=title,
        figure=fig,
        colorbar=True,
    )
    display.savefig(str(output_pdf), dpi=300)
    display.savefig(str(output_pdf).replace('.pdf', '.png'), dpi=300)
    display.close()


def export_subnetwork_edges(t_mat, labels, comp_id, output_csv):
    """导出该子网络的所有边到 CSV (论文 supp)"""
    nodes = np.where(labels == comp_id)[0]
    edges = []
    
    for i in nodes:
        for j in nodes:
            if i >= j:
                continue
            t = t_mat[i, j]
            if abs(t) > T_THRESH:
                edges.append({
                    'roi_i': i + 1,
                    'roi_j': j + 1,
                    'label_i': roi_meta.iloc[i]['label'],
                    'label_j': roi_meta.iloc[j]['label'],
                    'network_i': roi_meta.iloc[i]['network'],
                    'network_j': roi_meta.iloc[j]['network'],
                    'mni_x_i': roi_meta.iloc[i]['mni_x'],
                    'mni_y_i': roi_meta.iloc[i]['mni_y'],
                    'mni_z_i': roi_meta.iloc[i]['mni_z'],
                    'mni_x_j': roi_meta.iloc[j]['mni_x'],
                    'mni_y_j': roi_meta.iloc[j]['mni_y'],
                    'mni_z_j': roi_meta.iloc[j]['mni_z'],
                    't_value': t,
                })
    
    df = pd.DataFrame(edges).sort_values('t_value', key=np.abs, ascending=False)
    df.to_csv(output_csv, index=False)
    return df


# ===== 主流程 =====
contrasts = [
    {
        'name': 'PDOFF_vs_PDON', 'paired': True,
        'a': master[(master['group']=='PD') & (master['session']=='OFF')].sort_values('pair_id'),
        'b': master[(master['group']=='PD') & (master['session']=='ON')].sort_values('pair_id'),
    },
    {
        'name': 'PDOFF_vs_HC', 'paired': False,
        'a': master[(master['group']=='PD') & (master['session']=='OFF')],
        'b': master[master['group']=='HC'],
    },
    {
        'name': 'PDON_vs_HC', 'paired': False,
        'a': master[(master['group']=='PD') & (master['session']=='ON')],
        'b': master[master['group']=='HC'],
    },
]

print(f"\n{'='*60}")
print("NBS 分析 (Network-Based Statistic)")
print(f"{'='*60}\n")

all_results = []

for c in contrasts:
    print(f"📊 {c['name']}")
    
    fcs_a, ids_a = load_group_fcs(c['a'])
    fcs_b, ids_b = load_group_fcs(c['b'])
    
    if fcs_a is None or fcs_b is None:
        print(f"  ⚠ 数据缺失，跳过")
        continue
    print(f"  Group A: {fcs_a.shape}, Group B: {fcs_b.shape}")
    
    # 运行 NBS (双向, 即 |t| > thresh)
    t_real, labels, sizes, pvalues = nbs_test(
        fcs_a, fcs_b, paired=c['paired'],
        t_thresh=T_THRESH, n_perm=N_PERM,
        direction='both',
    )
    
    # 报告显著子网络
    sig_comps = {cid: p for cid, p in pvalues.items() if p < P_FWE_THRESH}
    
    print(f"\n  结果:")
    print(f"     总候选子网络: {len(sizes)}")
    print(f"     显著子网络 (p_FWE<{P_FWE_THRESH}): {len(sig_comps)}")
    
    if sig_comps:
        print(f"     按大小排序:")
        sorted_comps = sorted(sig_comps.items(),
                              key=lambda x: sizes[x[0]], reverse=True)
        for rank, (cid, p) in enumerate(sorted_comps, 1):
            n_edges = sizes[cid]
            n_nodes = (labels == cid).sum()
            print(f"       #{rank}: {n_edges} edges, {n_nodes} nodes, p_FWE = {p:.4f}")
            
            # 可视化每个显著子网络
            output_pdf = NBS_DIR / f"NBS_{c['name']}_subnet{rank}.pdf"
            visualize_subnetwork(
                t_real, labels, cid, c['name'],
                n_edges, p, output_pdf,
            )
            
            # 导出该子网络的边表
            output_csv = NBS_DIR / f"NBS_{c['name']}_subnet{rank}_edges.csv"
            edges_df = export_subnetwork_edges(t_real, labels, cid, output_csv)
            
            # 显示该子网络的网络组成
            net_counts = {}
            for n in np.where(labels == cid)[0]:
                net = roi_meta.iloc[n]['network']
                net_counts[net] = net_counts.get(net, 0) + 1
            net_str = ', '.join([f'{n}={v}' for n, v in
                                 sorted(net_counts.items(),
                                        key=lambda x: -x[1])])
            print(f"          网络组成: {net_str}")
            
            all_results.append({
                'contrast': c['name'],
                'subnet_rank': rank,
                'n_edges': n_edges,
                'n_nodes': n_nodes,
                'p_FWE': p,
                'network_composition': net_str,
            })
    else:
        print(f"     ⚠ 未发现 FWE 显著的子网络")
        if sizes:
            largest = max(sizes.items(), key=lambda x: x[1])
            largest_p = pvalues[largest[0]]
            print(f"     最大子网络: {largest[1]} edges, p_FWE = {largest_p:.4f}")
    
    print()

# 保存总结表
if all_results:
    summary_df = pd.DataFrame(all_results)
    summary_df.to_csv(NBS_DIR / "NBS_summary.csv", index=False)
    print(f"\n✓ 总结: {NBS_DIR}/NBS_summary.csv")
    print("\n📋 显著子网络总览:")
    print(summary_df.to_string(index=False))
else:
    print("\n⚠ 没有 FWE 显著的子网络")
    print("\n建议:")
    print("  1. 降低边水平 t 阈值 (T_THRESH=2.0 或 2.3)")
    print("  2. 检查实际效应是否存在 (回看 panel B)")
    print("  3. 可能需要更大样本量")

print(f"\n{'='*60}")
print(f"✅ NBS 全部完成")
print(f"输出: {NBS_DIR}/")
print(f"{'='*60}")
