# -*- coding: utf-8 -*-
"""Supplementary Figure S1 — Edge-wise ΔFC–improvement brain–behaviour map.
(a) distribution of edge-wise r vs empirical null (109 edges p<0.001, chance~101);
(b) strongest couplings on a glass brain;
(c) network-level DorsAttn<->SalVentAttn mean ΔFC vs UPDRS-III improvement.
All fonts black, Arial. Output 作图/Juspace/FigureS1_edgewise.{pdf,png}."""
import os, sys, numpy as np, pandas as pd
from scipy import stats
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from nilearn import plotting

WORK = Path('E:/Challenge_Dopa/Stage3_workdir'); os.chdir(WORK)
FC = WORK/'fc_analysis_450'/'fc_matrices'; n_rois = 450
iu = np.triu_indices(n_rois, k=1)
OUT = WORK/'作图'/'Juspace'; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family':'Arial','font.size':9.5,'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':0.7})

# ---- metadata (coords + networks) ----
meta = pd.read_csv(WORK/'fc_visualization'/'shared'/'roi_metadata_450.csv').sort_values('roi_id').reset_index(drop=True)
lab = list(meta['label'].values); net = list(meta['network'].values)
coords = meta[['mni_x','mni_y','mni_z']].values
net_arr = np.array(net)

# ---- clinical pairing (same as edgewise_450.py) ----
try:
    from qc_config import get_clean_master; master,_ = get_clean_master('lenient')
except Exception:
    master = pd.read_csv(WORK/'Clinical data'/'master_clinical_imaging.csv')
wide = pd.read_csv(WORK/'Clinical data'/'master_clinical_wide.csv')
po = master[(master.group=='PD')&(master.session=='OFF')].set_index('pair_id')
pn = master[(master.group=='PD')&(master.session=='ON')].set_index('pair_id')
pairs = [p for p in po.index if p in pn.index]
dfc=[]; y=[]
for p in pairs:
    fo = FC/f"{po.loc[p,'bids_id']}_fc.npy"; fn = FC/f"{pn.loc[p,'bids_id']}_fc.npy"
    yr = wide[wide.pair_id==p]['UPDRS_III_improvement_rate']
    if not(fo.exists() and fn.exists() and len(yr)): continue
    dfc.append((np.load(fo)-np.load(fn))[iu[0],iu[1]]); y.append(float(yr.iloc[0]))
dfc = np.array(dfc); y = np.array(y); n = len(y)
n_edges = dfc.shape[1]
sys.stdout.buffer.write(f"pairs: {n}  edges: {n_edges}\n".encode('utf-8'))

# ---- per-edge Pearson ----
yc = y - y.mean(); ys = np.sqrt((yc**2).sum())
Xc = dfc - dfc.mean(0); Xs = np.sqrt((Xc**2).sum(0)) + 1e-12
r = (Xc*yc[:,None]).sum(0)/(Xs*ys)
t = r*np.sqrt((n-2)/np.maximum(1-r**2,1e-12)); pvals = 2*(1-stats.t.cdf(np.abs(t),df=n-2))
n_sig = int((pvals<0.001).sum()); chance = n_edges*0.001
sys.stdout.buffer.write(f"edges p<0.001: {n_sig} (chance {chance:.0f})\n".encode('utf-8'))

# ---- empirical null via label permutation (fixed seed, no Math.random issue) ----
rng = np.random.default_rng(20260602)
NPERM = 200
null_r = np.empty((NPERM, n_edges), dtype=np.float32)
for k in range(NPERM):
    yp = rng.permutation(y); ypc = yp - yp.mean(); yps = np.sqrt((ypc**2).sum())
    null_r[k] = (Xc*ypc[:,None]).sum(0)/(Xs*yps)
null_flat = null_r.ravel()

# =================== FIGURE ===================
fig = plt.figure(figsize=(11.5, 8.2), facecolor='white')
gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.15], width_ratios=[1,1],
              hspace=0.34, wspace=0.26, left=0.085, right=0.975, top=0.93, bottom=0.085)
LBL = dict(fontsize=15, fontweight='bold', color='black', va='top', ha='right')

# ---- panel a: r distribution vs null ----
ax_a = fig.add_subplot(gs[0,0])
bins = np.linspace(-0.8, 0.8, 61)
ax_a.hist(null_flat, bins=bins, density=True, color='#CCCCCC', edgecolor='none',
          alpha=0.9, label='Empirical null', zorder=1)
ax_a.hist(r, bins=bins, density=True, histtype='step', color='#C0392B', linewidth=1.6,
          label='Observed', zorder=3)
# r threshold for p<0.001 (two-tailed)
tcrit = stats.t.ppf(1-0.0005, df=n-2); rcrit = tcrit/np.sqrt(n-2+tcrit**2)
for s_ in (-rcrit, rcrit):
    ax_a.axvline(s_, color='#2C3E50', ls='--', lw=0.9, zorder=2)
ax_a.set_xlabel('Edge-wise correlation $r$ (ΔFC vs improvement)', fontsize=9.5, color='black')
ax_a.set_ylabel('Density', fontsize=9.5, color='black')
ax_a.set_xlim(-0.8, 0.8)
ax_a.tick_params(colors='black', labelsize=8.5)
for s_ in ['top','right']: ax_a.spines[s_].set_visible(False)
ax_a.text(0.97, 0.96, f'{n_sig} edges $p<0.001$\n(chance ≈ {chance:.0f})',
          transform=ax_a.transAxes, ha='right', va='top', fontsize=8.5, color='black',
          bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#999999', lw=0.6))
ax_a.legend(loc='upper left', fontsize=8, frameon=False)
ax_a.text(-0.16, 1.06, 'a', transform=ax_a.transAxes, **LBL)

# ---- panel c: network-level DorsAttn<->SalVentAttn scatter ----
ax_c = fig.add_subplot(gs[0,1])
mask = (((net_arr[iu[0]]=='DorsAttn')&(net_arr[iu[1]]=='SalVentAttn')) |
        ((net_arr[iu[0]]=='SalVentAttn')&(net_arr[iu[1]]=='DorsAttn')))
mean_dfc = dfc[:,mask].mean(1)
rr, pp = stats.pearsonr(mean_dfc, y)
sys.stdout.buffer.write(f"DorsAttn<->SalVentAttn mean dFC vs improvement: r={rr:+.3f} p={pp:.3f}\n".encode('utf-8'))
ax_c.scatter(mean_dfc, y, s=42, c='#2C7FB8', edgecolor='black', linewidth=0.5, alpha=0.85, zorder=3)
b1, b0 = np.polyfit(mean_dfc, y, 1)
xs = np.linspace(mean_dfc.min(), mean_dfc.max(), 50)
ax_c.plot(xs, b1*xs+b0, color='#C0392B', lw=1.6, zorder=2)
# CI band
yhat = b1*mean_dfc+b0; resid = y-yhat; se = np.sqrt((resid**2).sum()/(n-2))
sx = np.sqrt(((mean_dfc-mean_dfc.mean())**2).sum())
ci = stats.t.ppf(0.975,n-2)*se*np.sqrt(1/n+(xs-mean_dfc.mean())**2/sx**2)
ax_c.fill_between(xs, b1*xs+b0-ci, b1*xs+b0+ci, color='#C0392B', alpha=0.12, zorder=1)
ax_c.set_xlabel('Mean ΔFC, dorsal↔ventral attention', fontsize=9.5, color='black')
ax_c.set_ylabel('UPDRS-III improvement rate', fontsize=9.5, color='black')
ax_c.tick_params(colors='black', labelsize=8.5)
for s_ in ['top','right']: ax_c.spines[s_].set_visible(False)
star = '*' if pp<0.05 else ''
ax_c.text(0.04, 0.96, f'$r$ = {rr:+.3f}{star}\n$p$ = {pp:.3f}', transform=ax_c.transAxes,
          ha='left', va='top', fontsize=9, color='black',
          bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#999999', lw=0.6))
ax_c.text(-0.16, 1.06, 'c', transform=ax_c.transAxes, **LBL)

# ---- panel b: glass brain of strongest edges ----
ax_b = fig.add_subplot(gs[1,:])
TOPN = 40
order = np.argsort(-np.abs(r))[:TOPN]
nodes = sorted(set(iu[0][order]).union(set(iu[1][order])))
idxmap = {nd:k for k,nd in enumerate(nodes)}
ncoords = coords[nodes]
adj = np.zeros((len(nodes), len(nodes)))
for e in order:
    a, bb = idxmap[iu[0][e]], idxmap[iu[1][e]]
    adj[a,bb] = adj[bb,a] = r[e]
emax = np.abs(r[order]).max()
plotting.plot_connectome(
    adj, ncoords, axes=ax_b, display_mode='lzry',
    edge_cmap='coolwarm', edge_vmin=-emax, edge_vmax=emax,
    node_size=22, node_color='black', edge_kwargs={'linewidth':1.5},
    colorbar=True, annotate=True)
ax_b.text(-0.01, 1.02, 'b', transform=ax_b.transAxes, **LBL)
ax_b.set_title(f'Strongest {TOPN} brain–behaviour edges  '
               '(red = positive, blue = negative correlation)',
               fontsize=10, color='black', pad=2)

fig.savefig(OUT/'FigureS1_edgewise.pdf', dpi=300, facecolor='white', bbox_inches='tight', pad_inches=0.1)
fig.savefig(OUT/'FigureS1_edgewise.png', dpi=200, facecolor='white', bbox_inches='tight', pad_inches=0.1)
plt.close(fig)
sys.stdout.buffer.write(b"saved FigureS1_edgewise\n")
