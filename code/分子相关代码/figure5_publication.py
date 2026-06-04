"""
Figure 5 (publication-ready, combined)
=======================================================================
将原 Figure 5 (a/b/c bar+scatter) 与 Figure 5b (PET 互相关矩阵) 合并为
一张统一的 Figure 5，panel a/b/c/d。修复内容：
  - 去除图内 "Figure 5 / 5b" 标题（caption 放正文）
  - 粗体 panel 字母 a/b/c/d 置于左上角（轴外）
  - 修复 mGluR5 / 右上角说明文字被截断的问题（充足留白）
  - 三个堆叠 panel 共用 x 轴，仅最底部保留 x 轴标签
  - 统一 Arial 字体、线宽、配色
  - 矩阵保留 JuSpace 椭圆风格（显著才画椭圆，数字常显）
输出: 作图/Juspace/Figure5_combined_v7.{pdf,png}
"""
import os, pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Ellipse
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from scipy import stats
from pathlib import Path

WORK = Path('E:/Challenge_Dopa/Stage3_workdir')
DATA = WORK / 'PET JUSPICE'
OUT  = WORK / '作图' / 'Juspace'

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 9,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'axes.linewidth': 0.6,
    'svg.fonttype': 'none',
})

PET_COLORS = {
    'D1':'#3CAEA3','D2':'#20639B','DAT':'#173F5F','FDOPA':'#5D9CEC',
    'VMAT2':'#F6D55C','NET':'#9B59B6','SERT':'#ED553B','5HT2a':'#E74C3C',
    'VAChT':'#27AE60','mGluR5':'#F39C12',
}
pet_names = ['D1','D2','DAT','FDOPA','VMAT2','NET','SERT','5HT2a','VAChT','mGluR5']

df   = pd.read_csv(DATA / 'per_subject_pet_correlations.csv')
t_df = pd.read_csv(DATA / 'juspace_style_t_tests.csv')
with open(DATA / 'pet_maps_parcellated.pkl', 'rb') as f:
    pet_maps = pickle.load(f)

contrasts = [
    {'name':'PD-OFF vs HC',
     'a':(df['group']=='PD')&(df['session']=='OFF'), 'b':(df['group']=='HC'), 'paired':False},
    {'name':'PD-ON vs HC',
     'a':(df['group']=='PD')&(df['session']=='ON'),  'b':(df['group']=='HC'), 'paired':False},
    {'name':'PD-ON vs OFF',
     'a':(df['group']=='PD')&(df['session']=='ON'),  'b':(df['group']=='PD')&(df['session']=='OFF'), 'paired':True},
]

# ---------------------------------------------------------------- layout
fig = plt.figure(figsize=(14, 10.2), facecolor='white')
outer = GridSpec(1, 2, width_ratios=[1.0, 1.12], wspace=0.16,
                 left=0.065, right=0.93, top=0.93, bottom=0.10, figure=fig)
left_gs = outer[0].subgridspec(3, 1, hspace=0.18)
axes_left = [fig.add_subplot(left_gs[i]) for i in range(3)]
ax_d = fig.add_subplot(outer[1])

letters = ['a', 'b', 'c']
np.random.seed(42)

def panel_letter(ax, lab, dx=-0.085, dy=1.04):
    ax.text(dx, dy, lab, transform=ax.transAxes, fontsize=16,
            fontweight='bold', va='bottom', ha='right')

# ---------------------------------------------------------------- a/b/c
x = np.arange(len(pet_names))
for i, c in enumerate(contrasts):
    ax = axes_left[i]
    a_data = df[c['a']].copy(); b_data = df[c['b']].copy()
    if c['paired']:
        common = sorted(set(a_data['pair_id'].dropna()) & set(b_data['pair_id'].dropna()))
        a_data = a_data[a_data['pair_id'].isin(common)].sort_values('pair_id')
        b_data = b_data[b_data['pair_id'].isin(common)].sort_values('pair_id')

    bars = []
    for pet in pet_names:
        az = a_data[f'z_{pet}'].values; bz = b_data[f'z_{pet}'].values
        if c['paired']:
            m = min(len(az), len(bz)); v = az[:m]-bz[:m]; v = v[~np.isnan(v)]
        else:
            v = az[~np.isnan(az)]
        bars.append({'pet':pet,'mean':v.mean(),'ci':1.96*v.std(ddof=1)/np.sqrt(len(v)),
                     'values':v,'color':PET_COLORS[pet]})

    amax = max(b['values'].max() for b in bars)
    amin = min(b['values'].min() for b in bars)
    rng  = amax - amin
    ystar = amax + rng*0.08

    for j, b in enumerate(bars):
        ax.bar(x[j], b['mean'], width=0.7, color=b['color'], alpha=0.85,
               edgecolor='black', linewidth=0.5, zorder=2)
        ax.errorbar(x[j], b['mean'], yerr=b['ci'], color='black',
                    capsize=3.5, linewidth=1, zorder=3)
        jit = np.random.normal(0, 0.07, size=len(b['values']))
        ax.scatter(x[j]+jit, b['values'], s=15, color=b['color'], alpha=0.6,
                   edgecolor='black', linewidth=0.3, zorder=5)
        # significance
        row = t_df[(t_df['contrast']==c['name'])&(t_df['pet_map']==b['pet'])]
        if len(row):
            pu, pb = row.iloc[0]['p'], row.iloc[0]['p_bonf']
            s = '***' if pb<0.001 else '**' if pb<0.01 else '*' if pb<0.05 else '†' if pu<0.05 else ''
            if s:
                ax.text(x[j], ystar, s, ha='center', va='bottom',
                        fontsize=13, fontweight='bold', zorder=10)

    ax.axhline(0, color='black', linewidth=0.5, alpha=0.5)
    ax.set_xticks(x)
    if i < 2:
        ax.set_xticklabels([])
    else:
        ax.set_xticklabels(pet_names, fontsize=9.5, rotation=30, ha='right')
    ylab = "Fisher's z difference\n(ON − OFF)" if c['paired'] else "Fisher's z\n(Spearman ρ)"
    ax.set_ylabel(ylab, fontsize=9.5)
    ax.set_title(c['name'], fontsize=11.5, fontweight='bold', loc='left', pad=6)
    ax.tick_params(labelsize=9, width=0.6)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.grid(axis='y', linestyle=':', linewidth=0.3, alpha=0.5); ax.set_axisbelow(True)
    ax.set_ylim(amin - rng*0.06, ystar + rng*0.10)
    panel_letter(ax, letters[i])

# CI note: only once, under panel c title area (top-right of panel a, non-clipping)
axes_left[0].text(0.99, 0.96, 'Error bars: 95% CI',
                  transform=axes_left[0].transAxes, ha='right', va='top',
                  fontsize=7.5, color='dimgray', style='italic')
# significance key under the left column
fig.text(0.065, 0.045,
    '† p < 0.05 (uncorrected)    * p < 0.05    ** p < 0.01    *** p < 0.001  (Bonferroni-corrected)',
    ha='left', fontsize=8.5, color='dimgray')

# ---------------------------------------------------------------- d : matrix
n = len(pet_names)
r_mat = np.full((n, n), np.nan); p_mat = np.ones((n, n))
np.random.seed(42)
for i, p1 in enumerate(pet_names):
    for j, p2 in enumerate(pet_names):
        if i >= j: continue
        v1, v2 = pet_maps[p1], pet_maps[p2]
        valid = ~(np.isnan(v1) | np.isnan(v2))
        if valid.sum() < 50: continue
        a, b = v1[valid], v2[valid]
        r,_ = stats.spearmanr(a, b); r_mat[i,j] = r
        perm = np.array([stats.spearmanr(a, np.random.permutation(b))[0] for _ in range(1000)])
        p_mat[i,j] = ((np.abs(perm) >= abs(r)).sum()+1)/1001

cmap = LinearSegmentedColormap.from_list('JuSpace_div',
    [(0,'#B2182B'),(0.25,'#EF8A62'),(0.5,'#F7F7F7'),(0.75,'#67A9CF'),(1,'#2166AC')])
norm = Normalize(-1, 1)

for i in range(n):
    for j in range(n):
        if i >= j: continue
        r = r_mat[i,j]
        if np.isnan(r): continue
        if p_mat[i,j] < 0.05:
            e = Ellipse((j,i), width=0.85, height=0.85*np.sqrt(1-r**2),
                        angle=45 if r>=0 else -45, facecolor=cmap(norm(r)),
                        edgecolor='none', alpha=0.9, zorder=2)
            ax_d.add_patch(e)
            tc = 'white' if abs(r) > 0.55 else 'black'; fw = 'bold'
        else:
            tc, fw = 'dimgray', 'normal'
        ax_d.text(j, i, f'{r:.2f}', ha='center', va='center',
                  fontsize=9.5, color=tc, fontweight=fw, zorder=4)

ax_d.set_xticks(range(1, n)); ax_d.set_xticklabels(pet_names[1:], rotation=45, ha='left', fontsize=10.5)
ax_d.set_yticks(range(0, n-1)); ax_d.set_yticklabels(pet_names[:-1], fontsize=10.5)
ax_d.xaxis.tick_top(); ax_d.xaxis.set_label_position('top')
ax_d.set_xlim(0.5, n-0.5); ax_d.set_ylim(n-1.5, -0.5)
ax_d.tick_params(length=0); ax_d.set_aspect('equal')
for s in ax_d.spines.values(): s.set_visible(False)
for k in range(n):
    if k <= n-2:
        xs = max(0.5, k+0.5)
        ax_d.plot([xs, n-0.5], [k-0.5, k-0.5], color='lightgray', lw=0.4, zorder=1)
        ax_d.plot([xs, n-0.5], [k+0.5, k+0.5], color='lightgray', lw=0.4, zorder=1)
    if k >= 1:
        ye = min(n-1.5, k-0.5)
        ax_d.plot([k-0.5, k-0.5], [-0.5, ye], color='lightgray', lw=0.4, zorder=1)
        ax_d.plot([k+0.5, k+0.5], [-0.5, ye], color='lightgray', lw=0.4, zorder=1)

# panel d letter
ax_d.text(-0.02, 1.10, 'd', transform=ax_d.transAxes, fontsize=16,
          fontweight='bold', va='bottom', ha='right')

# colorbar
sm = ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
cax = fig.add_axes([0.935, 0.40, 0.013, 0.33])
cb = fig.colorbar(sm, cax=cax)
cb.set_label('Spearman ρ', fontsize=9.5)
cb.ax.tick_params(labelsize=8, width=0.5); cb.outline.set_linewidth(0.5)
cb.set_ticks([-1,-0.5,0,0.5,1])
# matrix note
ax_d.text(0.5, -0.07,
    'Ellipses mark significant pairs (perm. p < 0.05); flatness scales with |ρ|; blue = positive, red = negative.',
    transform=ax_d.transAxes, ha='center', va='top', fontsize=8, color='dimgray', style='italic')

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / 'Figure5_combined_v7.pdf', dpi=300, facecolor='white', bbox_inches='tight')
fig.savefig(OUT / 'Figure5_combined_v7.png', dpi=300, facecolor='white', bbox_inches='tight')
plt.close(fig)
print('saved', OUT / 'Figure5_combined_v7.pdf')
