"""
Supplementary Figure — Subcortical JuSpace (Tian S3, 50 ROI)
=====================================================================
与 Figure 5 a/b/c 同风格 (bar + scatter + 95%CI + 显著性符号)。
三个 panel: (a) PD-OFF vs HC, (b) PD-ON vs HC, (c) PD-ON vs OFF。
数据: subcortical_per_subject_S3_uniform.csv + subcortical_juspace_S3_uniform_ttests.csv
输出: 作图/Juspace/FigureS_subcortical_juspace.{pdf,png}
"""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from pathlib import Path

WORK = Path('E:/Challenge_Dopa/Stage3_workdir')
DATA = WORK/'PET JUSPICE'; OUT = WORK/'作图'/'Juspace'

plt.rcParams.update({'font.family':'Arial','font.size':9,'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':0.6})

PET_COLORS = {'D1':'#3CAEA3','D2':'#20639B','DAT':'#173F5F','FDOPA':'#5D9CEC','VMAT2':'#F6D55C',
              'NET':'#9B59B6','SERT':'#ED553B','5HT2a':'#E74C3C','VAChT':'#27AE60','mGluR5':'#F39C12'}
pet_names = ['D1','D2','DAT','FDOPA','VMAT2','NET','SERT','5HT2a','VAChT','mGluR5']

df = pd.read_csv(DATA/'subcortical_per_subject_S3_uniform.csv')
t_df = pd.read_csv(DATA/'subcortical_juspace_S3_uniform_ttests.csv')

contrasts = [
    {'name':'PD-OFF vs HC','a':(df.group=='PD')&(df.session=='OFF'),'b':(df.group=='HC'),'paired':False},
    {'name':'PD-ON vs HC','a':(df.group=='PD')&(df.session=='ON'),'b':(df.group=='HC'),'paired':False},
    {'name':'PD-ON vs OFF','a':(df.group=='PD')&(df.session=='ON'),'b':(df.group=='PD')&(df.session=='OFF'),'paired':True},
]

fig = plt.figure(figsize=(7.2, 9.6), facecolor='white')
gs = GridSpec(3, 1, hspace=0.20, left=0.13, right=0.97, top=0.95, bottom=0.10, figure=fig)
letters = ['a','b','c']; x = np.arange(len(pet_names)); np.random.seed(42)

for i, c in enumerate(contrasts):
    ax = fig.add_subplot(gs[i])
    a_data = df[c['a']].copy(); b_data = df[c['b']].copy()
    if c['paired']:
        common = sorted(set(a_data.pair_id.dropna()) & set(b_data.pair_id.dropna()))
        a_data = a_data[a_data.pair_id.isin(common)].sort_values('pair_id')
        b_data = b_data[b_data.pair_id.isin(common)].sort_values('pair_id')
    bars = []
    for pet in pet_names:
        az = a_data[f'z_{pet}'].values; bz = b_data[f'z_{pet}'].values
        if c['paired']:
            m = min(len(az), len(bz)); v = az[:m]-bz[:m]; v = v[~np.isnan(v)]
        else:
            v = az[~np.isnan(az)]
        bars.append({'pet':pet,'mean':v.mean(),'ci':1.96*v.std(ddof=1)/np.sqrt(len(v)),
                     'values':v,'color':PET_COLORS[pet]})
    amax = max(b['values'].max() for b in bars); amin = min(b['values'].min() for b in bars)
    rng = amax - amin; ystar = amax + rng*0.08
    for j, b in enumerate(bars):
        ax.bar(x[j], b['mean'], width=0.7, color=b['color'], alpha=0.85, edgecolor='black', linewidth=0.5, zorder=2)
        ax.errorbar(x[j], b['mean'], yerr=b['ci'], color='black', capsize=3.5, linewidth=1, zorder=3)
        jit = np.random.normal(0, 0.07, size=len(b['values']))
        ax.scatter(x[j]+jit, b['values'], s=15, color=b['color'], alpha=0.6, edgecolor='black', linewidth=0.3, zorder=5)
        row = t_df[(t_df.contrast==c['name'])&(t_df.pet==b['pet'])]
        if len(row):
            pu, pb = row.iloc[0]['p'], row.iloc[0]['p_bonf']
            s = '**' if pb<0.01 else '*' if pb<0.05 else '†' if pu<0.05 else ''
            if s: ax.text(x[j], ystar, s, ha='center', va='bottom', fontsize=13, fontweight='bold', zorder=10)
    ax.axhline(0, color='black', linewidth=0.5, alpha=0.5)
    ax.set_xticks(x)
    if i < 2: ax.set_xticklabels([])
    else: ax.set_xticklabels(pet_names, fontsize=9.5, rotation=30, ha='right')
    ax.set_ylabel("Fisher's z difference\n(ON − OFF)" if c['paired'] else "Fisher's z\n(Spearman ρ)", fontsize=9.5)
    ax.set_title(c['name'], fontsize=11.5, fontweight='bold', loc='left', pad=6)
    ax.tick_params(labelsize=9, width=0.6)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.grid(axis='y', linestyle=':', linewidth=0.3, alpha=0.5); ax.set_axisbelow(True)
    ax.set_ylim(amin - rng*0.06, ystar + rng*0.10)
    ax.text(-0.135, 1.04, letters[i], transform=ax.transAxes, fontsize=16, fontweight='bold', va='bottom', ha='right')

fig.add_subplot(gs[0]).axis('off') if False else None
fig.axes[0].text(0.99, 0.96, 'Error bars: 95% CI', transform=fig.axes[0].transAxes, ha='right', va='top',
                 fontsize=7.5, color='dimgray', style='italic')
fig.text(0.13, 0.045,
    '† p < 0.05 (uncorrected)    * p < 0.05    ** p < 0.01  (Bonferroni-corrected)',
    ha='left', fontsize=8.5, color='dimgray')
fig.text(0.55, 0.975, 'Subcortical molecular alignment (Tian S3, 50 ROI)',
         ha='center', fontsize=10.5, fontweight='bold', color='black')

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT/'FigureS_subcortical_juspace.pdf', dpi=300, facecolor='white', bbox_inches='tight')
fig.savefig(OUT/'FigureS_subcortical_juspace.png', dpi=300, facecolor='white', bbox_inches='tight')
print('saved', OUT/'FigureS_subcortical_juspace.pdf')
