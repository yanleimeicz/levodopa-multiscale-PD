"""Figure (PALM ALFF/ReHo) redrawn — clean layout, Arial, non-overlapping titles.
4 panels (lateral+medial views), thresholded at TFCE-FWE p<0.05; shared t colorbar."""
import os, numpy as np, nibabel as nib
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, LinearSegmentedColormap
from nilearn import plotting, surface
WORK=Path('E:/Challenge_Dopa/Stage3_workdir'); os.chdir(WORK)
OUT=WORK/'作图'/'Juspace'; SD=WORK/'surfaces'
plt.rcParams.update({'font.family':'Arial','font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
G=WORK/'group_stats_lenient'; S=WORK/'symptom_correlation_lenient'
PANELS=[
 ('a','PD-OFF > HC · ALFF','Trait-like right PFC','R',G/'PDOFF_vs_HC_alff/palm_alff_R_tfce_tstat_fwep.gii',G/'PDOFF_vs_HC_alff/palm_alff_R_dpv_tstat.gii'),
 ('b','PD-ON > HC · ALFF','Persists under levodopa','R',G/'PDON_vs_HC_alff/palm_alff_R_tfce_tstat_fwep.gii',G/'PDON_vs_HC_alff/palm_alff_R_dpv_tstat.gii'),
 ('c','Rigidity vs. baseline ALFF','Symptom-specific predictor','R',S/'rigidity_alff/palm_rigidity_alff_R_tfce_tstat_fwep.gii',S/'rigidity_alff/palm_rigidity_alff_R_dpv_tstat.gii'),
 ('d','PD-ON > HC · ReHo','Left-lateralized','L',G/'PDON_vs_HC_reho/palm_reho_L_tfce_tstat_fwep.gii',G/'PDON_vs_HC_reho/palm_reho_L_dpv_tstat.gii'),
]
CMAP=LinearSegmentedColormap.from_list('warm',['#FFF4B3','#FDBB44','#F0651E','#C0152B','#7F0000'])
VMIN,VMAX=2.0,5.6
meshR=surface.load_surf_mesh(str(SD/'fsLR_R_midthickness_32k.surf.gii'))
meshL=surface.load_surf_mesh(str(SD/'fsLR_L_midthickness_32k.surf.gii'))

def load_t(fwep,t):
    fw=nib.load(str(fwep)).darrays[0].data; tt=nib.load(str(t)).darrays[0].data.copy()
    tt[fw<=1.30103]=0  # keep only TFCE-FWE p<0.05
    return tt

fig=plt.figure(figsize=(11,8.4),facecolor='white')
# 2 rows x 2 panels; each panel = lateral+medial (2 3d axes). grid 2x4.
positions={0:(0.04,0.55),1:(0.52,0.55),2:(0.04,0.07),3:(0.52,0.07)}  # (x0,y0) of each panel block
pw,ph=0.44,0.34
for k,(lab,title,sub,hemi,fwep,tp) in enumerate(PANELS):
    tdata=load_t(fwep,tp); mesh=meshR if hemi=='R' else meshL
    x0,y0=positions[k]
    for vi,view in enumerate(['lateral','medial']):
        ax=fig.add_axes([x0+vi*pw/2, y0, pw/2, ph], projection='3d')
        plotting.plot_surf_stat_map(mesh,tdata,hemi=('right' if hemi=='R' else 'left'),view=view,
            cmap=CMAP,threshold=0.01,vmax=VMAX,colorbar=False,axes=ax)
        ax.set_title({'lateral':'Lateral','medial':'Medial'}[view],fontsize=7.5,pad=-2)
    fig.text(x0-0.015,y0+ph+0.028,f'{lab}',ha='left',va='bottom',fontsize=15,fontweight='bold')
    fig.text(x0+pw/2,y0+ph+0.032,title,ha='center',va='bottom',fontsize=10.5,fontweight='bold')
    fig.text(x0+pw/2,y0+ph+0.012,sub+f'  ({hemi} hemisphere)',ha='center',va='bottom',fontsize=8,color='dimgray')

# shared colorbar
cax=fig.add_axes([0.93,0.30,0.015,0.40])
cb=fig.colorbar(ScalarMappable(norm=Normalize(VMIN,VMAX),cmap=CMAP),cax=cax)
cb.set_label('t value (TFCE-FWE p < 0.05)',fontsize=9); cb.ax.tick_params(labelsize=8); cb.outline.set_linewidth(0.5)
fig.text(0.5,0.005,'Vertex-wise PALM (5,000 permutations); surfaces shown as lateral and medial views of the affected hemisphere.',
         ha='center',fontsize=7.5,color='dimgray')
OUT.mkdir(parents=True,exist_ok=True)
fig.savefig(OUT/'Figure_PALM_clean.pdf',dpi=300,facecolor='white')
fig.savefig(OUT/'Figure_PALM_clean.png',dpi=300,facecolor='white')
print('saved Figure_PALM_clean')
