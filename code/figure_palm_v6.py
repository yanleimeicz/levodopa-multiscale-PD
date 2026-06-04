"""Figure 2 (PALM) — faithful reproduction of the original v5 style, suptitle overlap fixed.
4 brain panels (vertical lateral/medial, per-panel warm colorbar with stats) + panel e network bar."""
import os, numpy as np, nibabel as nib
from collections import Counter
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from nilearn import plotting, surface
WORK=Path('E:/Challenge_Dopa/Stage3_workdir'); os.chdir(WORK)
OUT=WORK/'作图'/'Juspace'; SD=WORK/'surfaces'; G=WORK/'group_stats_lenient'; S=WORK/'symptom_correlation_lenient'
ATLAS=WORK/'atlas'/'Schaefer2018_400Parcels_7Networks_order_64k.dlabel.nii'
plt.rcParams.update({'font.family':'Arial','font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
HOT=LinearSegmentedColormap.from_list('sig_hot',[(0.0,'#FFE5B4'),(0.5,'#FF6B35'),(1.0,'#7C0707')])
NETCOL={'Cont':'#E69422','Default':'#CD3E4E','Limbic':'#7A8732','SomMot':'#4682B4','Vis':'#781286','DorsAttn':'#00760E','SalVentAttn':'#C43AFA'}
meshR=surface.load_surf_mesh(str(SD/'fsLR_R_midthickness_32k.surf.gii'))
meshL=surface.load_surf_mesh(str(SD/'fsLR_L_midthickness_32k.surf.gii'))
PANELS=[
 ('a','PD-OFF vs HC: ALFF','Right PFC trait-like abnormality','R',G/'PDOFF_vs_HC_alff/palm_alff_R_tfce_tstat_fwep.gii',G/'PDOFF_vs_HC_alff/palm_alff_R_dpv_tstat.gii','#4682B4'),
 ('b','PD-ON vs HC: ALFF','Persists under levodopa (state-independent)','R',G/'PDON_vs_HC_alff/palm_alff_R_tfce_tstat_fwep.gii',G/'PDON_vs_HC_alff/palm_alff_R_dpv_tstat.gii','#CD3E4E'),
 ('c','Rigidity improvement ~ baseline ALFF','Right temporal/limbic, symptom-specific','R',S/'rigidity_alff/palm_rigidity_alff_R_tfce_tstat_fwep.gii',S/'rigidity_alff/palm_rigidity_alff_R_dpv_tstat.gii','#E69422'),
 ('d','PD-ON vs HC: ReHo','Complementary left-lateralized cluster','L',G/'PDON_vs_HC_reho/palm_reho_L_tfce_tstat_fwep.gii',G/'PDON_vs_HC_reho/palm_reho_L_dpv_tstat.gii','#3CAEA3'),
]

def load(fwep,t):
    fw=nib.load(str(fwep)).darrays[0].data; tt=nib.load(str(t)).darrays[0].data.copy()
    sig=fw>1.30103; out=tt.copy(); out[~sig]=0
    if sig.sum()>0: vmin=max(tt[sig].min(),0); vmax=tt[sig].max(); minp=10**(-fw.max())
    else: vmin,vmax,minp=0,5,1
    return out,sig,vmin,vmax,minp

# atlas for panel e (right hemi networks)
atlas=nib.load(str(ATLAS)); ad=atlas.get_fdata().squeeze().astype(int)
lbld=atlas.header.get_axis(0).label[0]; id2name={k:v[0] for k,v in lbld.items() if k>0}
ax1=atlas.header.get_axis(1)
def s2a(s,n): return np.arange(s.start or 0, s.stop if s.stop is not None else n) if isinstance(s,slice) else np.asarray(s)
rh=None
for nm,ind,mo in ax1.iter_structures():
    if nm=='CIFTI_STRUCTURE_CORTEX_RIGHT':
        idx=s2a(ind,len(ad)); v=getattr(mo,'vertex',None); rh={'idx':idx,'vertex':np.asarray(v) if v is not None else np.arange(len(idx))}
vroiR=np.zeros(32492,dtype=int)
sroi=ad[rh['idx']]
for i,v in enumerate(rh['vertex']): vroiR[v]=sroi[i]
def netdist(fwep):
    fw=nib.load(str(fwep)).darrays[0].data; sig=fw>1.30103
    rois=vroiR[sig]; rois=rois[rois>0]; nc=Counter()
    for r,c in Counter(rois).items():
        p=id2name.get(r,'').split('_')
        if len(p)>=3: nc[p[2]]+=c
    return nc

fig=plt.figure(figsize=(11.5,15),facecolor='white')
fig.text(0.5,0.975,'PALM-based surface analyses reveal a right-lateralized prefrontal',ha='center',fontsize=13.5,fontweight='bold')
fig.text(0.5,0.957,'trait–state ALFF pattern and a complementary left-lateralized ReHo cluster',ha='center',fontsize=13.5,fontweight='bold')

# panel blocks: 2 cols x 2 rows. origins (x0, y_lat_top)
COLX={0:0.05,1:0.53}; PW=0.42
ROWY={0:0.78,1:0.45}   # y of lateral axis bottom
LAT_H=0.115; MED_H=0.115; gap=0.005
for k,(lab,title,sub,hemi,fwep,tp,pc) in enumerate(PANELS):
    tdata,sig,vmin,vmax,minp=load(fwep,tp); mesh=meshR if hemi=='R' else meshL
    col=k%2; row=k//2; x0=COLX[col]; ylat=ROWY[row]; ymed=ylat-MED_H-gap
    axl=fig.add_axes([x0+0.06,ylat,PW-0.12,LAT_H],projection='3d')
    axm=fig.add_axes([x0+0.06,ymed,PW-0.12,MED_H],projection='3d')
    for ax,view in [(axl,'lateral'),(axm,'medial')]:
        plotting.plot_surf_stat_map(mesh,tdata,hemi=('right' if hemi=='R' else 'left'),view=view,
            cmap=HOT,threshold=0.001,vmin=vmin,vmax=vmax,colorbar=False,axes=ax,figure=fig)
    axl.text2D(0.98,0.5,'lateral',transform=axl.transAxes,fontsize=7,style='italic',color='gray',ha='right')
    axm.text2D(0.98,0.1,'medial',transform=axm.transAxes,fontsize=7,style='italic',color='gray',ha='right')
    # title
    fig.text(x0+0.04,ylat+LAT_H+0.018,lab,fontsize=15,fontweight='bold',ha='left',va='bottom')
    fig.text(x0+0.10,ylat+LAT_H+0.028,title,fontsize=10.5,fontweight='bold',ha='left',va='bottom',color=pc)
    fig.text(x0+0.10,ylat+LAT_H+0.014,sub,fontsize=8.5,style='italic',ha='left',va='bottom',color='gray')
    # per-panel horizontal colorbar
    cax=fig.add_axes([x0+0.09,ymed-0.022,PW-0.18,0.011])
    cb=fig.colorbar(ScalarMappable(norm=Normalize(vmin,vmax),cmap=HOT),cax=cax,orientation='horizontal')
    cb.ax.tick_params(labelsize=7,width=0.4); cb.outline.set_linewidth(0.4)
    fig.text(x0+PW/2,ymed-0.040,f't-statistic   |   {int(sig.sum())} vertices, max t = {vmax:.2f}, min FWE p = {minp:.3f}',
             ha='center',fontsize=7.5,color='dimgray')

# panel e: network composition (3 ALFF panels, right hemi)
dists=[netdist(PANELS[i][4]) for i in range(3)]
nets=['Cont','Default','Limbic','SomMot','Vis','DorsAttn','SalVentAttn']
labels=['PD-OFF vs HC','PD-ON vs HC','Rigidity']; bcol=['#4682B4','#CD3E4E','#E69422']
data=np.zeros((3,len(nets)))
for i,d in enumerate(dists):
    tot=sum(d.values())
    for j,n in enumerate(nets): data[i,j]=100*d.get(n,0)/tot if tot else 0
axe=fig.add_axes([0.28,0.05,0.46,0.155]); x=np.arange(len(nets)); w=0.26
for i in range(3):
    bars=axe.bar(x+(i-1)*w,data[i],w,color=bcol[i],alpha=0.85,edgecolor='black',linewidth=0.4,label=labels[i])
    for j,b in enumerate(bars):
        if data[i,j]>0.5: axe.text(b.get_x()+b.get_width()/2,data[i,j]+0.5,f'{data[i,j]:.0f}%',ha='center',fontsize=6.5,color=bcol[i])
axe.set_xticks(x); axe.set_xticklabels(nets,rotation=25,ha='right',fontsize=8)
for j,n in enumerate(nets): axe.get_xticklabels()[j].set_color(NETCOL[n]); axe.get_xticklabels()[j].set_fontweight('bold')
axe.set_ylabel('% of significant vertices',fontsize=8.5); axe.legend(fontsize=7.5,frameon=False,loc='upper right')
axe.spines[['top','right']].set_visible(False); axe.tick_params(labelsize=7.5); axe.set_axisbelow(True); axe.grid(axis='y',ls=':',lw=0.3,alpha=0.5)
fig.text(0.51,0.215,'e',fontsize=15,fontweight='bold',ha='right')
fig.text(0.51,0.215,'   Network composition of significant vertices (Yeo seven-network atlas)',fontsize=10,fontweight='bold',ha='left')
fig.text(0.51,0.203,'   Cont and Default networks dominate; Rigidity additionally recruits Limbic',fontsize=8,style='italic',color='gray',ha='left')
fig.text(0.5,0.02,'All vertex-wise maps thresholded at TFCE-FWE P < 0.05 (5,000 permutations). Surfaces: fsLR 32k midthickness; lateral (top) and medial (bottom) views.',
         ha='center',fontsize=8,style='italic',color='dimgray')
fig.text(0.04,0.96,'Figure 2',fontsize=13,fontweight='bold',style='italic')
OUT.mkdir(parents=True,exist_ok=True)
fig.savefig(OUT/'Figure2_PALM_v6.pdf',dpi=300,facecolor='white')
fig.savefig(OUT/'Figure2_PALM_v6.png',dpi=200,facecolor='white')
print('saved Figure2_PALM_v6')
