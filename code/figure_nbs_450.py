"""Figure 2 (NBS) redrawn at 450 — PD-ON vs HC significant subnetworks (T3.0).
a: increased connectivity (PD-ON>HC, 387 edges, red); b: decreased (PD-ON<HC, 355 edges, blue). Glass-brain connectome."""
import os, numpy as np, pandas as pd, nibabel as nib
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from nilearn import plotting
os.environ['OMP_NUM_THREADS']='1'
WORK=Path('E:/Challenge_Dopa/Stage3_workdir'); os.chdir(WORK)
NBS=WORK/'fc_analysis_450'/'nbs_results'; OUT=WORK/'作图'/'Juspace'
plt.rcParams.update({'font.family':'Arial','pdf.fonttype':42,'ps.fonttype':42})

# coords: cortex 400 from metadata, subcortex 50 from Tian S3 2009cAsym centroids
cort=pd.read_csv(WORK/'fc_visualization'/'shared'/'roi_metadata.csv').sort_values('roi_id')
cort_xyz=cort[['mni_x','mni_y','mni_z']].values[:400]
cort_net=list(cort['network'].values[:400])
tian=nib.load(str(WORK.parent/'subcortex-master'/'Group-Parcellation'/'3T'/'Subcortex-Only'/'Tian_Subcortex_S3_3T_2009cAsym.nii.gz'))
td=tian.get_fdata().astype(int); aff=tian.affine
sub_xyz=[]
for L in range(1,51):
    v=np.argwhere(td==L)
    c=v.mean(0); sub_xyz.append((aff@np.array([*c,1]))[:3])
coords=np.vstack([cort_xyz,np.array(sub_xyz)])
net=np.array(cort_net+['Subcortex']*50)

ncolors=pd.read_csv(WORK/'fc_visualization'/'shared'/'network_colors.csv')
NC=dict(zip(ncolors['network'],ncolors['color'])); NC['Subcortex']='#8B4513'
node_rgba=np.array([to_rgba(NC.get(n,'#888888')) for n in net])

def build_adj(edges_csv):
    e=pd.read_csv(edges_csv); A=np.zeros((450,450))
    for _,r in e.iterrows():
        i,j=int(r['roi_i'])-1,int(r['roi_j'])-1; A[i,j]=A[j,i]=r['t_value']
    return A

fig=plt.figure(figsize=(14,6.6),facecolor='white')
panels=[('a','NBS_PDON_vs_HC_pos_T3.0_rank1_edges.csv','PD-ON > HC  (increased connectivity, 387 edges)',plt.cm.Reds,0.60),
        ('b','NBS_PDON_vs_HC_neg_T3.0_rank1_edges.csv','PD-ON < HC  (decreased connectivity, 355 edges)',plt.cm.Blues,0.40)]
for k,(lab,fn,title,cmap,ypos) in enumerate(panels):
    A=build_adj(NBS/fn)
    strength=np.abs(A).sum(1); inv=strength>0
    coords_s=coords[inv]; A_s=A[np.ix_(inv,inv)]; colors_s=node_rgba[inv]
    st=strength[inv]; size_s=(15+60*st/st.max()).tolist()
    vmax=np.percentile(np.abs(A_s[A_s!=0]),98)
    ax=fig.add_axes([0.02,0.52-0.50*k,0.94,0.42])
    disp=plotting.plot_connectome(A_s,coords_s,node_color=colors_s,node_size=size_s,
        edge_cmap=cmap,edge_vmin=0 if lab=='a' else -vmax,edge_vmax=vmax if lab=='a' else 0,
        edge_threshold=None,edge_kwargs={'linewidth':0.7,'alpha':0.6},
        node_kwargs={'edgecolors':'black','linewidths':0.3},
        display_mode='lzry',figure=fig,axes=ax,colorbar=False)
    ax.text(0.0,0.93,f'{lab}',transform=ax.transAxes,fontsize=16,fontweight='bold')
    ax.text(0.5,0.96,title,transform=ax.transAxes,ha='center',fontsize=11,fontweight='bold')

# network legend
from matplotlib.lines import Line2D
order_net=['Visual','SomMot','DorsAttn','SalVentAttn','Limbic','Cont','Default','Subcortex']
short={'Visual':'Visual','SomMot':'SomMot','DorsAttn':'DorsAttn','SalVentAttn':'SalVentAttn','Limbic':'Limbic','Cont':'Control','Default':'Default','Subcortex':'Subcortex'}
hs=[Line2D([0],[0],marker='o',color='w',markerfacecolor=NC[n],markeredgecolor='k',markeredgewidth=0.3,markersize=8,label=short[n]) for n in order_net]
fig.legend(handles=hs,loc='lower center',ncol=8,frameon=False,fontsize=8.5,bbox_to_anchor=(0.5,0.0))

fig.savefig(OUT/'Figure2_NBS_450.pdf',dpi=300,facecolor='white',bbox_inches='tight')
fig.savefig(OUT/'Figure2_NBS_450.png',dpi=300,facecolor='white',bbox_inches='tight')
print('saved Figure2_NBS_450')
