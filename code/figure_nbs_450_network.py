"""Figure 2 (NBS) — network-aggregated view. 8x8 system matrices of edge counts.
a: PD-ON>HC increased (387 edges); b: PD-ON<HC decreased (355 edges)."""
import os, numpy as np, pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
WORK=Path('E:/Challenge_Dopa/Stage3_workdir'); os.chdir(WORK)
NBS=WORK/'fc_analysis_450'/'nbs_results'; OUT=WORK/'作图'/'Juspace'
plt.rcParams.update({'font.family':'Arial','font.size':9,'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':0.6})

ORDER=['Visual','SomMot','DorsAttn','SalVentAttn','Limbic','Cont','Default','Subcortex']
SHORT=['Vis','SM','DA','VA','Lim','FP','DM','Sub']
idx={n:i for i,n in enumerate(ORDER)}

def netmat(csv):
    e=pd.read_csv(csv); M=np.zeros((8,8))
    for _,r in e.iterrows():
        a,b=r['network_i'],r['network_j']
        if a in idx and b in idx:
            M[idx[a],idx[b]]+=1
            if a!=b: M[idx[b],idx[a]]+=1
    return M

Mpos=netmat(NBS/'NBS_PDON_vs_HC_pos_T3.0_rank1_edges.csv')
Mneg=netmat(NBS/'NBS_PDON_vs_HC_neg_T3.0_rank1_edges.csv')

fig,axes=plt.subplots(1,2,figsize=(11,5),facecolor='white')
cmaps=[LinearSegmentedColormap.from_list('r',['#FFFFFF','#FDD49E','#FC8D59','#D7301F','#7F0000']),
       LinearSegmentedColormap.from_list('b',['#FFFFFF','#D1E5F0','#67A9CF','#2166AC','#053061'])]
titles=['a   PD-ON > HC  (increased, 387 edges)','b   PD-ON < HC  (decreased, 355 edges)']
for ax,M,cm,ti in zip(axes,[Mpos,Mneg],cmaps,titles):
    vmax=M.max()
    im=ax.imshow(M,cmap=cm,vmin=0,vmax=vmax)
    for i in range(8):
        for j in range(8):
            if M[i,j]>0:
                ax.text(j,i,int(M[i,j]),ha='center',va='center',fontsize=8.5,
                        color='white' if M[i,j]>vmax*0.55 else 'black')
    ax.set_xticks(range(8)); ax.set_xticklabels(SHORT,fontsize=9,rotation=45,ha='right')
    ax.set_yticks(range(8)); ax.set_yticklabels(SHORT,fontsize=9)
    ax.set_title(ti,fontsize=11,fontweight='bold',loc='left',pad=8)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0)
    cb=fig.colorbar(im,ax=ax,fraction=0.046,pad=0.03); cb.set_label('# subnetwork edges',fontsize=8.5)
    cb.ax.tick_params(labelsize=7.5); cb.outline.set_linewidth(0.4)
fig.text(0.5,0.005,'Vis Visual · SM Somatomotor · DA Dorsal Attention · VA Salience/Ventral Attention · Lim Limbic · FP Frontoparietal Control · DM Default Mode · Sub Subcortex',
         ha='center',fontsize=7.5,color='dimgray')
fig.tight_layout(rect=[0,0.04,1,1])
fig.savefig(OUT/'Figure2_NBS_450_network.pdf',dpi=300,facecolor='white',bbox_inches='tight')
fig.savefig(OUT/'Figure2_NBS_450_network.png',dpi=300,facecolor='white',bbox_inches='tight')
print('saved; pos within/between top cells, neg too')
print('POS row sums:',{SHORT[i]:int(Mpos[i].sum()) for i in range(8)})
print('NEG row sums:',{SHORT[i]:int(Mneg[i].sum()) for i in range(8)})
