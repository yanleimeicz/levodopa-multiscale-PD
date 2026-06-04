"""Figure 2 v5 (composited from plotly-rendered panels) — suptitle overlap fixed (top margin lowered)."""
import os
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.image import imread
from pathlib import Path
WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir'); os.chdir(WORKDIR)
PANELS_DIR = WORKDIR/"fc_visualization_432"/"FINAL_brain_style"/"figure2_panels_planC"
OUTPUT_DIR = WORKDIR/"作图"/"Juspace"; OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family':'Arial','font.size':11,'pdf.fonttype':42,'ps.fonttype':42,'savefig.bbox':'tight','savefig.dpi':600,'axes.linewidth':0.8})
COLOR_TITLE='black'; COLOR_PANEL='black'; COLOR_SUB='#404040'; COLOR_FOOTER='#606060'
panel_files={'a':"Panel_a_PDOFF_vs_HC_ALFF.png",'b':"Panel_b_PDON_vs_HC_ALFF.png",'c':"Panel_c_Rigidity_ALFF.png",
             'd':"Panel_e_ReHo_PDON_vs_HC_L.png",'e':"Panel_d_NetworkBreakdown.png"}
panels={k:imread(str(PANELS_DIR/v)) for k,v in panel_files.items()}

fig=plt.figure(figsize=(14,17),facecolor='white')          # v4 spacious layout
gs=GridSpec(nrows=3,ncols=2,height_ratios=[1.0,1.0,0.72],width_ratios=[1.0,1.0],
            hspace=0.18,wspace=0.05,figure=fig,
            left=0.04,right=0.98,top=0.92,bottom=0.04)

def add_panel_title(ax,letter,title,subtitle):
    ax.text(0.0,1.04,letter,transform=ax.transAxes,fontsize=17,fontweight='bold',color=COLOR_TITLE,ha='left',va='bottom')
    ax.text(0.045,1.04,title,transform=ax.transAxes,fontsize=12.5,fontweight='bold',color=COLOR_PANEL,ha='left',va='bottom')
    ax.text(0.045,1.012,subtitle,transform=ax.transAxes,fontsize=10,style='italic',color=COLOR_SUB,ha='left',va='bottom')

for key,gp,ttl,sub in [('a',gs[0,0],'PD-OFF vs HC: ALFF','Right PFC trait-like abnormality'),
                       ('b',gs[0,1],'PD-ON vs HC: ALFF','Persists under levodopa (state-independent)'),
                       ('c',gs[1,0],'Rigidity improvement ~ baseline ALFF','Right temporal/limbic, symptom-specific'),
                       ('d',gs[1,1],'PD-ON vs HC: ReHo','Complementary left-lateralized cluster')]:
    ax=fig.add_subplot(gp); ax.imshow(panels[key]); ax.axis('off'); add_panel_title(ax,key,ttl,sub)

ax_e=fig.add_subplot(gs[2,:]); ax_e.imshow(panels['e']); ax_e.axis('off')
ax_e.text(0.015,1.06,'e',transform=ax_e.transAxes,fontsize=17,fontweight='bold',color=COLOR_TITLE,ha='left',va='bottom')
ax_e.text(0.045,1.06,'Network composition of significant vertices (Yeo seven-network atlas)',transform=ax_e.transAxes,fontsize=12.5,fontweight='bold',color=COLOR_PANEL,ha='left',va='bottom')
ax_e.text(0.045,1.020,'Cont and Default networks dominate; Rigidity additionally recruits Limbic',transform=ax_e.transAxes,fontsize=10,style='italic',color=COLOR_SUB,ha='left',va='bottom')

fig.text(0.02,0.985,'Figure 2',fontsize=15,fontweight='bold',style='italic',ha='left',va='top',color=COLOR_TITLE)
fig.suptitle('PALM-based surface analyses reveal a right-lateralized prefrontal\n'
             'trait–state ALFF pattern and a complementary left-lateralized ReHo cluster',
             fontsize=15,fontweight='bold',y=0.985,color=COLOR_TITLE,linespacing=1.25,x=0.52)
fig.text(0.5,0.005,'All vertex-wise maps thresholded at TFCE-FWE P < 0.05 (5,000 permutations). '
         'Surfaces: fsLR 32k midthickness; lateral (top) and medial (bottom) views shown for each.',
         ha='center',fontsize=9,style='italic',color=COLOR_FOOTER)

fig.savefig(OUTPUT_DIR/"Figure2_PALM_v5fixed.pdf",dpi=600,facecolor='white',bbox_inches='tight',pad_inches=0.08)
fig.savefig(OUTPUT_DIR/"Figure2_PALM_v5fixed.png",dpi=300,facecolor='white',bbox_inches='tight',pad_inches=0.08)
print('saved Figure2_PALM_v5fixed')
