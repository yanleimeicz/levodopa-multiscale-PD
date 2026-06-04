# -*- coding: utf-8 -*-
"""Figure 3 = 网络层 FC 三联图，横向排列 (a 病态 | b 治疗态 | c 药效)，由三张已渲染 PDF 拼版。"""
import os, fitz, numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
WORK = Path('E:/Challenge_Dopa/Stage3_workdir'); os.chdir(WORK)
SRC = WORK/'fc_visualization_450'/'FINAL_brain_style'
OUT = WORK/'作图'/'Juspace'; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family':'Arial','pdf.fonttype':42,'ps.fonttype':42})

panels = [('a','Figure4_PDOFF_vs_HC','PD-OFF vs HC  (disease state)'),
          ('b','Figure5_PDON_vs_HC','PD-ON vs HC  (treated state)'),
          ('c','Figure3_PDOFF_vs_PDON','PD-ON vs PD-OFF  (direct drug effect)')]

imgs=[]; ratios=[]   # ratio = height/width
for lab,fn,ttl in panels:
    d=fitz.open(str(SRC/f'{fn}.pdf'))
    pix=d[0].get_pixmap(matrix=fitz.Matrix(3,3))   # 3x ~ 216 dpi
    arr=np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width,pix.n)
    if pix.n==4: arr=arr[:,:,:3]
    imgs.append(arr); ratios.append(pix.height/pix.width)

# 横向 1×3：等高，宽度按 1/ratio (越扁的图越宽)
H = 7.0                                   # 每个子图显示高度(inch)
widths = [H/r for r in ratios]            # 各列宽度
fig=plt.figure(figsize=(sum(widths)+0.3, H+0.5),facecolor='white')
gs=GridSpec(1,3,width_ratios=widths,wspace=0.03,figure=fig,
            left=0.005,right=0.995,top=0.965,bottom=0.055)
for k,((lab,fn,ttl),im) in enumerate(zip(panels,imgs)):
    ax=fig.add_subplot(gs[k]); ax.imshow(im); ax.axis('off')
    ax.text(0.0,1.005,lab,transform=ax.transAxes,fontsize=22,fontweight='bold',
            color='black',ha='left',va='bottom')
fig.text(0.5,0.012,'Network-level functional connectivity (8 systems: 7 Yeo cortical networks + subcortex); '
         '450-ROI parcellation; permutation inference, 5,000 iterations, FDR q<0.05.',
         ha='center',fontsize=9,style='italic',color='black')
fig.savefig(OUT/'Figure3_NetworkFC_combined.pdf',dpi=300,facecolor='white',bbox_inches='tight',pad_inches=0.06)
fig.savefig(OUT/'Figure3_NetworkFC_combined.png',dpi=200,facecolor='white',bbox_inches='tight',pad_inches=0.06)
print('saved horizontal Figure3_NetworkFC_combined  widths=',[f'{w:.1f}' for w in widths])
