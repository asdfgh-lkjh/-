"""Three-panel mechanism figure from independently saved diagnostics."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent.parent;R=ROOT/'results';F=ROOT/'figures'/'v5';F.mkdir(exist_ok=True)
read=lambda n:json.loads((R/(n+'.json')).read_text(encoding='utf-8'))
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,
 'font.size':8,'axes.titlesize':9,'axes.titleweight':'bold','axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#A7B0B8','axes.linewidth':.6,
 'grid.color':'#DCE3E8','grid.linewidth':.5,'savefig.dpi':330,'svg.fonttype':'none'})
navy='#1B3652';teal='#00838A';orange='#D87A38';gray='#7B8795'
a=read('v3_analysis');g=read('generalization');d=read('v5_ml_checks')['hybrid_diagnostics']
fig,axs=plt.subplots(1,3,figsize=(7,2.1),layout='constrained')
x=np.arange(2);w=.32
floor=[a['models'][m]['oracle']['mean']*100 for m in ['direct_0','hybrid_0']]
actual=[a['models'][m]['actual']['mean']*100 for m in ['direct_0','hybrid_0']]
axs[0].bar(x-w/2,floor,w,color=teal,label='POD下限');axs[0].bar(x+w/2,actual,w,color=navy,label='实际预测')
axs[0].set(xticks=x,xticklabels=['直接','混合'],yscale='log',ylabel='平均相对误差 / %',ylim=(.0008,14))
axs[0].legend(frameon=False,fontsize=6.4,loc='upper left')
for j in range(2):
 for off,v in [(-w/2,floor[j]),(w/2,actual[j])]:axs[0].text(j+off,v*1.15,f'{v:.3g}',ha='center',fontsize=6.4)
keys=['true_output_spectrum','coarse20_spectrum','residual20_spectrum']
vals=[d[k]['high_frequency_energy_fraction']['64']['mean']*100 for k in keys]
axs[1].bar(range(3),vals,color=[navy,gray,orange],width=.6)
axs[1].set(xticks=range(3),xticklabels=['真值','粗解','残差'],ylabel='|k|≥64 的谱能量 / %',ylim=(0,2.2))
for j,v in enumerate(vals):axs[1].text(j,v+.04,f'{v:.3f}',ha='center',fontsize=7)
regions=['test_new','ood_amp','ood_dist','ood_chirp','ood_joint'];x=np.arange(5)
for off,m,c,label in [(-.17,'direct_0',navy,'直接'),(.17,'hybrid_0',orange,'混合')]:
 axs[2].bar(x+off,[g[k][m]['field']['mean']*100 for k in regions],.32,color=c,label=label)
axs[2].set(xticks=x,xticklabels=['域内','振幅','距离','啁啾','联合'],yscale='log',ylabel='平均相对误差 / %')
axs[2].legend(frameon=False,ncol=2,fontsize=6.4,loc='upper left')
for ax,title in zip(axs,['a  表示与回归误差','b  残差的高频成分','c  域外泛化']):
 ax.set_title(title,loc='left',pad=8);ax.grid(axis='y',alpha=.6);ax.set_axisbelow(True)
for ext in ['png','svg']:fig.savefig(F/f'06_diagnosis.{ext}',bbox_inches='tight',pad_inches=.08)
plt.close(fig);print(F/'06_diagnosis.png')
