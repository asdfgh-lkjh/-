"""Render the forward comparison with consistent standalone baseline labels."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent.parent
R=ROOT/'results';F=ROOT/'figures'/'v4';F.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,
 'font.size':8.5,'axes.titlesize':9.5,'axes.titleweight':'bold','axes.labelsize':8.5,
 'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.3,
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#A7B0B8',
 'axes.linewidth':.6,'grid.color':'#DCE3E8','grid.linewidth':.5,'lines.linewidth':1.6,
 'savefig.dpi':330,'svg.fonttype':'none','pdf.fonttype':42})
NAVY='#1B3652';TEAL='#00838A';ORANGE='#D87A38';GRAY='#7B8795';PURPLE='#846A9C'
forward=json.loads((R/'forward.json').read_text(encoding='utf-8'));fd={r['method']:r for r in forward}
data=np.load(R/'v3_analysis.npz')
fig,axs=plt.subplots(1,2,figsize=(7,2.55),layout='constrained')
ss=[r for r in forward if r['method'].startswith('SSFM')]
axs[0].loglog([r['median_ms'] for r in ss],[r['mean']*100 for r in ss],'-o',color=GRAY,ms=3,label='SSFM')
for key,label,c,mark in [('direct_0','直接代理',NAVY,'o'),('hybrid_0','混合代理',ORANGE,'s'),('original_conv','卷积网络基线',PURPLE,'^'),('LUT_12cubed','三维插值',TEAL,'D')]:
 r=fd[key];axs[0].scatter(r['median_ms'],r['mean']*100,c=c,marker=mark,s=35,label=label,zorder=3)
axs[0].axhline(1,color=GRAY,linestyle=':',lw=.8);axs[0].text(.15,1.12,'平均误差 1%',color=GRAY,fontsize=7)
axs[0].set(xlabel='单样本延迟 / ms',ylabel='平均复场相对误差 / %')
axs[0].set_title('a  精度与端到端延迟',loc='left',pad=8);axs[0].legend(frameon=False,loc='lower left')
for key,color,label in [('direct_0',NAVY,'直接代理'),('hybrid_0',ORANGE,'混合代理')]:
 e=np.sort(data[key+'_error']*100);axs[1].plot(e,np.arange(1,len(e)+1)/len(e),color=color,label=label)
axs[1].axvline(5,color=GRAY,ls=':',lw=.8)
axs[1].set(xscale='log',xlabel='逐样本复场相对误差 / %',ylabel='累计样本比例',ylim=(0,1.03))
axs[1].set_title('b  独立测试集误差分布',loc='left',pad=8);axs[1].legend(frameon=False,loc='lower right')
for ax in axs:ax.grid(alpha=.7);ax.set_axisbelow(True)
for ext in ['png','svg']:fig.savefig(F/f'03_forward.{ext}',bbox_inches='tight',pad_inches=.08)
plt.close(fig)
print(F/'03_forward.png')
