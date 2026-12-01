"""Publication figures from recorded experiments; no fitting or optimization."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import FancyBboxPatch

ROOT=Path(__file__).resolve().parent.parent;R=ROOT/'results';F=ROOT/'figures'/'v3';F.mkdir(parents=True,exist_ok=True)
def read(n):return json.loads((R/(n+'.json')).read_text(encoding='utf-8'))
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,
 'font.size':8.5,'axes.titlesize':9.5,'axes.titleweight':'bold','axes.labelsize':8.5,
 'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.3,
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#A7B0B8',
 'axes.linewidth':.6,'grid.color':'#DCE3E8','grid.linewidth':.5,'lines.linewidth':1.6,
 'savefig.dpi':330,'svg.fonttype':'none','pdf.fonttype':42})
NAVY='#1B3652';TEAL='#00838A';ORANGE='#D87A38';GRAY='#7B8795';PURPLE='#846A9C'
COLORS=['#A4ADB5',GRAY,NAVY,'#547B9F',ORANGE,TEAL]
M=['ssfm100_nm1','ssfm100_nm4','proxy_nm1','proxy_nm4','proxy_lbfgs1','proxy_lbfgs4']
NAMES=['物理 NM ×1','物理 NM ×4','代理 NM ×1','代理 NM ×4','代理梯度 ×1','代理梯度 ×4']
def save(fig,name):
 fig.savefig(F/(name+'.png'),bbox_inches='tight',pad_inches=.08)
 fig.savefig(F/(name+'.svg'),bbox_inches='tight',pad_inches=.08)
 plt.close(fig)
def grid(ax):ax.grid(alpha=.7);ax.set_axisbelow(True)
def title(ax,label):ax.set_title(label,loc='left',pad=8)
data=np.load(R/'v3_analysis.npz');tau=data['tau'];mask=abs(tau)<=5

# Figure 1: physically generated propagation, fixed representative parameters.
fig,axs=plt.subplots(1,3,figsize=(7.0,2.0),gridspec_kw={'width_ratios':[1,1.35,1]},layout='constrained')
u0=2.25/np.cosh(tau)**2
axs[0].plot(tau[mask],u0[mask],color=NAVY);axs[0].fill_between(tau[mask],u0[mask],color=NAVY,alpha=.10)
axs[0].set(xlabel='归一化时间 τ',ylabel='强度 |u|²',ylim=(0,2.6));title(axs[0],'a  输入 sech 脉冲');grid(axs[0])
im=axs[1].pcolormesh(tau[mask],data['evolution_z'],abs(data['evolution'][:,mask])**2,shading='auto',cmap='magma')
axs[1].set(xlabel='归一化时间 τ',ylabel='传播距离 ξ');title(axs[1],'b  SSFM 传播演化')
fig.colorbar(im,ax=axs[1],fraction=.045,pad=.02).set_label('强度',size=7)
idx=int(np.argmin(abs(data['evolution_z']-1.0)))
axs[2].plot(tau[mask],u0[mask],'--',color=GRAY,label='输入')
axs[2].plot(tau[mask],abs(data['evolution'][idx,mask])**2,color=TEAL,label='ξ = 1')
axs[2].set(xlabel='归一化时间 τ',ylabel='强度 |u|²');title(axs[2],'c  输出轮廓');grid(axs[2]);axs[2].legend(frameon=False)
save(fig,'01_physics')

# Figure 2: architecture and actual training histories.
fig=plt.figure(figsize=(7,2.35),layout='constrained');gs=fig.add_gridspec(1,2,width_ratios=[1.8,1])
ax=fig.add_subplot(gs[0]);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off');title(ax,'a  可微预测与物理回验')
def box(x,y,w,h,text,color=NAVY):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.01,rounding_size=.015',facecolor='#F5F8FA',edgecolor=color,lw=.8))
 ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=7.6,color=color)
def arrow(a,b):ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','color':GRAY,'lw':1})
box(.01,.67,.18,.2,'条件参数\nA, C, ξ');box(.26,.67,.30,.2,'MLP 三隐层\n128 → 128 → 128');box(.64,.67,.34,.2,'64 维 POD 解码\n恢复复场与幅值')
arrow((.20,.77),(.25,.77));arrow((.57,.77),(.63,.77))
box(.02,.25,.24,.21,'目标误差\n或压缩指标',TEAL);box(.37,.25,.24,.21,'多起点优化\n自动微分',TEAL);box(.73,.25,.25,.21,'SSFM 回验\n判定设计质量',TEAL)
arrow((.27,.35),(.36,.35));arrow((.62,.35),(.72,.35));arrow((.81,.66),(.81,.48))
ax.text(.5,.04,'网络权重冻结；在线阶段只优化输入参数',ha='center',fontsize=8,color=GRAY)
ax=fig.add_subplot(gs[1]);title(ax,'b  三随机种子训练曲线')
for label,color,cn in [('direct',NAVY,'直接代理'),('hybrid',ORANGE,'混合代理')]:
 hs=np.array([read(f'{label}_{i}')['history'] for i in range(3)]);x=np.arange(1,hs.shape[1]+1)
 ax.plot(x,hs.mean(0),color=color,label=cn);ax.fill_between(x,hs.min(0),hs.max(0),color=color,alpha=.14)
ax.set(xlabel='训练轮数',ylabel='验证相对 L2',yscale='log');grid(ax);ax.legend(frameon=False)
save(fig,'02_method')

# Figure 3: quality-cost comparison and per-sample errors.
forward=read('forward');fd={r['method']:r for r in forward}
fig,axs=plt.subplots(1,2,figsize=(7,2.55),layout='constrained')
ss=[r for r in forward if r['method'].startswith('SSFM')]
axs[0].loglog([r['median_ms'] for r in ss],[r['mean']*100 for r in ss],'-o',color=GRAY,ms=3,label='SSFM')
for key,label,c,mark in [('direct_0','直接代理',NAVY,'o'),('hybrid_0','混合代理',ORANGE,'s'),('original_conv','原卷积网络',PURPLE,'^'),('LUT_12cubed','三维插值',TEAL,'D')]:
 r=fd[key];axs[0].scatter(r['median_ms'],r['mean']*100,c=c,marker=mark,s=35,label=label,zorder=3)
axs[0].axhline(1,color=GRAY,linestyle=':',lw=.8);axs[0].text(.15,1.12,'平均误差 1%',color=GRAY,fontsize=7)
axs[0].set(xlabel='单样本延迟 / ms',ylabel='平均复场相对误差 / %');title(axs[0],'a  精度与端到端延迟');grid(axs[0]);axs[0].legend(frameon=False,loc='lower left')
for key,color,label in [('direct_0',NAVY,'直接代理'),('hybrid_0',ORANGE,'混合代理')]:
 e=np.sort(data[key+'_error']*100);axs[1].plot(e,np.arange(1,len(e)+1)/len(e),color=color,label=label)
axs[1].axvline(5,color=GRAY,ls=':',lw=.8);axs[1].set(xscale='log',xlabel='逐样本复场相对误差 / %',ylabel='累计样本比例',ylim=(0,1.03))
title(axs[1],'b  独立测试集误差分布');grid(axs[1]);axs[1].legend(frameon=False,loc='lower right');save(fig,'03_forward')

# Figure 4: all paired targets, Wilson intervals, total time.
iv=read('v3_inverse');extra=read('v3_inverse_physical_single');iv['summary']+=extra['summary'];iv['raw']+=extra['raw'];summary={r['method']:r for r in iv['summary']}
fig,axs=plt.subplots(1,2,figsize=(7,2.65),gridspec_kw={'width_ratios':[1.15,1]},layout='constrained')
for i,m in enumerate(M):
 r=summary[m];v=r['success_5pct']*100;ci=np.array(r['success_wilson95'])*100
 axs[0].barh(i,v,color=COLORS[i],height=.54,alpha=.92)
 axs[0].errorbar(v,i,xerr=[[v-ci[0]],[ci[1]-v]],fmt='none',ecolor=NAVY,capsize=3,lw=.8)
 axs[0].text(102,i,f"{r['success_count']}/{r['n']}",va='center',fontsize=8)
axs[0].set(yticks=np.arange(6),yticklabels=NAMES,xlim=(0,116),xticks=[0,25,50,75,100],xlabel='物理回验成功率 / %');axs[0].invert_yaxis();axs[0].grid(axis='x',alpha=.6);title(axs[0],'a  成功率与 Wilson 95% 区间')
vals=[[r['total_s'] for r in iv['raw'] if r['method']==m] for m in M]
bp=axs[1].boxplot(vals,vert=False,patch_artist=True,widths=.5,showfliers=False)
for patch,c in zip(bp['boxes'],COLORS):patch.set_facecolor(c);patch.set_alpha(.65)
for line in bp['medians']:line.set_color(NAVY)
axs[1].set(yticks=range(1,7),yticklabels=['物理 ×1','物理 ×4','NM ×1','NM ×4','梯度 ×1','梯度 ×4'],xlabel='搜索与最终回验总耗时 / s');axs[1].invert_yaxis();axs[1].grid(axis='x',alpha=.6);title(axs[1],'b  60 个目标的耗时分布')
save(fig,'04_inverse')

# Figure 5: fixed main case, all amplitudes, all perturbations.
comp=read('v3_compression');cp=np.load(R/'v3_compression.npz');cr=comp['rows'];main=[i for i,r in enumerate(cr) if r['amplitude']==1.5]
fig,axs=plt.subplots(2,2,figsize=(7,4.0),layout='constrained')
z=cp['proxy_objective_grid'][1]
im=axs[0,0].pcolormesh(cp['grid_C'],cp['grid_xi'],z.T,shading='auto',cmap='viridis')
for i,c,mark,lbl in zip(main,[GRAY,TEAL],['o','x'],['SSFM 设计','代理加精修']):
 pp=cr[i]['estimated_params'];axs[0,0].scatter(pp[1],pp[2],c=c,marker=mark,s=42,linewidths=1.7,label=lbl,edgecolors='white' if mark=='o' else None)
axs[0,0].set(xlabel='初始啁啾 C',ylabel='传播距离 ξ');title(axs[0,0],'a  A = 1.5 的代理目标函数')
fig.colorbar(im,ax=axs[0,0],fraction=.035,pad=.02);axs[0,0].legend(frameon=False,fontsize=6.8,loc='upper right',labelcolor='white')
mask2=abs(cp['tau'])<=3
axs[0,1].plot(cp['tau'][mask2],abs(cp['inputs'][main[0],mask2])**2,'--',color=NAVY,label='输入')
for i,c,label in zip(main,[GRAY,TEAL],['SSFM 设计回验','代理加精修回验']):axs[0,1].plot(cp['tau'][mask2],abs(cp['outputs'][i,mask2])**2,color=c,label=label,ls='-' if c==TEAL else ':')
axs[0,1].axvspan(-1,1,color=TEAL,alpha=.05);axs[0,1].set(xlabel='归一化时间 τ',ylabel='强度 |u|²');title(axs[0,1],'b  高精度回验波形');grid(axs[0,1]);axs[0,1].legend(frameon=False,fontsize=6.8)
for method,c,label in [('ssfm100_nm4',GRAY,'SSFM 设计'),('proxy_lbfgs4_refine100',TEAL,'代理加精修')]:
 rr=[r for r in cr if r['method']==method];axs[1,0].plot([r['amplitude'] for r in rr],[r['verified']['rms_compression_factor'] for r in rr],'-o',color=c,label=label,ms=4)
axs[1,0].axhline(1,color=GRAY,ls=':',lw=.8);axs[1,0].set(xlabel='固定输入振幅 A',ylabel='RMS 压缩比',xticks=[1.2,1.5,1.8]);title(axs[1,0],'c  三个预定振幅的压缩效果');grid(axs[1,0]);axs[1,0].legend(frameon=False,fontsize=6.8)
rv=[]
for i in range(6):
 arr=cp['robust_outputs'][i];intensity=abs(arr)**2;energy=intensity.sum(1);cent=(intensity*cp['tau']).sum(1)/energy
 rms=np.sqrt((intensity*(cp['tau'][None,:]-cent[:,None])**2).sum(1)/energy);rv.append(comp['protocol']['input_rms']/rms)
bp=axs[1,1].boxplot(rv,patch_artist=True,widths=.55,showfliers=True,flierprops={'markersize':2})
for i,b in enumerate(bp['boxes']):b.set_facecolor([GRAY,TEAL][i%2]);b.set_alpha(.7)
axs[1,1].set(xticks=[1.5,3.5,5.5],xticklabels=['A=1.2','A=1.5','A=1.8'],ylabel='扰动后的 RMS 压缩比');title(axs[1,1],'d  1% 参数范围扰动  每组32次');axs[1,1].grid(axis='y',alpha=.6)
save(fig,'05_compression')

# Figure 6: error sources, difficult regions and extrapolation limits.
an=read('v3_analysis');general=read('generalization')
fig,axs=plt.subplots(2,2,figsize=(7,3.65),layout='constrained')
x=np.arange(2);width=.32
flo=[an['models'][m]['oracle']['mean']*100 for m in ['direct_0','hybrid_0']]
actual=[an['models'][m]['actual']['mean']*100 for m in ['direct_0','hybrid_0']]
axs[0,0].bar(x-width/2,flo,width,color=TEAL,label='POD 表示下限');axs[0,0].bar(x+width/2,actual,width,color=NAVY,label='实际预测')
axs[0,0].set(xticks=x,xticklabels=['直接代理','混合代理'],yscale='log',ylabel='平均相对误差 / %',ylim=(.0008,9));title(axs[0,0],'a  表示与预测误差');axs[0,0].legend(frameon=False,fontsize=6.7);axs[0,0].grid(axis='y',alpha=.6)
for j in range(2):
 for offset,v in [(-width/2,flo[j]),(width/2,actual[j])]:axs[0,0].text(j+offset,v*1.15,f'{v:.3g}',ha='center',fontsize=7)
p=data['params'];im=axs[0,1].scatter(p[:,0],p[:,2],c=data['hybrid_0_error']*100,s=9,cmap='magma',norm=LogNorm(vmin=.03,vmax=30),alpha=.85)
axs[0,1].set(xlabel='振幅 A',ylabel='距离 ξ');title(axs[0,1],'b  混合代理的误差分布')
cb=fig.colorbar(im,ax=axs[0,1],fraction=.04,pad=.02);cb.set_label('相对误差 / %',size=7)
regions=['test_new','ood_amp','ood_dist','ood_chirp','ood_joint'];x=np.arange(5)
for offset,model,c,label in [(-.17,'direct_0',NAVY,'直接'),(.17,'hybrid_0',ORANGE,'混合')]:
 vals=[general[k][model]['field']['mean']*100 for k in regions];axs[1,0].bar(x+offset,vals,.32,color=c,label=label)
axs[1,0].set(xticks=x,xticklabels=['域内','振幅','距离','啁啾','联合'],yscale='log',ylabel='平均相对误差 / %');title(axs[1,0],'c  四类训练域外测试');axs[1,0].legend(frameon=False,ncol=2,fontsize=7);axs[1,0].grid(axis='y',alpha=.6)
f=data['hybrid_0_floor']*100;e=data['hybrid_0_error']*100
axs[1,1].scatter(f,e,s=9,c=ORANGE,alpha=.6);lo=min(f.min(),e.min());hi=max(e.max(),f.max());axs[1,1].plot([lo,hi],[lo,hi],ls='--',color=GRAY,lw=.8)
axs[1,1].set(xscale='log',yscale='log',xlabel='混合 POD 表示下限 / %',ylabel='混合实际误差 / %');title(axs[1,1],'d  逐样本误差与表示下限');grid(axs[1,1]);save(fig,'06_diagnosis')
print('Saved 6 composite figures in',F)
