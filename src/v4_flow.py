"""Implementation diagram with explicit offline and online stages."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
F=Path(__file__).resolve().parent.parent/'figures'/'v4';F.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'svg.fonttype':'none','savefig.dpi':330})
NAVY='#1B3652';TEAL='#00838A';GRAY='#7B8795'
fig,ax=plt.subplots(figsize=(7,2.1));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
def box(x,y,w,h,t,c):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.008,rounding_size=.012',facecolor='#F5F8FA',edgecolor=c,lw=.85))
 ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=8.2,color=c)
def arrow(a,b,c=GRAY):ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','color':c,'lw':1})
ax.text(.005,.96,'a  离线阶段  学习并冻结预测模型',fontsize=9.5,weight='bold',va='top')
ax.text(.005,.48,'b  在线阶段  搜索参数并回验候选',fontsize=9.5,weight='bold',va='top')
xs=[.015,.265,.515,.765];w=.218;h=.235
top=['SSFM 生成样本\n参数 p 与复场标签','训练集拟合 POD\n均值 μ 与基底 B','MLP 学习系数\n验证集选择检查点','冻结部署模型\n预定随机种子 0']
bottom=['设定设计目标\n目标复场或压缩指标','有界多起点搜索\n迭代更新设计参数','代理计算目标\n可选输入自动梯度','4000步 SSFM 回验\n报告误差或脉宽']
for y,texts,c in [(.64,top,NAVY),(.15,bottom,TEAL)]:
 for x,t in zip(xs,texts):box(x,y,w,h,t,c)
 for i in range(3):arrow((xs[i]+w+.008,y+h/2),(xs[i+1]-.008,y+h/2))
# Gradient/score feedback to the parameter optimizer; explicitly close the loop.
ax.annotate('',xy=(.38,.135),xytext=(.62,.135),arrowprops={'arrowstyle':'->','color':TEAL,'lw':.9,'connectionstyle':'arc3,rad=-.12'})
ax.text(.50,.008,'目标值与梯度反馈',ha='center',va='bottom',fontsize=7.5,color=TEAL)
fig.subplots_adjust(left=.008,right=.995,bottom=.04,top=.99)
for ext in ['png','svg']:fig.savefig(F/('02_method.'+ext),bbox_inches='tight',pad_inches=.04)
print(F/'02_method.png')
