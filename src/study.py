"""Reproducible v2 experiment. Original files remain unchanged.
CPU: python -u src/study.py prepare|train|evaluate|inverse
All new testing uses frozen independent seeds. Test results never select models.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
import sys,json,time,platform,copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.optimize import minimize
from scipy.interpolate import RegularGridInterpolator
from nlse import make_tau,make_omega,sech_pulse,ssfm_batch_fast,validate
ROOT=Path(__file__).resolve().parent.parent
OLD=ROOT/'baseline'
DATA=ROOT/'data'; RES=ROOT/'results'
torch.set_num_threads(2)
TAU=make_tau(); OMG=make_omega(); K=64
BOUNDS=np.array([[.5,2.],[-.5,.5],[.5,4.]])
def save(name,obj):
 (RES/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def read(name):return json.loads((RES/(name+'.json')).read_text(encoding='utf-8'))
def pulses(p):return np.stack([sech_pulse(TAU,a,c) for a,c in p[:,:2]])
def solve(p,steps=2000,batch=32):
 u0=pulses(p);out=[]
 for s in range(0,len(p),batch):out.append(ssfm_batch_fast(u0[s:s+batch],p[s:s+batch,2],steps,OMG))
 return np.concatenate(out)
def rel(p,t):return np.sqrt(np.sum(abs(p-t)**2,axis=-1)/np.sum(abs(t)**2,axis=-1))
def pack(u):return np.concatenate([u.real,u.imag],axis=-1).astype('float32')
def unpack(u):return u[:,:1024]+1j*u[:,1024:]
def scale(p):return np.linalg.norm(pulses(p),axis=-1)
def normp(p):return ((p-BOUNDS[:,0])/(BOUNDS[:,1]-BOUNDS[:,0])*2-1).astype('float32')
def load(name):
 p=DATA/(name+'.npz')
 if not p.exists():p=OLD/'03_实验数据'/(name+'.npz')
 return dict(np.load(p))
def sample(n,bounds,seed):
 rng=np.random.default_rng(seed);z=np.empty((n,3))
 for j,(lo,hi) in enumerate(bounds):z[:,j]=lo+(hi-lo)*(rng.permutation(n)+rng.random(n))/n
 return z
def stats(e):return {'mean':float(np.mean(e)),'median':float(np.median(e)),'p90':float(np.quantile(e,.9)),'max':float(np.max(e))}
def prepare():
 env={'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':'AMD Ryzen 5 5600H','threads':2,'device':'CPU','seed_policy':'train seeds 0,1,2; new tests 7101-7105; inverse 7200','k':K,'bounds':BOUNDS.tolist()}
 save('environment',env);v=validate(False);assert v['all_passed'];assert v['nonlinear_exact_err']<1e-10;save('solver_validation',v)
 # Grid convergence on explicit corner cases: retain physical window and align grids.
 cases=np.array([[1,0,4],[2,.5,4],[3,.5,4],[2,-.5,6],[3,.8,6]])
 a=solve(cases,4000);b=solve(cases,8000)
 tau2=make_tau(2048,40);w2=make_omega(2048,40)
 init2=np.stack([sech_pulse(tau2,x,y) for x,y in cases[:,:2]])
 fine=ssfm_batch_fast(init2,cases[:,2],8000,w2)[:,::2]
 save('reference_check',{'params':cases.tolist(),'step4000_vs8000':rel(a,b).tolist(),'grid1024_vs2048':rel(b,fine).tolist()})
 tests={'test_new':(384,BOUNDS,7101),'ood_amp':(128,[[2.5,3],[-.5,.5],[.5,4]],7102),'ood_dist':(128,[[.5,2],[-.5,.5],[4.5,6]],7103),'ood_chirp':(128,[[.5,2],[.65,1],[.5,4]],7104),'ood_joint':(128,[[2.5,3],[.65,1],[4.5,6]],7105)}
 for name,(n,bounds,seed) in tests.items():
  t=time.perf_counter();p=sample(n,bounds,seed);u=solve(p,4000);np.savez_compressed(DATA/(name+'.npz'),params=p,u=u,u0=pulses(p));print('DATA',name,n,round(time.perf_counter()-t,1),flush=True)
 # Basis and all transformations fit on training data only.
 for steps in [0,5,10,20]:
  t=time.perf_counter();ds={}
  for split in ['train','val']:
   d=load(split);p=d['params'];s=scale(p);co=solve(p,steps) if steps else np.zeros_like(d['u']);y=pack((d['u']-co)/s[:,None]);ds[split]=(p,y)
  Y=torch.from_numpy(ds['train'][1]);mu=Y.mean(0);torch.manual_seed(991)
  _,_,V=torch.pca_lowrank(Y-mu,q=K+8,center=False,niter=3);basis=V[:,:K].contiguous()
  result={'mean':mu.numpy(),'basis':basis.numpy()}
  for split,(p,y) in ds.items():result[split+'_p']=p;result[split+'_c']=(torch.from_numpy(y)-mu).matmul(basis).numpy();result[split+'_floor']=np.linalg.norm(y-(result[split+'_c']@basis.numpy().T+mu.numpy()),axis=1)
  np.savez_compressed(DATA/f'latent_{steps}.npz',**result);print('LATENT',steps,'val floor',np.mean(result['val_floor']),'seconds',time.perf_counter()-t,flush=True)
def refine_tests():
 # Numerical audit, before any test predictions: avoid unresolved high-A regime.
 tests={'ood_amp':([[2.1,2.3],[-.5,.5],[.5,4]],7102),'ood_dist':([[.5,2],[-.5,.5],[4.5,6]],7103),'ood_chirp':([[.5,2],[.65,1],[.5,4]],7104),'ood_joint':([[2.1,2.3],[.65,.8],[4.5,5.5]],7105)}
 tt=make_tau(2048,40);ww=make_omega(2048,40);meta={}
 for name,(bounds,seed) in tests.items():
  p=sample(128,bounds,seed);out=[];t=time.perf_counter()
  for s in range(0,len(p),16):
   q=p[s:s+16];init=np.stack([sech_pulse(tt,a,c) for a,c in q[:,:2]]);out.append(ssfm_batch_fast(init,q[:,2],8000,ww)[:,::2])
  u=np.concatenate(out);np.savez_compressed(DATA/(name+'.npz'),params=p,u=u,u0=pulses(p));meta[name]={'n':128,'bounds':bounds,'seed':seed,'reference_grid':2048,'reference_steps':8000,'seconds':time.perf_counter()-t};print('REFINED',name,flush=True)
 # Worst-case corners for adopted domains, doubled time resolution and steps.
 p=np.array([[2.3,.5,4],[2,.5,6],[2,1,4],[2.3,.8,5.5]])
 def finer(grid,steps):
  tt=make_tau(grid,40);ww=make_omega(grid,40);init=np.stack([sech_pulse(tt,a,c) for a,c in p[:,:2]]);return ssfm_batch_fast(init,p[:,2],steps,ww)[:,::(grid//1024)]
 a=finer(2048,8000);b=finer(2048,16000);c=finer(4096,16000)
 save('refined_reference',{'datasets':meta,'corners':p.tolist(),'step_error':rel(a,b).tolist(),'grid_error':rel(b,c).tolist()})
class Net(nn.Module):
 def __init__(self,hidden=128,depth=3):
  super().__init__();layers=[nn.Linear(3,hidden),nn.GELU()]
  for _ in range(depth-1):layers.extend([nn.Linear(hidden,hidden),nn.GELU()])
  layers.append(nn.Linear(hidden,K));self.net=nn.Sequential(*layers)
 def forward(self,x):return self.net(x)
def fit(steps,seed,epochs,tag,hidden=128,depth=3):
 z=dict(np.load(DATA/f'latent_{steps}.npz'));torch.manual_seed(seed);rng=np.random.default_rng(seed)
 net=Net(hidden,depth);opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=1e-5);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=2e-5)
 X=torch.from_numpy(normp(z['train_p']));Y=torch.from_numpy(z['train_c']);XV=torch.from_numpy(normp(z['val_p']));YV=torch.from_numpy(z['val_c']);floor=torch.from_numpy(z['val_floor'])
 best=float('inf');hist=[];start=time.perf_counter()
 for ep in range(epochs):
  net.train()
  for idx in np.array_split(rng.permutation(len(X)),max(1,len(X)//256)):
   pred=net(X[idx]);loss=((pred-Y[idx])**2).sum(1).mean();opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
  sched.step();net.eval()
  with torch.no_grad():v=torch.sqrt(((net(XV)-YV)**2).sum(1)+floor**2).mean().item()
  hist.append(v)
  if v<best:best=v;state=copy.deepcopy(net.state_dict());bestep=ep+1
  if (ep+1)%20==0:print('TRAIN',tag,ep+1,round(v,5),round(time.perf_counter()-start,1),flush=True)
 out={'tag':tag,'steps':steps,'seed':seed,'epochs':epochs,'best_val':best,'best_epoch':bestep,'seconds':time.perf_counter()-start,'n_params':sum(p.numel() for p in net.parameters()),'hidden':hidden,'depth':depth,'history':hist}
 torch.save({'state_dict':state,'steps':steps,'hidden':hidden,'depth':depth},RES/(tag+'.pt'));save(tag,out);return out
def training():
 screen=[]
 for step in [5,10,20]:screen.append(fit(step,0,60,f'screen_{step}'))
 # Choose by validation error only; end-to-end cost is evaluated separately.
 chosen=min(screen,key=lambda r:r['best_val'])['steps'];save('selection',{'criterion':'minimum validation relative L2 after 60 epochs','screen':screen,'chosen_steps':chosen})
 for step,label in [(0,'direct'),(chosen,'hybrid')]:
  for seed in [0,1,2]:fit(step,seed,180,f'{label}_{seed}')
class Predictor:
 def __init__(self,tag):
  ck=torch.load(RES/(tag+'.pt'),weights_only=True);self.steps=ck['steps'];self.net=Net(ck['hidden'],ck.get('depth',3));self.net.load_state_dict(ck['state_dict']);self.net.eval();z=np.load(DATA/f'latent_{self.steps}.npz');self.mu=torch.from_numpy(z['mean']);self.basis=torch.from_numpy(z['basis']);self.tag=tag
 def __call__(self,p):
  p=np.atleast_2d(p)
  with torch.no_grad():a=(self.net(torch.from_numpy(normp(p)))@self.basis.T+self.mu).numpy()
  out=unpack(a)*scale(p)[:,None]
  if self.steps:out+=solve(p,self.steps)
  return out
def timed(fn,reps=12):
 for _ in range(3):fn()
 ts=[]
 for _ in range(reps):
  t=time.perf_counter();fn();ts.append((time.perf_counter()-t)*1000)
 return {'median_ms':float(np.median(ts)),'p90_ms':float(np.quantile(ts,.9))}
def ablation():
 out=[];d=load('test_new')
 for seed in [0,1,2]:
  row=fit(0,seed,180,f'shallow_{seed}',hidden=614,depth=1);pred=Predictor(f'shallow_{seed}')(d['params']);row['test']=stats(rel(pred,d['u']));out.append(row)
 save('depth_ablation',out)
def evaluate():
 d=load('test_new');p=d['params'];u=d['u'];rows=[];predictions={}
 for tag in ['direct_0','direct_1','direct_2','hybrid_0','hybrid_1','hybrid_2']:
  fn=Predictor(tag);pred=fn(p);predictions[tag]=pred;row={'method':tag,**stats(rel(pred,u)),**timed(lambda:fn(p[:1])),'batch64_ms':timed(lambda:fn(p[:64]))['median_ms']};rows.append(row);print('EVAL',row,flush=True)
 for step in [5,10,20,50,100,200,500,1000]:
  fn=lambda pp:solve(pp,step);pred=fn(p);row={'method':f'SSFM_{step}',**stats(rel(pred,u)),**timed(lambda:fn(p[:1]),7),'batch64_ms':timed(lambda:fn(p[:64]),5)['median_ms']};rows.append(row);print('EVAL',row,flush=True)
 # Identical POD decoder and quadratic regression isolate nonlinear learning.
 for step,label in [(0,'POD_poly'),(read('selection')['chosen_steps'],'hybrid_poly')]:
  z=np.load(DATA/f'latent_{step}.npz')
  def feat(pp):
   q=normp(pp);return np.column_stack([np.ones(len(q)),q]+[q[:,i]*q[:,j] for i in range(3) for j in range(i,3)])
  F=feat(z['train_p']);coef=np.linalg.lstsq(F,z['train_c'],rcond=None)[0]
  def fn(pp):
   out=unpack(feat(pp)@coef@z['basis'].T+z['mean'])*scale(pp)[:,None]
   return out+solve(pp,step) if step else out
  pred=fn(p);rows.append({'method':label,**stats(rel(pred,u)),**timed(lambda:fn(p[:1]))})
 # Actual 3D LUT including chirp; its construction cost is included.
 grids=[np.linspace(a,b,12) for a,b in BOUNDS];gp=np.stack(np.meshgrid(*grids,indexing='ij'),axis=-1).reshape(-1,3);t=time.perf_counter();table=solve(gp,2000).reshape(12,12,12,1024);lut_secs=time.perf_counter()-t;lut=RegularGridInterpolator(grids,table);rows.append({'method':'LUT_12cubed',**stats(rel(lut(p),u)),**timed(lambda:lut(p[:1])),'build_s':lut_secs,'storage_bytes':table.nbytes})
 # Original convolutional model re-evaluated on new held-out data and same CPU.
 import importlib.util
 spec=importlib.util.spec_from_file_location('old_model',OLD/'04_源代码'/'model.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 ck=torch.load(OLD/'05_训练结果'/'model_final.pt',weights_only=True);cfg=ck['config'];net=mod.SurrogateNet(**{k:cfg[k] for k in ['width','n_blocks','kernel','use_fourier','use_params','modes']});net.load_state_dict(ck['state_dict']);net.eval()
 def oldfn(pp):
  init=pulses(pp);sc=np.linalg.norm(init,axis=1);v=init/sc[:,None];out=[]
  with torch.no_grad():
   for s in range(0,len(pp),32):
    y=net(torch.from_numpy(np.stack([v[s:s+32].real,v[s:s+32].imag],axis=1).astype('float32')),torch.tensor(pp[s:s+32],dtype=torch.float32)).numpy();out.append(y[:,0]+1j*y[:,1])
  return np.concatenate(out)*sc[:,None]
 rows.append({'method':'original_conv',**stats(rel(oldfn(p),u)),**timed(lambda:oldfn(p[:1]))});save('forward',rows)
 out={}
 for name in ['test_new','ood_amp','ood_dist','ood_chirp','ood_joint']:
  dd=load(name);out[name]={}
  for tag in ['direct_0','hybrid_0']:
   pred=Predictor(tag)(dd['params']);init=dd['u0'];energy=abs(np.sum(abs(pred)**2,1)-np.sum(abs(init)**2,1))/np.sum(abs(init)**2,1);intensity=np.linalg.norm(abs(pred)**2-abs(dd['u'])**2,axis=1)/np.linalg.norm(abs(dd['u'])**2,axis=1)
   out[name][tag]={'field':stats(rel(pred,dd['u'])),'energy':stats(energy),'intensity':stats(intensity)}
 save('generalization',out);np.savez_compressed(RES/'examples.npz',params=p,true=u,**predictions);print('EVALUATION DONE',flush=True)
def inverse():
 # Paired goals, bounds and starts; all solutions re-evaluated with 4000 steps.
 pp=sample(30,BOUNDS,7200);targets=solve(pp,4000);direct=Predictor('direct_0');hybrid=Predictor('hybrid_0');records=[]
 for task in ['field','intensity']:
  for i,(pt,target) in enumerate(zip(pp,targets)):
   def error(out):
    if task=='field':return float(np.sum(abs(out-target)**2)/np.sum(abs(target)**2))
    return float(np.sum((abs(out)**2-abs(target)**2)**2)/np.sum(abs(target)**4))
   for method,fn in [('SSFM100',lambda p:solve(p,100)),('direct',direct),('hybrid',hybrid),('direct_refine',direct)]:
    calls=[0]
    def obj(x):calls[0]+=1;return error(fn(np.asarray(x)[None,:])[0])
    t=time.perf_counter();x0=np.array([1.25,0,2.25]);simplex=np.vstack([x0,x0+np.diag(.1*(BOUNDS[:,1]-BOUNDS[:,0]))]);r=minimize(obj,x0,method='Nelder-Mead',bounds=BOUNDS,options={'maxfev':150 if method=='direct_refine' else 250,'initial_simplex':simplex,'xatol':1e-4,'fatol':1e-8})
    if method=='direct_refine':
     def fineobj(x):calls[0]+=1;return error(solve(np.asarray(x)[None,:],100)[0])
     simplex=np.clip(np.vstack([r.x,r.x+np.diag(.02*(BOUNDS[:,1]-BOUNDS[:,0]))]),BOUNDS[:,0],BOUNDS[:,1]);r=minimize(fineobj,r.x,method='Nelder-Mead',bounds=BOUNDS,options={'maxfev':100,'initial_simplex':simplex,'xatol':1e-4,'fatol':1e-8})
    search=time.perf_counter()-t;t=time.perf_counter();verified=error(solve(r.x[None,:],4000)[0]);verify=time.perf_counter()-t
    records.append({'task':task,'trial':i,'method':method,'true_params':pt.tolist(),'estimated_params':r.x.tolist(),'search_s':search,'verify_s':verify,'total_s':search+verify,'verified_rel':float(np.sqrt(verified)),'objective':float(r.fun),'calls':calls[0]})
   print('INVERSE',task,i+1,[(r['method'],round(r['verified_rel'],4),round(r['total_s'],2)) for r in records[-4:]],flush=True);save('inverse_raw',records)
 summary=[]
 for task in ['field','intensity']:
  for method in ['SSFM100','direct','hybrid','direct_refine']:
   rr=[r for r in records if r['task']==task and r['method']==method];e=np.array([r['verified_rel'] for r in rr]);summary.append({'task':task,'method':method,'n':len(rr),'mean_rel':float(e.mean()),'median_rel':float(np.median(e)),'success_5pct':float(np.mean(e<=.05)),'mean_s':float(np.mean([r['total_s'] for r in rr])),'median_s':float(np.median([r['total_s'] for r in rr]))})
 save('inverse_summary',summary)
if __name__=='__main__':globals()[sys.argv[1]]()
