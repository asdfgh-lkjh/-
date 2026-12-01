"""Read-only diagnosis of frozen models and a physical propagation illustration."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import json
import numpy as np
import study

R=study.RES
d=study.load('test_new');p=d['params'];u=d['u'];s=study.scale(p)
out={'n':len(p),'definition':'normalized squared field error = orthogonal POD truncation + in-subspace prediction error; using test labels for diagnosis only','models':{}}
arrays={'params':p,'true':u,'tau':study.TAU}
for tag,k in [('direct_0',0),('hybrid_0',20)]:
    z=np.load(study.DATA/f'latent_{k}.npz');b=z['basis'].astype('float64');mu=z['mean'].astype('float64')
    # Float64 orthonormalization removes float32 PCA orthogonality roundoff.
    q,_=np.linalg.qr(b)
    coarse=study.solve(p,k) if k else np.zeros_like(u)
    y=study.pack((u-coarse)/s[:,None]).astype('float64')
    pred=study.Predictor(tag)(p)
    yp=study.pack((pred-coarse)/s[:,None]).astype('float64')
    ctr=y-mu;projection=ctr@q@q.T+mu
    trunc=(y-projection);coeff=(yp-projection)
    floor=np.linalg.norm(trunc,axis=1)
    fit=np.linalg.norm(coeff,axis=1)
    actual=study.rel(pred,u)
    norm_ratio=np.linalg.norm(u,axis=1)/s
    floor/=norm_ratio;fit/=norm_ratio
    discrepancy=np.max(abs(actual**2-floor**2-fit**2))
    assert discrepancy<1e-6
    top=np.argsort(actual)[-8:]
    out['models'][tag]={'oracle':study.stats(floor),'coefficient':study.stats(fit),'actual':study.stats(actual),'decomposition_squared_max_gap':float(discrepancy),'worst8_indices':top.tolist(),'worst8_truncation_squared_fraction':(floor[top]**2/actual[top]**2).tolist()}
    arrays[tag+'_pred']=pred;arrays[tag+'_floor']=floor;arrays[tag+'_fit']=fit;arrays[tag+'_error']=actual
zaxis=np.linspace(0,4,101)
pp=np.column_stack([np.full(len(zaxis),1.5),np.zeros(len(zaxis)),zaxis])
evolution=study.solve(pp,2000)
arrays.update(evolution=evolution,evolution_z=zaxis,evolution_params=pp)
out['illustration']={'A':1.5,'C':0,'xi':[0,4],'steps':2000,'purpose':'physical illustration only; no performance statistic'}
(R/'v3_analysis.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
np.savez_compressed(R/'v3_analysis.npz',**arrays)
print(json.dumps(out,ensure_ascii=False,indent=2))
