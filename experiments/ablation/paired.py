from pathlib import Path
import json,sys,hashlib
import numpy as np
W=Path(__file__).resolve().parent
B=2500
P='mean_roc_tpr_fpr_0_to_5pct'
T='tpr@0.05'
def stats(pair,counts):
 p,q=map(np.asarray,pair)
 order=np.argsort(-q)
 vals=-q[order]
 lo,hi=(np.searchsorted(vals,-p,side=side) for side in ('left','right'))
 cum=np.pad(np.cumsum(counts[:,order],axis=1,dtype=np.int32),((0,0),(1,0)))
 total=cum[:,[-1]]
 a=cum[:,lo];b=cum[:,hi]
 width=b-a
 budget=total*.05
 left=np.maximum(budget-a,0)
 partial=np.minimum(left,width)
 # Area under the linear ROC segment inside [0,.05] for each positive.
 t=np.where(width>0,partial/np.maximum(1,width),left>0)
 area=left-partial+t*partial*.5
 return np.stack([(area*counts).sum(1)/(total*budget).ravel(),(t*counts).sum(1)/total.ravel()],axis=1)
def process(path):
 result=json.loads(path.read_text());ids=result['ids'];n=len(ids)
 seed=int(hashlib.sha256(('|'.join(ids)+'dsw20261212').encode()).hexdigest()[:8],16)
 rng=np.random.default_rng(seed)
 counts=rng.multinomial(n,np.full(n,1/n),size=B).astype(np.int16)
 counts=np.vstack([np.ones(n,dtype=np.int16),counts])
 ref='candidate' if result['tag'] in ('gen','main') else 'full'
 scores={}
 for m,v in result['pairs'].items():
  scores[m]=stats(v,counts)
  np.testing.assert_allclose(scores[m][0],[result['metrics'][m][P],result['metrics'][m][T]],atol=1e-9,err_msg=path.name+'/'+m)
 def ci(x):
  return np.quantile(x[1:],[.025,.975],axis=0).T.tolist()
 result.pop('pairs')
 result.pop('ids');result.pop('lengths')
 result.update(n=n,B=B,seed=seed,base=ref,ci={m:ci(v) for m,v in scores.items()},delta_ci={m:ci(scores[ref]-v) for m,v in scores.items()})
 return result
if __name__=='__main__':
 for pattern in sys.argv[1:]:
  for path in sorted(W.glob(pattern+'_*.json')):
   out=W/('ci-'+path.name)
   if out.is_file() and out.stat().st_mtime>path.stat().st_mtime:continue
   data=process(path)
   out.write_text(json.dumps(data))
   print(path.name,flush=True)
