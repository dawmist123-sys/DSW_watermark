import json,sys,os,time
from pathlib import Path
import numpy as np,torch
from evaluation import aligned,environment
from iterate_fragment_detector import SpanEvidence,design,original
from run_multicondition_watermark import read,score_ids
from compare_watermark_baselines_updated import summarize,quality
from evaluate_watermark_opt_natural import read_groups
from evaluate_watermark_optimization import edited_corpus,ATTACKS
from llama_paper_evaluate import groups_for_mechanical,REFERENCE,SOURCES
torch.set_num_threads(1)
W=Path(__file__).resolve().parent.relative_to(Path.cwd())
R=W.parent; S=R/'supplement'; F=R/'fresh-evaluation'; B=F/'benchmark'; L=S/'llama-full-dsw'
load=lambda p:json.loads(p.read_text())
def save(p,v):
 tmp=p.with_suffix('.tmp')
 tmp.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,default=lambda t:t.tolist()))
 tmp.replace(p)
P='mean_roc_tpr_fpr_0_to_5pct'
fit=load(Path('iteration8h-spans/development.json'))
fit=fit['fitted'][fit['selected']]
arms=['candidate','context_only','green_only','raw_context','short_only','long_only']
def build(env,n,raw=False):
 st,_,tok,vocab,cal,native,green,mapping=env
 if raw:mapping=None
 keys=st['keys']
 obj=SpanEvidence(tok,keys,green,native,cal,mapping)
 refdocs=edited_corpus(cal[:len(cal)//3],n,'crop',st['seed']+320,tok)
 ref=obj(refdocs)
 mu,sd=ref.mean(0),ref.std(0).clip(.05)
 ref=(ref-mu)/sd
 loc=lambda a:design(a,tuple(fit['columns']))@np.array(fit['weights'])
 long=lambda d:score_ids(d,keys[1:],green,native,context_ids=mapping)[:,0]
 norm=lambda a,r:(a-r.mean())/max(.05,r.std())
 lr=long(refdocs)
 def compute(d):
  a=(obj(d)-mu)/sd
  h=norm(original(a),original(ref))
  l=norm(loc(a),loc(ref))
  g=a[:,1]; short=a[:,3]; lng=norm(long(d),lr)
  out=dict(full=.8*h+.2*l,whole=h,local=l,green=g,short=short,long=lng,joint=a[:,0],context=np.maximum.reduce([a[:,0],a[:,2],short]),short_green=short+g,long_green=lng+g)
  for i in (2,4,6):out['whole'+str(i*10)]=(i/10)*h+(1-i/10)*l
  return out
 return compute
def record(tag,k,ids,docs,pairs):
 assert len(ids)==len(set(ids))==len(docs['clean']) and len(ids)>0
 for p,q in pairs.values():assert len(p)==len(q)==len(ids) and np.isfinite([p,q]).all()
 stats={m:summarize(p,q) for m,(p,q) in pairs.items()}
 print(tag,k,len(ids),{m:round(x[P]*100,2) for m,x in stats.items()},flush=True)
 save(W/(tag+'_'+k.replace('/','-')+'.json'),dict(tag=tag,condition=k,ids=ids,lengths=list(map(len,docs['clean'])),pairs=pairs,metrics=stats))
def branches(llama):
 tag='llama' if llama else 'opt'
 env=environment(REFERENCE if llama else B/'test')
 tok=env[2]; seed=env[0]['seed']+320
 if llama:
  strong=read_groups(L/'edited/paraphrase.jsonl')
  archived=load(L/'report.json')['conditions']
  src={m:read(L/'generated'/(m+'.jsonl')) for m in SOURCES}
  lite=read_groups(L/'edited/copyedit.jsonl')
 else:
  archived=load(F/'item-scores.json')['conditions']
  src={m:read(F/'confirmation/prepared'/(m+'.jsonl')) for m in ['candidate','clean']}
  g=read_groups(F/'confirmation/edits/paraphrase.jsonl')
  g['clean']=read_groups(B/'baseline-edited/paraphrase.jsonl')['clean']
 for n in (30,50,80):
  calc=build(env,n)
  for att in (('paraphrase','copyedit',*ATTACKS) if llama else ('paraphrase','crop')):
   k=f'{att}/{n}'
   if llama:
    t=strong if att=='paraphrase' else lite if att=='copyedit' else groups_for_mechanical(src,tok,n,att,seed)
    ids,d,_=aligned(t,n,tok,already_encoded=att in ATTACKS)
    assert ids==archived[k]['article_ids']
    expected=archived[k]['results']['dsw']
   else:
    row=archived[k];ids=row['article_ids'];expected=row['scores']['candidate']
    if att=='crop':d={m:edited_corpus(v,n,'crop',seed,tok) for m,v in src.items()}
    else:
     from evaluate_watermark_attacks import encode
     d={m:[encode(tok,g[m][a]['ids'][:n])[:z] for a,z in zip(ids,row['token_lengths'])] for m in src}
   pos=calc(d['dsw' if llama else 'candidate']);neg=calc(d['clean'])
   for val,side in [(pos,'positive'),(neg,'negative')]:
    np.testing.assert_allclose(val['full'],expected[side],atol=1e-7)
   record(tag,k,ids,d,{m:(v,neg[m]) for m,v in pos.items()})
