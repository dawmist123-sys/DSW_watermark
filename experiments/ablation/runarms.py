from paper_core import *
def sources():
 src={m:read(W/'input'/(m+'.jsonl')) for m in ['clean']+arms}
 names=[x['article'] for x in src['clean']]
 assert len(names)==len(set(names))==220
 for m,g in src.items():
  assert [x['article'] for x in g]==names,m
  assert all(len(x['ids'])==200 for x in g),m
 return src
def validate():
 src=sources()
 from transformers import AutoTokenizer
 st=load(B/'test/settings.json')
 model=st.get('model',load(Path(st['source'])/'settings.json')['model'])
 tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
 cases=[v for v in read(B/'test/prompt_manifest.jsonl') if v['split']=='test']
 assert [x['article'] for x in cases]==[x['article'] for x in src['clean']]
 q=quality(src,tok,cases,'candidate')
 save(W/'quality.json',q)
 print('Quality OK')
def measure(stage):
 env=environment(B/'test'); src=sources(); tok=env[2]
 seed=env[0]['seed']+320
 if stage=='paraphrase':
  group=read_groups(W/'edited/paraphrase.jsonl')
  group['clean']=read_groups(B/'baseline-edited/paraphrase.jsonl')['clean']
  group['candidate']=read_groups(F/'confirmation/edits/paraphrase.jsonl')['candidate']
 elif stage=='copyedit':group=read_groups(W/'edited/copyedit.jsonl')
 if stage!='mechanical':
  assert load(W/'edited/settings.json')==load(F/'confirmation/edits/settings.json')
  assert set(group)==set(src)
  for m,rows in src.items():
   assert len(group[m])==220
   for row in rows:
    a=row['article']; seq=group[m][a]['source']
    assert any(row['ids'][j:j+len(seq)]==seq for j in range(len(row['ids'])-len(seq)+1))
 for n in [50,30,80]:
  normal=build(env,n);raw=build(env,n,True)
  for att in ATTACKS if stage=='mechanical' else [stage]:
   k=f'{att}/{n}'
   if att in ATTACKS:group=groups_for_mechanical(src,tok,n,att,seed)
   ids,d,info=aligned(group,n,tok,already_encoded=att in ATTACKS)
   if (W/('gen_'+k.replace('/','-')+'.json')).exists():continue
   ns=normal(d['clean']); nr=raw(d['clean'])
   vals={m:(raw if m=='raw_context' else normal)(d[m]) for m in arms}
   matches=dict(candidate='full',context_only='context',green_only='green',short_only='short_green',long_only='long_green',raw_context='full')
   pairs={}
   for m,t in matches.items():
    neg=nr if m=='raw_context' else ns
    pairs[m]=vals[m][t],neg[t]
    if t!='full':pairs[m+'_fixed']=vals[m]['full'],ns['full']
   record('gen',k,ids,d,pairs)
   record('branch',k,ids,d,{m:(v,ns[m]) for m,v in vals['candidate'].items()})
 print('Finished',stage)
