from pathlib import Path as P
import subprocess,tempfile,sys,shutil,json
r=P("experiments")
s=r/"supplement"
def call(*cmd):
 subprocess.run([sys.executable,*map(str,cmd)],check=True)
def subset(src,d):
 d.mkdir(parents=True)
 shutil.copy(src/'settings.json',d)
 rows=[json.loads(row) for row in (src/'prompt_manifest.jsonl').read_text().splitlines()]
 (d/'prompt_manifest.jsonl').write_text(''.join(json.dumps(x)+'\n' for t,n in [('calibration',1),('test',3)] for x in [a for a in rows if a['split']==t][:n]))
with tempfile.TemporaryDirectory() as tmp:
 t=P(tmp)
 if 'opt' in sys.argv:
  d=t/'test'
  subset(r/'fresh-evaluation/benchmark/test',d)
  call('optimize_watermark_embedding.py','--fresh','--resume','--out',d,'--names','canonical_guard','--count',3,'--calibration',1,'--seed',9632741)
  call(r/'guarded_generation.py',d,t/'opt',*'--min-relative-prob .000008 --guard-mix .25 --repeat-penalty 2.1 --bias .75 --rho .97 --short-power .65'.split())
  call('dsw_zero_strength.py',d,'--out',t/'marked','--strength',0,'--group-keys','context')
  for a in [t/'opt/survival_0_guarded_groups_context.jsonl',t/'marked/survival_0_groups_context.jsonl']:
   assert len(a.read_text().splitlines())==3
  print('OPT OK',flush=True)
 if 'llama' in sys.argv:
  subset(P('iteration8h/new-key/test'),t/'test')
  (t/'llama31').symlink_to((s/'llama31').resolve())
  call('-c',f'from pathlib import Path;import llama_generate as l;l.ROOT=l.MAIN=Path("{tmp}");l.METHODS=();l.main()','llama','--batch',8)
  call('-c',f'from pathlib import Path;import llama_full_generate as l;l.REFERENCE=Path("{tmp}/llama");l.SOURCES=("dsw",);l.main()',t/'generated','--smoke')
  assert len((t/'generated/dsw.jsonl').read_text().splitlines())==3
  print('LLAMA OK',flush=True)
