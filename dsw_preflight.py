from pathlib import Path
import json,sys,subprocess
root=Path("experiments")
supp=root/"supplement"
for f in [*Path('.').glob('*.py'),*root.rglob('*.py')]:
 if 'llama-deps' not in f.parts:compile(f.read_bytes(),str(f),'exec')
for f in [*Path('.').glob('*.sh'),*root.rglob('*.sh')]:
 subprocess.run(['bash','-n',str(f)],check=True)
def read(f):return json.loads(Path(f).read_text())
a=read('joint-feedback/settings.json')
if '--inputs-only' not in sys.argv: assert Path(a['source']).is_file()
if '--inputs-only' not in sys.argv: assert Path(a['reference']).is_dir()
fit=read("iteration8h-spans/development.json")
assert len(fit["fitted"][fit["selected"]]["weights"])==12
assert read('joint-dualga/metrics.json')['tuned_target']==.18
tests=[]
for d in [root/'fresh-evaluation/benchmark/test',Path("iteration8h/new-key/test")]:
 rows=[json.loads(l) for l in (d/'prompt_manifest.jsonl').read_text().splitlines()]
 assert len(rows)==720 and all(set(r)=={'ids','article','split'} for r in rows)
 x,y=[{r['article'] for r in rows if r['split']==tag} for tag in ['test','calibration']]
 assert len(x)==220 and len(y)==500 and not x&y
 tests.append(x)
assert not tests[0]&tests[1]
print("OK: scripts, configs, manifests",flush=True)
if "--inputs-only" in sys.argv: sys.exit(0)
import torch,gc
from transformers import AutoTokenizer,AutoModelForCausalLM
from run_textseal_crop_comparison import load_reference
from evaluation import scorers
from llama_full_generate import FINAL
from guarded_generation import candidate_guard
from llama_paper_evaluate import aligned
from run_optimization_baselines import extra_baselines
load_reference(Path(a["reference"]))
assert torch.cuda.is_available()
print("imports, cuda",torch.cuda.get_device_name(0),flush=True)
for path in [a["model"],'assets/qwen',str(supp/'llama31')]:
 t=AutoTokenizer.from_pretrained(path,local_files_only=True)
 if "--gpu" in sys.argv:
  model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.float16,device_map={'':0}).eval()
  with torch.inference_mode():
   assert torch.isfinite(model(**t("Test",return_tensors="pt").to("cuda")).logits).all()
  del model
  gc.collect()
  torch.cuda.empty_cache()
 print("OK",path,flush=True)
