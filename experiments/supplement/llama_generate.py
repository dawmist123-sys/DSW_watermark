"""Direct DSW transfer with a common Llama 3.1 8B Instruct checkpoint."""
import argparse
import json
from time import perf_counter
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluation import MAIN, ROOT
from iterate_fragment_embedding import group_ids
from optimize_watermark_embedding import generate_variant, green_ids
from run_dualguard_adapter import DualGuard
from run_multicondition_watermark import read, write_rows
from run_textseal_crop_comparison import generate_copula, load_reference
from run_watermark_crop_experiment import generate

SYSTEM = "You continue English encyclopedia passages. Return only the continuation without a preface."
PREFIX = "Continue this passage in its existing style.\n\n"
METHODS = ("clean","published_ndsw","automark","textseal2","dualguard")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("smoke","llama"))
    parser.add_argument("--batch",type=int,default=8)
    args=parser.parse_args()
    torch.set_num_threads(1)
    out=ROOT/args.stage
    out.mkdir(exist_ok=True)
    ckpt=ROOT/"llama31"
    tok=AutoTokenizer.from_pretrained(ckpt,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(ckpt,dtype=torch.float16,
                                               device_map={"":0},local_files_only=True).eval()
    ref=MAIN/"test"
    settings=json.loads((ref/"settings.json").read_text())
    parent=json.loads((Path(settings["source"])/"settings.json").read_text())
    opt=AutoTokenizer.from_pretrained(settings["model"],local_files_only=True)
    rows=read(ref/"prompt_manifest.jsonl")
    if args.stage == "smoke":
        rows=[r for r in rows if r["split"]=="calibration"][:32]+[r for r in rows if r["split"]=="test"][:12]
    print("Llama CUDA memory bytes free/total",torch.cuda.mem_get_info(),flush=True)
    for row in rows:
        passage=opt.decode(row["ids"],skip_special_tokens=True,clean_up_tokenization_spaces=False)
        messages=[{"role":"system","content":SYSTEM},{"role":"user","content":PREFIX+passage}]
        row["ids"]=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                           date_string="Dec 09 2026",return_dict=False)
    write_rows(out/"prompt_manifest.jsonl",rows)
    seed = 7293182
    model_settings = {**settings,"seed":seed,"model":str(ckpt),"keys":[seed+383007,seed+395352],
                      "green_key":f"multi-{seed}", "model_repo":"unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
                      "weight_precision":"4-bit bitsandbytes", "template_system":SYSTEM,
                      "template_user_prefix":PREFIX,"template_date":"Dec 09 2026",
                      "batch_size":args.batch, "prompt_length_bucketing":True,
                      "editor": "assets/qwen"}
    (out/"settings.json").write_text(json.dumps(model_settings,indent=2)+"\n")
    special=sorted(set(tok.all_special_ids) | set(range(len(tok),model.config.vocab_size)))
    vocab=model.config.vocab_size
    key_pair=model_settings["keys"]
    green_canonical=torch.zeros(vocab,device=model.device,dtype=torch.bool)
    green_canonical[list(green_ids(tok,vocab,model_settings["green_key"],True))]=True
    green_raw=torch.zeros_like(green_canonical)
    green_raw[list(green_ids(tok,vocab,model_settings["green_key"],False))]=True
    grouped=torch.as_tensor(group_ids(tok,vocab),device=model.device)
    ops=load_reference(Path(parent["reference"]))
    cases, calibration = ([r for r in rows if r["split"]==kind] for kind in ("test","calibration"))
    dualguard=None
    timing=out/"generation-timings.json"
    timings=json.loads(timing.read_text()) if timing.exists() else {}
    for method in ("calibration", *METHODS):
        destination=out/f"{method}.jsonl"
        documents=calibration if method=="calibration" else cases
        if destination.exists():
            assert [r["article"] for r in read(destination)]==[r["article"] for r in documents]
            continue
        if method=="dualguard":
            torch.cuda.empty_cache()
            dualguard=DualGuard(tok,vocab,key_pair[0],short_batch=128,prefix_batch=32)
        started=perf_counter()
        print("Llama",args.stage,method,len(documents),flush=True)
        buckets=defaultdict(list)
        for row in documents:
            buckets[len(row["ids"])].append(row)
        outputs={}
        for width,batch in sorted(buckets.items()):
            sample_seed=seed+3+1009*width+(1 if method=="calibration" else 0)
            if method in ("clean","calibration"):
                values=generate(model,batch,green_raw,special,"clean",0,args.batch,sample_seed)
            elif method=="published_ndsw":
                values=generate_variant(model,batch,green_canonical,special,key_pair,ops[2],
                                        (1.6,False,True),args.batch,sample_seed,context_ids=grouped)
            elif method=="dualguard":
                values=dualguard.generate(model,batch,args.batch,sample_seed,special)
            else:
                keys=key_pair if method=="textseal2" else key_pair[:1]
                values=generate_copula(model,batch,green_raw,special,args.batch,sample_seed,keys,ops,.98,
                                       skip_repeats=True)
            outputs.update({r["article"]:r for r in values})
        assert len(outputs)==len(documents)
        write_rows(destination,[outputs[r["article"]] for r in documents])
        timings[method]={"seconds":perf_counter()-started,"articles":len(documents)}
        timing.write_text(json.dumps(timings,indent=2))
    print("Llama generation completed",args.stage,flush=True)


if __name__=="__main__":
    main()
