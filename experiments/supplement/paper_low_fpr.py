"""Held-out large null panels for fixed-threshold source attribution."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from check_watermark_human_null import human_articles
from evaluate_watermark_attacks import encode
from evaluate_watermark_opt_natural import read_groups
from evaluate_watermark_optimization import edited_corpus
from evaluation import ROOT, MAIN, environment, binomial, scorers
from iterate_fragment_embedding import group_ids
from optimize_watermark_embedding import generate_variant, green_ids
from run_multicondition_watermark import read, write_rows
from run_textseal_crop_comparison import load_reference
from run_watermark_crop_experiment import generate, read_articles

N_NULL=1160
N_OTHER=240
SEED=3297617
MAIN=ROOT.parent/"fresh-evaluation/benchmark"
OUT=ROOT/"large-nulls"


def prepare(env):
    settings,parent,tok,vocab,cal,native,green,mapping=env
    manifests=[p for p in sorted(Path(".").glob("**/prompt_manifest.jsonl")) if not p.is_relative_to(OUT)]
    exclusion=[x for p in manifests for x in read(p)]
    source=Path(parent["source"])
    OUT.mkdir(exist_ok=True)
    manifest=OUT/"prompt_manifest.jsonl"
    if manifest.exists():
        cases=read(manifest)
    else:
        cases=read_articles(source,N_NULL,tok,SEED,exclusion)
        write_rows(manifest,cases)
    human=OUT/"human.jsonl"
    if not human.exists():
        used={x["article"] for x in exclusion+cases}
        write_rows(human,human_articles(source,tok,used,N_NULL))
    (OUT/"settings.json").write_text(json.dumps({"generator":settings["model"],"sampler_seed":SEED,
        "model_null_requested":N_NULL,"human_null_requested":N_NULL,"other_key_requested":N_OTHER,
        "ignored_manifests":[str(p) for p in manifests],"other_key_id":"C"},indent=2))
    model=AutoModelForCausalLM.from_pretrained(settings["model"],dtype=torch.float16,local_files_only=True).to("cuda").eval()
    special=sorted(set(tok.all_special_ids)|set(range(len(tok),vocab)))
    mask=torch.zeros(vocab,device=model.device,dtype=torch.bool)
    mask[list(green_ids(tok,vocab,f"multi-{SEED}",True))]=True
    if not (OUT/"model_null.jsonl").exists():
        write_rows(OUT/"model_null.jsonl",generate(model,cases,mask,special,"clean",0,20,SEED+3))
    if not (OUT/"other_key.jsonl").exists():
        mapping=torch.as_tensor(mapping,device=model.device)
        race=load_reference(Path(parent["reference"]))[2]
        other=generate_variant(model,cases[:N_OTHER],mask,special,[SEED+383007,SEED+395352],race,
                               (1.6,False,True),20,SEED+3,context_ids=mapping)
        write_rows(OUT/"other_key.jsonl",other)
    print("Large negative panels generated",flush=True)


def evaluate(env):
    settings,parent,tok,vocab,cal,*_=env
    negative=read_groups(OUT/"edited/paraphrase.jsonl")
    original_cal=read_groups(MAIN/"editor-calibration/paraphrase.jsonl")["clean"]
    precise=json.loads((ROOT.parent/"fresh-evaluation/item-scores.json").read_text())
    results={}
    for n in (30,50):
        fn=scorers(env,n)["full"]
        crop=edited_corpus(cal[len(cal)//3:],n,"crop",settings["seed"]+320,tok)
        original_scores=precise["conditions"][f"paraphrase/{n}"]["scores"]["candidate"]
        pos=np.array(original_scores["positive"])
        refs={"crop_calibration":fn(crop), "edit_calibration":fn([r["ids"][:n] for r in original_cal.values() if len(r["ids"])>=n])}
        results[str(n)]={}
        panels=dict(negative)
        for source in ("model_null","human","other_key"):
            rows=read(OUT/f"{source}.jsonl")
            cropped=edited_corpus(rows,n,"crop",settings["seed"]+320,tok)
            panels[source+"_raw_crop"]={r["article"]:{"article":r["article"],"ids":doc}
                                        for r,doc in zip(rows,cropped)}
        for source,rows in panels.items():
            selected=[r for r in rows.values() if len(r["ids"])>=n]
            encoded=[(r,encode(tok,r["ids"][:n])[:n]) for r in selected]
            eligible=[(r,doc) for r,doc in encoded if len(doc)>=n-5]
            selected,docs=map(list,zip(*eligible))
            scores=fn(docs)
            estimates={}
            for policy,values in refs.items():
                values=sorted(values,reverse=True)
                method={}
                for a in (.01,.05):
                    threshold=values[int(a*len(values))]
                    method[str(a)]={"threshold":threshold,"calibration_articles":len(values),
                                    "fpr":binomial(scores,threshold),"tpr":binomial(pos,threshold)}
                estimates[policy]=method
            results[str(n)][source]={"requested":len(rows),"eligible":len(docs),
                "article_ids":[r["article"] for r in selected],"scores":scores.tolist(),"fixed":estimates}
        print("Low FPR",n,{k:v["eligible"] for k,v in results[str(n)].items()},flush=True)
    (ROOT/"large-null-results.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("prepare","evaluate"))
    args=parser.parse_args()
    torch.set_num_threads(1)
    env=environment(MAIN/"test")
    (prepare if args.stage=="prepare" else evaluate)(env)
