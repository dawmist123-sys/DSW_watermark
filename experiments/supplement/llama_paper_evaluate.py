"""Score all 39 conditions with a shared eligible cohort for each condition."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluate_watermark_attacks import SYNTHETIC, edit, encode, matched_tpr
from evaluate_watermark_opt_natural import read_groups
from evaluate_watermark_optimization import ATTACKS, edited_corpus
from evaluation import aligned, environment, score, scorers
from llama_full_generate import METHODS, REFERENCE, SOURCES
from run_dualguard_adapter import DualGuard
from run_multicondition_watermark import read, roc_areas, transformed

LENGTHS = (30,50,80)
ATTACK_NAMES = (*ATTACKS, "copyedit", "paraphrase")
PAUC = "mean_roc_tpr_fpr_0_to_5pct"
FAMILIES = {"crop":["crop"], "mechanical":[a for a in ATTACKS if a!="crop"],
            "copyedit":["copyedit"], "paraphrase":["paraphrase"]}


def groups_for_mechanical(sources, tokenizer, length, attack, seed):
    clean = sources["clean"]
    groups = {}
    for method, rows in sources.items():
        if method=="clean":
            docs=edited_corpus(clean,length,attack,seed,tokenizer)
        else:
            docs=[]
            for i,row in enumerate(rows):
                donor = clean[(i+1) % len(clean)]["ids"]
                ids = edit(row, donor, length, attack, tokenizer) if attack in SYNTHETIC else encode(
                    tokenizer, transformed(row, donor, length, attack, seed))
                docs.append(ids)
        groups[method]={row["article"]:{"ids":ids} for row, ids in zip(rows,docs)}
    return groups


def paired_delta(row, seed):
    usable = len(row["article_ids"])
    if usable < 2:
        return {}
    rng = np.random.default_rng(seed)
    draw = rng.integers(usable, size=(2500, usable))
    def draws(v):
        p,n=np.asarray(v["positive"]),np.asarray(v["negative"])
        auc=np.array([roc_areas(p[ix],n[ix])[PAUC] for ix in draw])
        return auc, matched_tpr(p[draw],n[draw],.05)
    first = row["results"]["dsw"]
    pa,pt=draws(first)
    differences={}
    for name, r in row["results"].items():
        if name=="dsw":
            continue
        qa,qt=draws(r)
        differences[name]=dict(pauc=first[PAUC]-r[PAUC],
                               pauc_ci95=np.quantile(pa-qa,[.025,.975]).tolist(),
                               tpr=first["tpr@0.05"]-r["tpr@0.05"],
                               tpr_ci95=np.quantile(pt-qt,[.025,.975]).tolist())
    return differences


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("work",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    work=args.work
    start=perf_counter()
    env=environment(REFERENCE)
    settings,_,tok,vocab,cal,*_=env
    seed=settings["seed"]+320
    sources={k:read(work/"generated"/f"{k}.jsonl") for k in SOURCES}
    ids=[r["article"] for r in sources["clean"]]
    assert len(ids)==220 and all([r["article"] for r in v]==ids for v in sources.values())
    assert set(ids).isdisjoint(r["article"] for r in cal)
    natural={name:read_groups(work/"edited"/f"{name}.jsonl") for name in ("copyedit", "paraphrase")}
    edited_null={name:read_groups(work/"editor-calibration"/f"{name}.jsonl")["clean"]
                 for name in natural}
    import random
    selected={ids[i] for i in random.Random(471040).sample(range(len(ids)),100)}
    for attack,g in natural.items():
        expected=selected if attack=="paraphrase" else set(ids)
        assert set(g)==set(SOURCES) and all(set(group)==expected for group in g.values())
    assert all(set(q).isdisjoint(ids) for q in edited_null.values())
    dualguard=DualGuard(tok,vocab,settings["keys"][0],short_batch=128,prefix_batch=32)
    result={}
    for length in LENGTHS:
        per_length=scorers(env,length)
        per_length["dsw"]=per_length["full"]
        per_length["dualguard"]=dualguard.score
        standard_null=edited_corpus(cal[len(cal)//3:],length,"crop",seed,tok)
        fixed_null={k:per_length[k](standard_null) for k in METHODS}
        for attack in ATTACK_NAMES:
            stage_start=perf_counter()
            preencoded = attack in ATTACKS
            groups=groups_for_mechanical(sources,tok,length,attack,seed) if preencoded else natural[attack]
            cohort,doc,coverage=aligned(groups,length,tok,already_encoded=preencoded)
            assert len(cohort)>0,(attack,length)
            controls=None if preencoded else [
                r["ids"][:length] for r in edited_null[attack].values() if len(r["ids"])>=length]
            metrics={}
            for name in METHODS:
                f=per_length[name]
                policy={"crop":fixed_null[name]}
                if controls:
                    policy["edit"]=f(controls)
                metrics[name]=score(f(doc[name]),f(doc["clean"]),policy)
                metrics[name]["calibration_scores"]={p:np.asarray(v).tolist() for p,v in policy.items()}
            result[f"{attack}/{length}"]={"article_ids":cohort,"coverage":coverage,
                                         "results":metrics,"elapsed_seconds":perf_counter()-stage_start}
            print("Scored",attack,length,len(cohort),flush=True)

    assert len(result)==39 and len(FAMILIES["mechanical"])==10
    macro={}
    for name in METHODS:
        macro[name]={family:float(np.mean([result[f"{a}/{n}"]["results"][name][PAUC]
                                           for a in attacks for n in LENGTHS]))
                     for family, attacks in FAMILIES.items()}
        macro[name]["paraphrase_50_tpr05"]=result["paraphrase/50"]["results"][name]["tpr@0.05"]
    inference=paired_delta(result["paraphrase/50"],2026121005)
    detail={"configuration":json.loads((work/"generated/run-config.json").read_text()),
            "generation_timings":json.loads((work/"generated/generation-timings.json").read_text()),
            "conditions":result,"macro":macro,"paraphrase_50_paired":inference,
            "evaluation_seconds":perf_counter()-start}
    tmp=work/"report.json.partial"
    tmp.write_text(json.dumps(detail,indent=2)+"\n",encoding="utf-8")
    tmp.replace(work/"report.json")
    compact={**detail,"conditions":{
        k:{"n":len(v["article_ids"]),"mean_token_length":float(np.mean(v["coverage"]["actual_lengths"])),
           "results":{m:{kk:vv for kk,vv in r.items() if kk not in {"positive","negative","calibration_scores"}}
                      for m,r in v["results"].items()}}
        for k,v in result.items()}}
    tmp=work/"summary.json.partial"
    tmp.write_text(json.dumps(compact,separators=(",",":"))+"\n",encoding="utf-8")
    tmp.replace(work/"summary.json")
    print("Completed all Llama conditions.",flush=True)


if __name__=="__main__":
    main()
