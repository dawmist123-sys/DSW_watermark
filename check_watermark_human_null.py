"""Test false positives on human Wikipedia passages with frozen model-null thresholds."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from run_multicondition_watermark import LENGTHS, detector_scores, read, score_ids, transformed
from run_textseal_crop_comparison import load_reference


def human_articles(source, tokenizer, excluded, limit):
    import pyarrow.parquet as pq

    heading = re.compile(r"^=\s+([^=]+?)\s+=$")
    rows, parts, title = [], [], None
    for batch in pq.ParquetFile(source).iter_batches(columns=["text"],batch_size=1024):
        for paragraph in batch.column(0).to_pylist():
            line=paragraph.strip()
            found=heading.fullmatch(line)
            if found:
                if title and title not in excluded:
                    ids=tokenizer.encode("\n\n".join(parts),add_special_tokens=False,truncation=True,max_length=200)
                    if len(ids)==200:
                        rows.append(dict(article=title,ids=ids))
                        excluded.add(title)
                        if len(rows)==limit:
                            return rows
                title,parts=found.group(1),[]
            elif line and not line.startswith("=") and len(parts)<10:
                parts.append(line)
    raise ValueError(f"Only {len(rows)} eligible human passages")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment",type=Path,required=True)
    parser.add_argument("--exclude",type=Path,action="append",default=[])
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--human-count",type=int,default=1500)
    args=parser.parse_args()
    import numpy as np
    import torch
    from transformers import AutoConfig,AutoTokenizer

    torch.set_num_threads(1)
    config=json.loads((args.experiment/"settings.json").read_text())
    parent=json.loads((Path(config["source"])/"settings.json").read_text())
    tokenizer=AutoTokenizer.from_pretrained(parent["model"],local_files_only=True)
    vocab=AutoConfig.from_pretrained(parent["model"],local_files_only=True).vocab_size
    greens=set(sorted(range(vocab),key=lambda i:hashlib.sha256(f"{config['green_key']}:{i}".encode()).digest())[:vocab//2])
    ops=load_reference(Path(parent["reference"]))
    excluded=set()
    for folder in args.exclude + [args.experiment,Path(config["source"])]:
        excluded.update(r["article"] for r in read(folder/"prompt_manifest.jsonl"))
    human=human_articles(Path(parent["source"]),tokenizer,excluded,args.human_count)
    calibration=read(args.experiment/"calibration.jsonl")
    seed=config["seed"]+320
    def visible(ids):
        return tokenizer.encode(tokenizer.decode(ids,skip_special_tokens=True),add_special_tokens=False)
    def interval(count,n):
        z=1.96
        p=count/n
        middle=(p+z*z/(2*n))/(1+z*z/n)
        diff=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
        return [max(0,middle-diff),min(1,middle+diff)]

    result={}
    for length in LENGTHS:
        result[length]={}
        null=[visible(transformed(r,[],length,"crop",seed)) for r in calibration]
        for mixed in (False,True):
            raw=score_ids(null,config["keys"],greens,ops[1],mixed)
            standard,hold=raw[:len(raw)//3],raw[len(raw)//3:]
            fitted=detector_scores(hold,standard)
            for condition in ("crop","delete_40","replace_20"):
                actual=[visible(transformed(r,human[(i+1)%len(human)]["ids"],length,condition,seed))
                        for i,r in enumerate(human)]
                values=detector_scores(score_ids(actual,config["keys"],greens,ops[1],mixed),standard)
                modes=("native","mixed_robust") if mixed else ("native","equal_joint","robust_joint")
                branch=result[length].setdefault(condition,{})
                for mode in modes:
                    recorded=branch.setdefault(("mixed_" if mixed else "")+mode,{})
                    for alpha in (.01,.05):
                        threshold=np.sort(fitted[mode])[::-1][int(alpha*len(hold))]
                        count=int((values[mode]>threshold).sum())
                        recorded[alpha]=dict(fpr=count/len(human), false_positives=count, ci95=interval(count,len(human)))
    report={"human_articles":len(human),"results":result}
    args.out.write_text(json.dumps(report,indent=2)+"\n")
    print(f"Human null evaluation completed on {len(human)} disjoint articles",flush=True)


if __name__=="__main__":
    main()
