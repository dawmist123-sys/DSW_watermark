"""Independent semantic screening and blinded fact-audit materials."""
import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from evaluate_watermark_opt_natural import read_groups
from evaluation import ROOT, MAIN

MAIN=ROOT.parent/"fresh-evaluation/benchmark"
NAMES=("clean","candidate","automark","textseal2")
NUM=re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?(?:%|st|nd|rd|th)?(?!\w)")
CAPITAL=re.compile(r"\b(?:[A-Z][a-z]{2,}|[A-Z]{2,})(?:\s+(?:[A-Z][a-z]{2,}|[A-Z]{2,}))+\b")
WORD=re.compile(r"[\w]+(?:['’-][\w]+)*")
EXCLUDE={"The United States","United States","United Kingdom"}


def retention(source, rewritten, pattern):
    def tags(text):
        return Counter(x.casefold().replace(",","") if pattern is NUM else x.casefold()
                       for x in pattern.findall(text))
    a,b=tags(source),tags(rewritten)
    return None if not a else sum((a&b).values())/sum(a.values())


def ngram_overlap(a,b,n=2):
    a,b=[WORD.findall(s.casefold()) for s in (a,b)]
    if len(b)<n:
        return 0.
    ref=set(zip(*(a[i:] for i in range(n))))
    seen=[v in ref for v in zip(*(b[i:] for i in range(n)))]
    return float(np.mean(seen))


def entailment(pairs,model,tok):
    output=[]
    index=next(int(k) for k,v in model.config.id2label.items() if v.casefold()=="entailment")
    with torch.inference_mode():
        for i in range(0,len(pairs),12):
            l,r=zip(*pairs[i:i+12])
            batch=tok(list(l),list(r),padding=True,truncation=True,max_length=512,return_tensors="pt")
            output.extend(model(**batch).logits.float().softmax(-1)[:,index].tolist())
            if i//12%25==0:
                print("NLI",i,len(pairs),flush=True)
    return output


def groups(stage):
    if stage=="t5":
        return read_groups(ROOT/"second-editor/paraphrase.jsonl")
    stable=read_groups(MAIN/"baseline-edited/paraphrase.jsonl")
    current=read_groups(Path("experiments/fresh-evaluation/confirmation/edits/paraphrase.jsonl"))
    stable["candidate"]=current["candidate"]
    return stable


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("editor",choices=("qwen",))
    args=parser.parse_args()
    torch.set_num_threads(4)
    cfg=json.loads((MAIN/"test/settings.json").read_text())
    opt=AutoTokenizer.from_pretrained(cfg["model"],local_files_only=True)
    directory=ROOT/"nli-deberta"
    model=AutoModelForSequenceClassification.from_pretrained(directory,local_files_only=True).eval()
    tok=AutoTokenizer.from_pretrained(directory,local_files_only=True)
    records=[]
    source=groups(args.editor)
    for name in NAMES:
        for article,r in source[name].items():
            original,edited=opt.batch_decode([r["source"],r["ids"]],skip_special_tokens=True,
                                             clean_up_tokenization_spaces=False)
            records.append({"method":name,"article":article,"original":original,"edited":edited,
                            "original_tokens":len(r["source"]),"edited_tokens":len(r["ids"]),
                            "number_recall":retention(original,edited,NUM),
                            "entity_phrase_recall_proxy":retention(original,edited,CAPITAL),
                            "edited_bigram_overlap":ngram_overlap(original,edited)})
    comparisons=[pair for r in records for pair in ((r["original"],r["edited"]),(r["edited"],r["original"]))]
    predictions=entailment(comparisons,model,tok)
    for i,r in enumerate(records):
        entail=min(predictions[2*i:2*i+2])
        r["bidirectional_entailment_min"]=entail
        r["automatic_screen_pass"]=entail>=.50 and all(x is None or x>=.80 for x in (
            r["number_recall"],r["entity_phrase_recall_proxy"]))
    data=ROOT/f"semantics-{args.editor}-items.jsonl"
    data.write_text("".join(json.dumps(r)+"\n" for r in records))
    summary={}
    for name in NAMES:
        rows=[d for d in records if d["method"]==name]
        stats={"articles":len(rows),"pass_count":sum(r["automatic_screen_pass"] for r in rows)}
        for key in ("number_recall","entity_phrase_recall_proxy","edited_bigram_overlap","bidirectional_entailment_min"):
            values=[r[key] for r in rows if r[key] is not None]
            stats[key]={"count":len(values),"mean":float(np.mean(values)) if values else None}
        summary[name]=stats
    (ROOT/f"semantics-{args.editor}-summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    rng=random.Random(72933820)
    review=[]
    for name in NAMES:
        review+=rng.sample([r for r in records if r["method"]==name],12)
    rng.shuffle(review)
    output=ROOT/f"fact-review-{args.editor}"
    output.mkdir(exist_ok=True)
    with (output/"anonymous.csv").open("w",encoding="utf-8-sig",newline="") as sample, (
            output/"administrator-key.csv").open("w",encoding="utf-8-sig",newline="") as key:
        texts,keys=csv.writer(sample),csv.writer(key)
        texts.writerow(["id","original","rewritten","entities_preserved","numbers_preserved","core_facts_preserved","rewrite_degree_1_to_5","notes"])
        keys.writerow(["id","method","article"])
        for i,r in enumerate(review,1):
            ident=f"{args.editor}-{i:02d}"
            texts.writerow([ident,r["original"],r["edited"],"","","","",""])
            keys.writerow([ident,r["method"],r["article"]])
    print("Semantic screening done",args.editor,flush=True)


if __name__=="__main__":
    main()
