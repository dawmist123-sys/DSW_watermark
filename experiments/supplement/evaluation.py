"""Shared independent calibration and article-aligned scoring."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from transformers import AutoConfig, AutoTokenizer

from compare_watermark_baselines_updated import setup, summarize
from evaluate_watermark_attacks import encode
from evaluate_watermark_optimization import edited_corpus
from iterate_fragment_detector import SpanEvidence, design, original
from iterate_fragment_embedding import group_ids
from optimize_watermark_embedding import green_ids
from run_multicondition_watermark import read
from run_textseal_crop_comparison import load_reference

MAIN = Path("iteration8h/new-key")
ROOT = Path("experiments/supplement")
CLIP = (30, 50, 80)


def environment(run):
    settings = json.loads((run / "settings.json").read_text())
    parent = json.loads((Path(settings["source"]) / "settings.json").read_text())
    model = settings.get("model", parent["model"])
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    vocab = AutoConfig.from_pretrained(model, local_files_only=True).vocab_size
    calibration = read(run / "calibration.jsonl")
    native = load_reference(Path(parent["reference"]))[1]
    green = green_ids(tokenizer, vocab, settings["green_key"], True,
                      settings.get("lexicon_style", "casefold"), calibration)
    mapping = group_ids(tokenizer, vocab)
    return settings, parent, tokenizer, vocab, calibration, native, green, mapping


def scorers(env, length):
    settings, parent, tokenizer, vocab, cal, native, green, mapping = env
    crops = edited_corpus(cal[:len(cal)//3], length, "crop", settings["seed"]+320, tokenizer)
    options = {}
    fit = json.loads(Path("iteration8h-spans/development.json").read_text())
    fit = fit["fitted"][fit["selected"]]
    columns, weights = tuple(fit["columns"]), np.asarray(fit["weights"])

    def standardizer(use_mapping):
        evidence = SpanEvidence(tokenizer,settings["keys"],green,native,cal,use_mapping)
        ref = evidence(crops)
        mean, std = ref.mean(0), ref.std(0).clip(.05)
        ref = (ref-mean)/std
        whole, span = original(ref), design(ref, columns) @ weights

        def transform(docs):
            a = (evidence(docs)-mean)/std
            global_score = (original(a)-whole.mean())/max(.05,whole.std())
            local_score = (design(a, columns) @ weights-span.mean())/max(.05,span.std())
            return a, global_score, local_score

        return transform

    normal = standardizer(mapping)
    raw = standardizer(None)
    options.update(setup(settings,tokenizer,vocab,parent["reference"],cal,[length])[length])

    def full(docs):
        _, a, b = normal(docs)
        return .8*a+.2*b

    def raw_full(docs):
        _, a, b = raw(docs)
        return .8*a+.2*b

    def context(docs):
        a, _, _ = normal(docs)
        return np.maximum.reduce([a[:,0],a[:,2],a[:,3]])

    options.update(full=full, raw_context=raw_full, green_only=lambda d:normal(d)[0][:,1],
                   context_only=context, whole_only=lambda d:normal(d)[1], local_only=lambda d:normal(d)[2])
    return options


def aligned(groups, length, tokenizer, *, already_encoded=False):
    master = list(groups["clean"])
    minimum = max(4, length - 5) if already_encoded else length
    shared = [a for a in master if all(a in g and len(g[a]["ids"]) >= minimum for g in groups.values())]
    encoded = {name:[group[a]["ids"][:length] if already_encoded else encode(tokenizer,group[a]["ids"][:length]) for a in shared]
               for name,group in groups.items()}
    lengths = [min(length, *(len(v[i]) for v in encoded.values())) for i in range(len(shared))]
    selected = [i for i,n in enumerate(lengths) if n >= max(4,length-5)]
    docs = {name:[v[i][:lengths[i]] for i in selected] for name,v in encoded.items()}
    stats = {"requested":len(master),"length_eligible":len(shared),"actual_lengths":[lengths[i] for i in selected],
             "eligible_by_method":{name:sum(len(row["ids"])>=minimum for row in g.values()) for name,g in groups.items()},
             "excluded_for_length_or_missing":[a for a in master if a not in set(shared)],
             "excluded_after_retokenization":[shared[i] for i in range(len(shared)) if i not in set(selected)]}
    return [shared[i] for i in selected], docs, stats


def binomial(scores, cutoff):
    k,n = int(np.sum(np.asarray(scores)>cutoff)),len(scores)
    ci = binomtest(k,n).proportion_ci(method="exact")
    return {"hits":k,"total":n,"rate":k/n,"ci95":[ci.low,ci.high]}


def fixed(positive, negative, calibrator):
    result = {}
    rank = sorted(calibrator,reverse=True)
    for rate in (.01,.05):
        cutoff = rank[int(rate*len(rank))]
        result[str(rate)] = {"threshold":cutoff,"calibration_articles":len(rank),
                             "fpr":binomial(negative,cutoff),"tpr":binomial(positive,cutoff)}
    return result


def score(positive, negative, calibrators):
    return {**summarize(positive,negative),
            "fixed":{k:fixed(positive,negative,c) for k,c in calibrators.items()},
            "positive":np.asarray(positive).tolist(),"negative":np.asarray(negative).tolist()}
