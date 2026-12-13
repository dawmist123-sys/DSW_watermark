"""Compare watermark channels on fresh, paired crops under several editing conditions."""

import argparse
import hashlib
import json
import math
import random
from dataclasses import replace
from pathlib import Path

from run_textseal_crop_comparison import generate_copula, load_reference
from run_watermark_crop_experiment import GENERATED, generate, read_articles, write_rows


LENGTHS = (30, 50, 80)
SCENARIOS = ("crop", "delete_20", "delete_40", "block_gap", "insert_25", "replace_20")
LEVELS = (0.01, 0.05)


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def transformed(row, noise, length, scenario, seed):
    rng = random.Random(f"{seed}:{row['article']}:{length}:{scenario}")
    if scenario == "delete_20":
        extent = math.ceil(length / .8)
    elif scenario == "delete_40":
        extent = math.ceil(length / .6)
    elif scenario == "block_gap":
        extent = length + math.ceil(length / 4)
    elif scenario == "insert_25":
        extent = length - round(length / 4)
    else:
        extent = length
    start = rng.randrange(len(row["ids"]) - extent + 1)
    ids = row["ids"][start:start+extent]
    if scenario.startswith("delete"):
        dropped = set(rng.sample(range(extent), extent-length))
        return [token for p, token in enumerate(ids) if p not in dropped]
    if scenario == "block_gap":
        start = rng.randrange(1, length)
        return ids[:start] + ids[start+extent-length:]
    if scenario == "insert_25":
        start = rng.randrange(1, extent)
        j = rng.randrange(len(noise) - length + extent + 1)
        return ids[:start] + noise[j:j+length-extent] + ids[start:]
    if scenario == "replace_20":
        points = rng.sample(range(length), round(length*.2))
        other = rng.sample(noise, len(points))
        for point, token in zip(points, other):
            ids[point] = token
    return ids


def gamma_z(totals, counts):
    import torch
    count = torch.as_tensor(counts).double()
    tail = torch.special.gammaincc(count.clamp_min(1), torch.as_tensor(totals).double())
    return (-torch.special.ndtri(tail.clamp(1e-12, 1-1e-12))).numpy()


def recent_anchor(tokens, eligible):
    return next((token for token in reversed(tokens) if eligible[token]), tokens[-1])


def score_ids(documents, keys, green_ids, native_scores, mixed=False, context_ids=None, group_target=False,
              anchors=None, lookback=5, short_context_ids=None, fresh_windows=False, alias_mix=0.,short_reuse=0.):
    import numpy as np
    import torch

    owners, pairs, short_owners, short_pairs, green = [], [], [], [], []
    anchor_keys = []
    freshness = []
    raw_pairs,raw_short_pairs = [],[]
    if fresh_windows and (not mixed or anchors is not None or short_context_ids is not None):
        raise ValueError("Window freshness requires adjacent jointly keyed inputs")
    if alias_mix and (not mixed or context_ids is None or fresh_windows or anchors is not None or short_context_ids is not None):
        raise ValueError("Alias mixing requires both original and normalized adjoining windows")
    for i, ids in enumerate(documents):
        n = len(ids)
        green.append((sum(token in green_ids for token in ids) - n*.5) / math.sqrt(n*.25) if n else 0)
        context = ids if context_ids is None else [context_ids[token] for token in ids]
        targets = context if group_target else ids
        separate_short = anchors is not None or short_context_ids is not None
        if alias_mix:
            linked = [(tuple(ids[t-3:t]),tuple(context[t-3:t]),targets[t]) for t in range(3,n)]
            for raw, mapped, chosen in dict.fromkeys(linked):
                pairs.append((*mapped,chosen))
                raw_pairs.append(raw)
                owners.append(i)
            for raw, mapped, chosen in dict.fromkeys(zip(ids,context,targets[1:])):
                short_pairs.append((0,0,mapped,chosen))
                raw_short_pairs.append((0,0,raw))
                short_owners.append(i)
        elif fresh_windows:
            seen_short, seen_long = set(),set()
            for t in range(1,n):
                left, target = context[t-1],targets[t]
                short_is_new = left not in seen_short
                if short_is_new:
                    short_pairs.append((0,0,left,target))
                    short_owners.append(i)
                    seen_short.add(left)
                if t >= 3:
                    window = tuple(context[t-3:t])
                    long_is_new = window not in seen_long
                    if short_is_new or long_is_new:
                        pairs.append((*window,target))
                        owners.append(i)
                        short_factor = 1. if short_is_new else short_reuse
                        freshness.append((short_factor,float(long_is_new)))
                    seen_long.add(window)
        elif not separate_short:
            for pair in dict.fromkeys(zip(context, context[1:], context[2:], targets[3:])):
                pairs.append(pair)
                owners.append(i)
        else:
            if anchors is not None:
                short_context = [(context_ids[recent_anchor(ids[t-lookback:t],anchors)], targets[t])
                                 for t in range(lookback,len(ids))]
                joint_offset = lookback
            else:
                short_context = [(short_context_ids[left], chosen) for left,chosen in zip(ids,targets[1:])]
                joint_offset = 3
            short_offset = lookback if anchors is not None else 1
            lookup = [(tuple(context[t-3:t]), *short_context[t-short_offset])
                      for t in range(joint_offset,len(ids))]
            for window, anchor, chosen in dict.fromkeys(lookup):
                pairs.append((*window,chosen))
                owners.append(i)
                anchor_keys.append(anchor)
            for anchor, chosen in dict.fromkeys(short_context):
                short_pairs.append((0,0,anchor,chosen))
                short_owners.append(i)
        if mixed and not separate_short and not fresh_windows and not alias_mix:
            for last, chosen in dict.fromkeys(zip(context, targets[1:])):
                short_pairs.append((0, 0, last, chosen))
                short_owners.append(i)

    def aggregate(raw, indices):
        size = len(documents)
        count = np.bincount(indices, minlength=size)
        sums = np.bincount(indices, weights=raw, minlength=size)
        top = np.bincount(indices, weights=np.maximum(raw-3, 0), minlength=size)
        # Center excess-tail evidence under an exponential reference, then calibrate empirically.
        tail = (top - count*math.exp(-3)) / np.sqrt(np.maximum(count*2*math.exp(-3), 1e-8))
        return gamma_z(sums, count), tail

    p = torch.tensor(pairs,dtype=torch.long).reshape(-1,4)
    if not len(p):
        raw = np.zeros(len(documents))
        return np.stack((raw,np.asarray(green),raw,raw),axis=1)
    if mixed:
        def normal_tail(value):
            return torch.special.ndtri(value.neg().exp().clamp(1e-12,1-1e-12))

        def mix_alias(value,mapped,raw,targets,key):
            other = normal_tail(native_scores(raw,targets,key,"hires"))
            return torch.where((raw==mapped).all(1),value,math.sqrt(alias_mix)*value+math.sqrt(1-alias_mix)*other)

        context_short = p[:, :3].clone()
        context_short[:, :2] = 0
        if anchors is not None or short_context_ids is not None:
            context_short[:, 2] = torch.tensor(anchor_keys)
        a = native_scores(context_short, p[:, 3], keys[:1], "hires")
        b = native_scores(p[:, :3], p[:, 3], keys[1:], "hires")
        av,bv = normal_tail(a),normal_tail(b)
        if alias_mix:
            raw_long = torch.tensor(raw_pairs)
            raw_short = raw_long.clone()
            raw_short[:, :2] = 0
            av = mix_alias(av,context_short,raw_short,p[:,3],keys[:1])
            bv = mix_alias(bv,p[:,:3],raw_long,p[:,3],keys[1:])
        if fresh_windows:
            mask = torch.as_tensor(freshness)
            g = -(av*mask[:,0]+bv*mask[:,1])/mask.square().sum(1).sqrt()
        else:
            g = -(av+bv)/math.sqrt(2)
        raw = -torch.special.log_ndtr(-g).numpy()
        source = torch.tensor(short_pairs)
        short_raw = native_scores(source[:, :3],source[:,3],keys[:1],"hires")
        if alias_mix:
            mixed_short = mix_alias(normal_tail(short_raw),source[:,:3],torch.tensor(raw_short_pairs),source[:,3],keys[:1])
            short_raw = -torch.special.log_ndtr(mixed_short)
        short_raw = short_raw.numpy()
        short, _ = aggregate(short_raw, short_owners)
    else:
        raw = native_scores(p[:, :3], p[:, 3], keys, "hires").numpy()
        short = np.zeros(len(documents))
    native, tail = aggregate(raw, owners)
    return np.stack((native, np.asarray(green), tail, short), axis=1)


def detector_scores(features, null):
    import numpy as np

    norm = (features - null.mean(0)) / null.std(0).clip(.05)
    a, b, tail, short = norm.T
    return {"native": features[:, 0], "green": features[:, 1], "equal_joint": features[:, :2].sum(1),
            "robust_no_tail": np.max(np.stack((a, .7*a+b, .35*a+1.25*b),axis=1),axis=1),
            "robust_joint": np.max(np.stack((a, .7*a+b, .35*a+1.25*b, .45*tail+b),axis=1),axis=1),
            "mixed_robust": np.max(np.stack((a, .6*a + b, .65*short + b, .45*tail+b,
                                             .4*a+.35*short+b),axis=1),axis=1)}


def roc_areas(positive, negative):
    import numpy as np

    _, bins = np.unique(np.concatenate((positive, negative)), return_inverse=True)
    hits = np.bincount(bins[:len(positive)], minlength=bins.max()+1)[::-1]
    false_alarms = np.bincount(bins[len(positive):], minlength=bins.max()+1)[::-1]
    tpr = np.r_[0, np.cumsum(hits) / len(positive)]
    fpr = np.r_[0, np.cumsum(false_alarms) / len(negative)]
    end = np.searchsorted(fpr, .05, side="right")
    fpr_limited = np.r_[fpr[:end], .05]
    tpr_limited = np.r_[tpr[:end], np.interp(.05, fpr, tpr)]

    def area(x, y):
        return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2))

    return dict(auc=area(fpr, tpr), mean_roc_tpr_fpr_0_to_5pct=area(fpr_limited, tpr_limited) / .05)


def evaluate(modes, cal, keys, greens, native_scores, seed, tokenizer, extra_scorers=None):
    import numpy as np

    clean = modes["clean"][0]
    n = len(clean)
    boot = np.random.default_rng(seed+3).integers(0,n,(2500,n))
    noise_pool = [row["ids"] for row in clean]
    extra_scorers = extra_scorers or {}

    def visible(ids):
        return tokenizer.encode(tokenizer.decode(ids, skip_special_tokens=True), add_special_tokens=False)

    normalizers = {}
    for length in LENGTHS:
        raw = [visible(transformed(r, [], length, "crop", seed)) for r in cal]
        for mixed in {spec[2] for spec in modes.values()}:
            full = score_ids(raw,keys,greens,native_scores,mixed)
            standard, calibration = full[:len(full)//3], full[len(full)//3:]
            obs = detector_scores(calibration,standard)
            if not mixed:
                obs.update({name:score(raw[len(full)//3:]) for name,score in extra_scorers.items()})
            normalizers[length,mixed] = (standard, {
                (d,alpha): np.sort(v)[::-1][int(alpha*len(v))] for d,v in obs.items() for alpha in LEVELS})
    results = {}
    areas = {}
    arrays = {name:{alpha:[] for alpha in LEVELS} for name in modes if name != "clean"}
    for scenario in SCENARIOS:
        results[scenario] = {}
        areas[scenario] = {}
        for length in LENGTHS:
            results[scenario][length] = {}
            areas[scenario][length] = {}
            negatives = [visible(transformed(r, noise_pool[(i+1)%n], length, scenario, seed)) for i,r in enumerate(clean)]
            clean_signals = {}
            for mixed in {spec[2] for spec in modes.values()}:
                standard,_ = normalizers[length,mixed]
                clean_signals[mixed] = detector_scores(score_ids(negatives,keys,greens,native_scores,mixed),standard)
                if not mixed:
                    clean_signals[mixed].update({d:score(negatives) for d,score in extra_scorers.items()})
            generated_signals = {}
            for name,(rows,detector,mixed) in modes.items():
                if name == "clean":
                    continue
                assert [r["article"] for r in rows] == [r["article"] for r in clean]
                standard,thresholds = normalizers[length,mixed]
                signature = (id(rows), mixed)
                if signature not in generated_signals:
                    chosen = [visible(transformed(r, noise_pool[(i+1)%n], length, scenario, seed)) for i,r in enumerate(rows)]
                    if detector in extra_scorers:
                        generated_signals[signature] = {detector: extra_scorers[detector](chosen)}
                    else:
                        generated_signals[signature] = detector_scores(score_ids(chosen,keys,greens,native_scores,mixed),standard)
                scores = generated_signals[signature][detector]
                metrics = {}
                null_scores = clean_signals[mixed][detector]
                areas[scenario][length][name] = roc_areas(scores, null_scores)
                for alpha in LEVELS:
                    cut = thresholds[detector,alpha]
                    hits = scores > cut
                    negative = null_scores > cut
                    equal_cut = np.sort(null_scores)[::-1][math.ceil(alpha*n)-1]
                    tie = (alpha-(null_scores>equal_cut).mean())/(null_scores==equal_cut).mean()
                    metrics[alpha] = dict(tpr=float(hits.mean()), fpr=float(negative.mean()),
                                          false_positives=int(negative.sum()),
                                          roc_tpr=float((scores>equal_cut).mean()+tie*(scores==equal_cut).mean()))
                    arrays[name][alpha].append(hits)
                results[scenario][length][name] = metrics
    summary = {}
    for name,levels in arrays.items():
        summary[name] = {}
        for alpha,hits in levels.items():
            by_doc=np.stack(hits,axis=1).mean(1)
            total = np.stack(hits).mean(1)
            values = dict(mean_tpr=float(by_doc.mean()), worst_tpr=float(total.min()),
                          mean_tpr_ci95=np.quantile(by_doc[boot].mean(1),[.025,.975]).tolist())
            if "fixed_hybrid" in arrays:
                paired = by_doc-np.stack(arrays["fixed_hybrid"][alpha],axis=1).mean(1)
                values["minus_fixed_hybrid"] = [float(paired.mean()),*np.quantile(paired[boot].mean(1),[.025,.975]).tolist()]
            for reference in ("textseal2", "textseal2_short_context", "mixed_hybrid"):
                if reference in arrays:
                    paired = by_doc-np.stack(arrays[reference][alpha],axis=1).mean(1)
                    values[f"minus_{reference}"] = [float(paired.mean()),*np.quantile(paired[boot].mean(1),[.025,.975]).tolist()]
            summary[name][alpha] = values
    return dict(conditions=results, aggregate=summary, roc_areas=areas)


def extra_baselines(model, tokenizer, base_key, special, batch_size, vectorized_scores=False):
    import numpy as np
    import torch
    from transformers import SynthIDTextWatermarkLogitsProcessor
    from textseal.watermarking.config import WatermarkConfig
    from textseal.watermarking.core import score_listed_tokens
    from textseal.watermarking.detector import build_detector
    from textseal.watermarking.generator import build_generator

    configs = {
        "textseal": WatermarkConfig(watermark_type="textseal", secret_key=base_key, ngram=3, prf="textseal"),
        "morphmark": WatermarkConfig(watermark_type="morphmark", secret_key=base_key, ngram=3, method="binary"),
    }
    rng = random.Random(base_key)
    synth_keys = rng.sample(range(1,2**20), 10)

    def synth(device):
        return SynthIDTextWatermarkLogitsProcessor(4,synth_keys,65536,8121,512,device,skip_first_ngram_calls=False)

    scorers = {}
    def baseline_score(name, config):
        detector = build_detector(tokenizer,config)
        checked = False

        def pvalues(values):
            return np.asarray([-math.log(max(1e-200, float(detector.get_pvalue(sum(sequence),len(sequence),1e-200))))
                               if len(sequence) else 0.0 for sequence in values])

        def score(rows):
            nonlocal checked
            if not vectorized_scores or (name == "morphmark" and detector.wm_args.key_routing):
                return pvalues(detector.get_scores_by_t(rows, scoring_method="v2"))
            width = detector.ngram + 1
            sequences = [[tuple(ids[p:p + width]) for p in range(len(ids) - width + 1)] for ids in rows]
            if name == "textseal":
                sequences = [list(dict.fromkeys(sequence)) for sequence in sequences]
            flat = torch.tensor([pair for sequence in sequences for pair in sequence])
            window, token = flat[:, :-1], flat[:, -1:]
            if name == "textseal":
                a, b = [(1 - score_listed_tokens(window, replace(detector.wm_config, secret_key=key), token)).log().neg().double()
                        for key in (detector.key_a, detector.key_b)]
                values = (detector.alpha * a + (1 - detector.alpha) * b)[:, 0].tolist()
            else:
                values = score_listed_tokens(window, detector.wm_args, token)[:, 0].tolist()
            ends = np.cumsum([0] + [len(sequence) for sequence in sequences])
            scores = pvalues([values[a:b] for a,b in zip(ends, ends[1:])])
            if not checked:
                official = pvalues(detector.get_scores_by_t(rows[:12], scoring_method="v2"))
                np.testing.assert_allclose(scores[:12], official, atol=1e-7, rtol=1e-7)
                checked = True
            return scores
        return score

    for name,config in configs.items():
        scorers[name] = baseline_score(name, config)

    detection_processor = None

    def synth_score(rows):
        nonlocal detection_processor
        if detection_processor is None:
            detection_processor = synth(torch.device("cpu"))
            # Preserve the CUDA-built table used during generation. CPU and CUDA PRNG streams differ.
            detection_processor.sampling_table = synth(torch.device("cuda")).sampling_table.cpu()
        processor = detection_processor
        results=[]
        for ids in rows:
            x=torch.tensor([ids])
            values=processor.compute_g_values(x).float().mean(-1)
            mask=processor.compute_context_repetition_mask(x).bool()
            chosen=values[mask]
            results.append(float((chosen.sum()-.5*len(chosen))/math.sqrt(max(len(chosen),1))) if len(chosen) else 0.0)
        return np.asarray(results)
    scorers["synthid"] = synth_score

    def run(name,cases,seed):
        output=[]
        generator = build_generator(model,tokenizer,configs[name]) if name in configs else None
        for start in range(0,len(cases),batch_size):
            batch=cases[start:start+batch_size]
            torch.manual_seed(seed+start)
            with torch.inference_mode():
                all_tokens=torch.tensor([r["ids"] for r in batch],device=model.device)
                tokens=all_tokens
                cache=None
                nll=[]
                processor=synth(model.device) if generator is None else None
                for _ in range(GENERATED):
                    computed=model(input_ids=tokens,past_key_values=cache,use_cache=True)
                    cache=computed.past_key_values
                    logits=computed.logits[:,-1].float()
                    logits[:,special]=-torch.inf
                    if generator:
                        selected=generator.sample_next(logits.clone(),all_tokens[:,-3:],1.0,1.0)
                    else:
                        scores=processor(all_tokens,logits.clone())
                        scores[:,special]=-torch.inf
                        selected=torch.multinomial(scores.softmax(-1),1)[:,0]
                    nll.append(torch.logsumexp(logits,dim=1)-logits.gather(1,selected[:,None])[:,0])
                    tokens=selected[:,None]
                    all_tokens=torch.cat((all_tokens,tokens),dim=1)
            for case,ids,nll_value in zip(batch,all_tokens[:,-GENERATED:].tolist(),torch.stack(nll).mean(0).tolist()):
                output.append(dict(article=case["article"],ids=ids,base_nll=nll_value))
            if start==0 or start+batch_size>=len(cases):
                print(name,f"{min(start+batch_size,len(cases))}/{len(cases)}",flush=True)
        return output
    return run,scorers


def fresh(args,root,settings):
    import torch
    import numpy as np
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer=AutoTokenizer.from_pretrained(settings["model"],local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(settings["model"],dtype=torch.float16,local_files_only=True).to("cuda").eval()
    original_clocks,native_scores,race=load_reference(Path(settings["reference"]))
    from textseal.watermarking.core import keyed_uniform

    def mixed_clocks(context, candidates, keys, rho, prf, eps):
        short=context.clone()
        short[:,:2]=0
        a=torch.special.ndtri(keyed_uniform(short,candidates,keys[0],prf).clamp(eps,1-eps))
        b=torch.special.ndtri(keyed_uniform(context,candidates,keys[1],prf).clamp(eps,1-eps))
        z=rho*(a+b)/math.sqrt(2) + math.sqrt(1-rho*rho)*torch.randn_like(a)
        return -torch.special.ndtr(z).clamp(eps,1-eps).log()

    source=Path(settings["source"])
    excluded=[]
    for location in args.exclude + [root]:
        excluded.extend(read(location/"prompt_manifest.jsonl"))
    cases=read_articles(source,args.calibration+args.test,tokenizer,args.seed,excluded)
    cal,test=cases[:args.calibration],cases[args.calibration:]
    key=args.seed+383007
    keys=[key,key+12345]
    n=model.config.vocab_size
    greens=set(sorted(range(n),key=lambda i:hashlib.sha256(f"multi-{args.seed}:{i}".encode()).digest())[:n//2])
    mask=torch.zeros(n,device=model.device,dtype=torch.bool)
    mask[list(greens)]=True
    special=list(set(tokenizer.all_special_ids)|set(range(len(tokenizer),n)))
    args.out.mkdir(parents=True)
    write_rows(args.out/"prompt_manifest.jsonl", [dict(split=split,**row) for split,rows in (("calibration",cal),("test",test)) for row in rows])
    specs=dict(source=str(root),keys=keys,green_key=f"multi-{args.seed}",rho=.98,hybrid_bias=.92,
               conditions=SCENARIOS,lengths=LENGTHS,fpr=LEVELS,thresholds="unedited null, per length",seed=args.seed)
    (args.out/"settings.json").write_text(json.dumps(specs,indent=2)+"\n")
    clean_cal=generate(model,cal,mask,special,"clean",0,args.batch,args.seed+2)
    write_rows(args.out/"calibration.jsonl",clean_cal)
    modes={}
    ordinary=(original_clocks,native_scores,race)
    short=(mixed_clocks,native_scores,race)
    for name,detector,mixed,tilt in (("clean","native",False,0),("unigram","green",False,1.05),
            ("textseal2","native",False,0),("textseal2_short_context","native",True,0),
            ("fixed_hybrid","equal_joint",False,.92),("mixed_hybrid","equal_joint",True,.92)):
        print(f"Generating {name}",flush=True)
        if name in ("clean","unigram"):
            rows=generate(model,test,mask,special,"clean" if name=="clean" else "fixed",tilt,args.batch,args.seed+3)
            for r in rows:
                r["tilt_kl"]=float(np.mean(r["kl"]))
        else:
            rows=generate_copula(model,test,mask,special,args.batch,args.seed+3,keys,short if mixed else ordinary,
                                 .98,tilt,skip_repeats=True)
        modes[name]=(rows,detector,mixed)
        write_rows(args.out/f"{name}.jsonl",rows)
    for name,d in (("fixed_hybrid","robust_joint"),("mixed_hybrid","mixed_robust")):
        modes[f"{name}_robust_detector"]=(modes[name][0],d,modes[name][2])
    run,scorers=extra_baselines(model,tokenizer,key,special,args.batch)
    for name in scorers:
        rows=run(name,test,args.seed+3)
        modes[name]=(rows,name,False)
        write_rows(args.out/f"{name}.jsonl",rows)
    summary=evaluate(modes,clean_cal,keys,greens,native_scores,args.seed+320,tokenizer,scorers)
    summary["quality"] = quality(modes)
    (args.out/"metrics.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary["aggregate"],indent=2),flush=True)


def quality(modes):
    import numpy as np

    return {name:{"base_nll":float(np.mean([r["base_nll"] for r in rows])),
                         "tilt_kl":float(np.mean([r["tilt_kl"] for r in rows])) if "tilt_kl" in rows[0] else None,
                         "repetition":float(np.mean([1-len(set(zip(r["ids"],r["ids"][1:],r["ids"][2:])))/(GENERATED-2)
                                                      for r in rows]))}
                        for name,(rows,_,_) in modes.items()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--fresh",action="store_true")
    parser.add_argument("--rescore",type=Path,help="Score saved fresh generation rows without reloading the model.")
    parser.add_argument("--exclude",type=Path,action="append",default=[])
    parser.add_argument("--calibration",type=int,default=600)
    parser.add_argument("--test",type=int,default=240)
    parser.add_argument("--batch",type=int,default=16)
    parser.add_argument("--seed",type=int,default=6821)
    args=parser.parse_args()
    root=args.existing
    settings=json.loads((root/"settings.json").read_text())
    if args.fresh:
        fresh(args,root,settings)
        return
    from transformers import AutoConfig, AutoTokenizer
    import torch
    torch.set_num_threads(1)
    n=AutoConfig.from_pretrained(settings["model"],local_files_only=True).vocab_size
    tokenizer=AutoTokenizer.from_pretrained(settings["model"],local_files_only=True)
    if args.rescore:
        generated = args.rescore
        run_settings = json.loads((generated / "settings.json").read_text())
        seed = run_settings["seed"]
        green_key = run_settings["green_key"]
        greens = set(sorted(range(n), key=lambda i: hashlib.sha256(f"{green_key}:{i}".encode()).digest())[:n//2])
        native_scores = load_reference(Path(settings["reference"]))[1]
        _, scorers = extra_baselines(None, tokenizer, run_settings["keys"][0], [], args.batch, vectorized_scores=True)
        methods = {}
        for name, detector, mixed in (("clean", "native", False), ("unigram", "green", False),
                ("textseal2", "native", False), ("textseal2_short_context", "native", True),
                ("fixed_hybrid", "equal_joint", False), ("mixed_hybrid", "equal_joint", True),
                *((name, name, False) for name in scorers)):
            methods[name] = (read(generated / f"{name}.jsonl"), detector, mixed)
        for name, detector in (("fixed_hybrid", "robust_joint"), ("mixed_hybrid", "mixed_robust")):
            rows, _, mixed = methods[name]
            methods[f"{name}_robust_detector"] = (rows, detector, mixed)
        rows = methods["fixed_hybrid"][0]
        for detector in ("native", "green", "robust_no_tail"):
            methods[f"fixed_hybrid_{detector}"] = (rows, detector, False)
        summary = evaluate(methods, read(generated / "calibration.jsonl"), run_settings["keys"], greens,
                           native_scores, seed+320, tokenizer, scorers)
        summary["quality"] = quality(methods)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "metrics.json").write_text(json.dumps(summary, indent=2)+"\n")
        return
    greens=set(sorted(range(n),key=lambda i:hashlib.sha256(f"{settings['green_key']}:{i}".encode()).digest())[:n//2])
    native_scores=load_reference(Path(settings["reference"]))[1]
    methods={}
    for name, detector in (("clean","native"),("unigram","green"),("textseal2_090","native"),
                           ("textseal2_098","native"),("textseal2_098_skip","native"),
                           ("fixed_hybrid","equal_joint"),("adaptive_hybrid","equal_joint")):
        methods[name]=(read(root/f"{name}.jsonl"),detector,False)
    for name in ("fixed_hybrid","adaptive_hybrid"):
        methods[f"{name}_robust_detector"]=(methods[name][0],"robust_joint",False)
    args.out.mkdir(parents=True)
    summary=evaluate(methods,read(root/"calibration.jsonl"),settings["copula_keys"],greens,native_scores,settings["seed"]+320,tokenizer)
    (args.out/"metrics.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary["aggregate"],indent=2),flush=True)


if __name__=="__main__":
    main()
