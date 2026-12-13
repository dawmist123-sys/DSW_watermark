"""Compare official TextSeal2 primitives and a score-driven hybrid on identical crops."""

import argparse
import hashlib
import json
import math
import random
import sys
import types
from pathlib import Path

from run_watermark_crop_experiment import FPR, GAMMA, GENERATED, LENGTHS, WINDOW, generate, read_articles, write_rows


def load_reference(path):
    # Load only the official sampling/statistics modules, without the post-hoc evaluation stack.
    for package, directory in (("textseal", path / "textseal"),
                               ("textseal.watermarking", path / "textseal" / "watermarking")):
        module = types.ModuleType(package)
        module.__path__ = [str(directory)]
        sys.modules[package] = module
    from textseal.watermarking.core import copula_clocks, copula_scores, race
    return copula_clocks, copula_scores, race


def generate_copula(model, cases, green, special, batch_size, seed, keys, ops, rho, intercept=0, target=None,
                    skip_repeats=False, feedback=0.45, native_weight=1.0, green_weight=0.0,
                    restrict_candidates=None):
    import torch

    clocks, scores, race = ops
    device = model.device
    result = []
    for start in range(0, len(cases), batch_size):
        batch = cases[start:start + batch_size]
        torch.manual_seed(seed + start)
        with torch.inference_mode():
            tokens = torch.tensor([r["ids"] for r in batch], device=device)
            context = tokens[:, -3:]
            cache = None
            candidates = torch.arange(len(green), device=device).expand(len(batch), -1)
            selected, nll, cost, evidence = [], [], [], []
            seen_contexts = [set() for _ in batch]
            running = torch.zeros((len(batch),), device=device, dtype=torch.float32)
            for _ in range(GENERATED):
                state = model(input_ids=tokens, past_key_values=cache, use_cache=True)
                cache = state.past_key_values
                base = state.logits[:, -1].float()
                base[:, special] = -torch.inf
                normalizer = torch.logsumexp(base, dim=1)
                bias = torch.full_like(running, intercept)
                if target is not None:
                    deficit = (target * len(evidence) - running) / math.sqrt(WINDOW)
                    bias = (bias + feedback * deficit).clamp(0, 1.50)
                log_green = torch.logsumexp(base[:, green], dim=1)
                p = (log_green - normalizer).exp().clamp(0, 1)
                perturbed = base.clone()
                perturbed[:, green] += bias[:, None]
                log_partition = torch.log1p(p * torch.expm1(bias))
                q = (log_green + bias - normalizer - log_partition).exp().clamp(0, 1)
                if restrict_candidates is not None:
                    perturbed = restrict_candidates(base, perturbed, green, bias, None)
                law = perturbed.softmax(dim=1)
                if restrict_candidates is None:
                    cost.append((bias * q - log_partition).clamp_min(0))
                else:
                    offset = (perturbed - base).nan_to_num()
                    actual_kl = (law * offset).sum(1) - perturbed.logsumexp(1) + normalizer
                    cost.append(actual_kl.clamp_min(0))
                index = race(clocks(context, candidates, keys, rho, "hires", eps=1e-7), law)
                if skip_repeats:
                    repeats = []
                    for seen, row_context in zip(seen_contexts, context.tolist()):
                        key = tuple(row_context)
                        repeats.append(key in seen)
                        seen.add(key)
                    repeat_mask = torch.tensor(repeats, device=device)
                    if any(repeats):
                        index[repeat_mask] = torch.multinomial(law[repeat_mask], 1)[:, 0]
                nll.append(normalizer - base.gather(1, index[:, None])[:, 0])
                if target is not None:
                    observed = (native_weight * scores(context, index, keys, "hires").float()
                                + green_weight * green[index].float())
                    evidence.append(observed)
                    running += observed
                    if len(evidence) >= WINDOW:
                        running -= evidence.pop(0)
                selected.append(index)
                tokens = index[:, None]
                context = torch.cat((context[:, 1:], tokens), dim=1)
        for row, ids, mean_nll, mean_cost in zip(batch, torch.stack(selected, dim=1).tolist(),
                                               torch.stack(nll).mean(0).tolist(), torch.stack(cost).mean(0).tolist()):
            result.append(dict(article=row["article"], ids=ids, base_nll=mean_nll, tilt_kl=mean_cost))
        if start == 0 or start + batch_size >= len(cases) or (start // batch_size + 1) % 8 == 0:
            print(f"rho {rho:.2f} / tilt {intercept:.3f} / adaptive {target is not None}: {min(start+batch_size,len(cases))}/{len(cases)}", flush=True)
    return result


def score_rows(rows, tokenizer, green_ids, offsets, keys, copula_scores, edit_fraction=0, edit_seed="crop-edit-1"):
    import numpy as np
    import torch

    for length in LENGTHS:
        contexts, tokens, owners, green_scores = [], [], [], []
        for i, row in enumerate(rows):
            start = offsets[row["article"]][length]
            crop = row["ids"][start:start+length]
            if edit_fraction:
                seed = f"{edit_seed}:{row['article']}:{length}"
                delete = set(random.Random(seed).sample(range(len(crop)), round(edit_fraction*len(crop))))
                crop = [token for j, token in enumerate(crop) if j not in delete]
            visible = tokenizer.decode(crop, skip_special_tokens=True)
            ids = tokenizer.encode(visible, add_special_tokens=False)
            green_scores.append((sum(token in green_ids for token in ids) - len(ids) * GAMMA)
                                / math.sqrt(len(ids) * GAMMA * (1-GAMMA)) if ids else -20.0)
            for pair in dict.fromkeys(zip(ids, ids[1:], ids[2:], ids[3:])):
                contexts.append(pair[:3])
                tokens.append(pair[3])
                owners.append(i)
        per_token = copula_scores(torch.tensor(contexts), torch.tensor(tokens), keys, "hires").numpy()
        totals = np.bincount(owners, weights=per_token, minlength=len(rows))
        counts = np.bincount(owners, minlength=len(rows))
        tail = torch.special.gammaincc(torch.from_numpy(counts.clip(1, None)).double(),
                                      torch.from_numpy(totals))
        tail = torch.where(torch.from_numpy(counts > 0), tail, 1.0)
        native = -tail.clamp(1e-200, 1).log().numpy()
        copula_z = -torch.special.ndtri(tail.clamp(1e-12, 1-1e-12)).numpy()
        for row, a, b, z in zip(rows, native, green_scores, copula_z):
            suffix = "_edit" if edit_fraction else ""
            row.setdefault("scores", {}).setdefault(length, {}).update({
                f"native{suffix}": float(a), f"green{suffix}": float(b), f"joint{suffix}": float(z + b)})
    for row in rows:
        ids = row["ids"]
        row["text"] = tokenizer.decode(ids, skip_special_tokens=True)
        row["repetition"] = 1 - len(set(zip(ids, ids[1:], ids[2:]))) / (len(ids)-2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    parser.add_argument("--dev", type=int, default=24)
    parser.add_argument("--calibration", type=int, default=320)
    parser.add_argument("--test", type=int, default=240)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--seed", type=int, default=62831)
    parser.add_argument("--copula-key", type=int, default=523711)
    parser.add_argument("--green-key", default="crop-textseal-joint-1")
    parser.add_argument("--edit-study", action="store_true")
    parser.add_argument("--delete-fraction", type=float, default=0.20)
    parser.add_argument("--hybrid-bias", type=float)
    parser.add_argument("--feedback", type=float)
    parser.add_argument("--feedback-signal", choices=("native", "joint"), default="native")
    args = parser.parse_args()

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ops = load_reference(args.reference)
    keys = [args.copula_key, args.copula_key + 12345]
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, local_files_only=True).to("cuda").eval()
    n = model.config.vocab_size
    ranked = sorted(range(n), key=lambda i: hashlib.sha256(f"{args.green_key}:{i}".encode()).digest())
    green_ids = set(ranked[:n//2])
    green = torch.zeros(n, device=model.device, dtype=torch.bool)
    green[list(green_ids)] = True
    special = list(set(tokenizer.all_special_ids) | set(range(len(tokenizer), n)))
    excluded = [json.loads(line) for path in args.exclude_manifest for line in path.read_text().splitlines()]
    cases = read_articles(args.source, args.dev + args.calibration + args.test, tokenizer, args.seed, excluded)
    dev = cases[:args.dev]
    cal = cases[args.dev:args.dev + args.calibration]
    test = cases[args.dev + args.calibration:]
    args.out.mkdir(parents=True)
    settings = vars(args).copy()
    hybrid_rho = 0.98
    fixed_tilt = args.hybrid_bias if args.hybrid_bias is not None else (0.82 if args.edit_study else 0.45)
    feedback = args.feedback if args.feedback is not None else (0.16 if args.edit_study else 0.45)
    native_weight = (1-args.delete_fraction)**3 if args.feedback_signal == "joint" else 1.0
    green_weight = 2.0 if args.feedback_signal == "joint" else 0.0
    settings.update(copula_keys=keys, fixed_hybrid_bias=fixed_tilt, hybrid_rho=hybrid_rho,
                    feedback=feedback, edit_fraction=args.delete_fraction if args.edit_study else 0,
                    feedback_native_weight=native_weight, feedback_green_weight=green_weight,
                    fpr_target=FPR, primary_crop=WINDOW,
                    source_sampler_sha256=hashlib.sha256((args.reference / "textseal/watermarking/core.py").read_bytes()).hexdigest())
    (args.out/"settings.json").write_text(json.dumps(settings, indent=2, default=str)+"\n")
    write_rows(args.out/"prompt_manifest.jsonl", [dict(split=label, **r) for label, rows in
               (("dev",dev),("calibration",cal),("test",test)) for r in rows])
    rng = random.Random(args.seed+1)
    offsets = {r["article"]:{length:rng.randrange(GENERATED-length+1) for length in LENGTHS} for r in cases}

    def run(rows, rho, bias=0, rate=None, seed=args.seed+2, skip=False):
        return generate_copula(model, rows, green, special, args.batch, seed, keys, ops, rho, bias, rate,
                               skip, feedback, native_weight, green_weight)

    reference = run(dev, hybrid_rho, fixed_tilt, skip=args.edit_study)
    budget = float(np.mean([r["tilt_kl"] for r in reference]))
    def measure_evidence(rows):
        ids = torch.tensor([r["ids"] for r in rows]).unfold(1, 4, 1).reshape(-1, 4)
        native_mean = ops[1](ids[:, :3], ids[:, 3], keys, "hires").mean().item()
        green_mean = sum(token in green_ids for r in rows for token in r["ids"]) / (len(rows) * GENERATED)
        return native_weight * native_mean + green_weight * green_mean
    rate = measure_evidence(reference)
    options = []
    for bias in (0.45*fixed_tilt, 0.75*fixed_tilt, fixed_tilt, 1.22*fixed_tilt):
        rows = run(dev, hybrid_rho, bias, rate, skip=args.edit_study)
        options.append((bias, float(np.mean([r["tilt_kl"] for r in rows]))))
    for _ in range(2 if args.edit_study else 0):
        lower = max((v for v in options if v[1]<budget), key=lambda v:v[1], default=None)
        upper = min((v for v in options if v[1]>budget), key=lambda v:v[1], default=None)
        if lower is not None and upper is not None:
            value = lower[0] + (upper[0]-lower[0])*(budget-lower[1])/(upper[1]-lower[1])
            rows = run(dev, hybrid_rho, value, rate, skip=True)
            options.append((value, float(np.mean([r["tilt_kl"] for r in rows]))))
    adaptive_bias = min(options, key=lambda row: abs(row[1]-budget))[0]
    settings.update(adaptive_bias=adaptive_bias, observed_target=rate, development_tilt_kl=budget,
                    development_adaptive_options=options)
    (args.out/"settings.json").write_text(json.dumps(settings, indent=2, default=str)+"\n")

    negative = generate(model, cal, green, special, "clean", 0, args.batch, args.seed+3)
    def score(records):
        score_rows(records, tokenizer, green_ids, offsets, keys, ops[1])
        if args.edit_study:
            score_rows(records, tokenizer, green_ids, offsets, keys, ops[1], settings["edit_fraction"])

    score(negative)
    write_rows(args.out/"calibration.jsonl", negative)
    detectors = ("native", "green", "joint")
    if args.edit_study:
        detectors += ("native_edit", "green_edit", "joint_edit")
    cut = {length: {detector: sorted((r["scores"][length][detector] for r in negative), reverse=True)[int(FPR*len(negative))]
                    for detector in detectors} for length in LENGTHS}
    runs = {}
    modes = ("clean", "unigram", "textseal2_090", "textseal2_098", "fixed_hybrid", "adaptive_hybrid")
    if args.edit_study:
        modes += ("textseal2_098_skip",)
    for mode in modes:
        print(f"Evaluating {mode}", flush=True)
        if mode in ("clean", "unigram"):
            rows = generate(model, test, green, special, "clean" if mode == "clean" else "fixed",
                            1.05, args.batch, args.seed+4)
            for r in rows:
                r["tilt_kl"] = float(np.mean(r["kl"]))
        else:
            rho, bias, target = {"textseal2_090": (.9, 0, None), "textseal2_098": (.98, 0, None),
                "textseal2_098_skip": (.98, 0, None), "fixed_hybrid": (hybrid_rho, fixed_tilt, None),
                "adaptive_hybrid": (hybrid_rho, adaptive_bias, rate)}[mode]
            skip = mode.endswith("_skip") or (args.edit_study and mode.endswith("_hybrid"))
            rows = run(test, rho, bias, target, seed=args.seed+4, skip=skip)
        score(rows)
        for row in rows:
            row["crop_starts"] = offsets[row["article"]]
        write_rows(args.out/f"{mode}.jsonl", rows)
        runs[mode] = rows

    sample = np.random.default_rng(args.seed+5).integers(0, len(test), (2500, len(test)))
    def ci(values):
        values = np.asarray(values, dtype=float)
        return [float(values.mean()), *np.quantile(values[sample].mean(axis=1), [.025, .975]).tolist()]
    def hits(rows, length, detector):
        return np.array([r["scores"][length][detector] > cut[length][detector] for r in rows], dtype=float)
    results = {mode: {"base_nll": ci([r["base_nll"] for r in rows]), "repeat": ci([r["repetition"] for r in rows]),
                      "tilt_kl": float(np.mean([r["tilt_kl"] for r in rows])),
                      "detected": {length: {d: ci(hits(rows, length, d)) for d in detectors} for length in LENGTHS}}
               for mode, rows in runs.items()}
    contrasts = {baseline: ci(hits(runs["adaptive_hybrid"], WINDOW, "joint") - hits(runs[baseline], WINDOW, detector))
                 for baseline, detector in (("unigram", "green"), ("textseal2_090", "native"),
                    ("textseal2_098", "native"), ("fixed_hybrid", "joint"))}
    output = dict(settings=settings, thresholds=cut, results=results, paired_50_token_differences=contrasts)
    if args.edit_study:
        edit_baselines = (("unigram", "green_edit"), ("textseal2_090", "native_edit"),
                          ("textseal2_098", "native_edit"), ("textseal2_098_skip", "native_edit"),
                          ("fixed_hybrid", "joint_edit"))
        output["paired_50_token_then_delete_differences"] = {
            baseline: ci(hits(runs["adaptive_hybrid"], WINDOW, "joint_edit") - hits(runs[baseline], WINDOW, detector))
            for baseline, detector in edit_baselines}
        operating_point = {}
        for mode, detector in (*edit_baselines, ("adaptive_hybrid", "joint_edit")):
            positive = np.array([r["scores"][WINDOW][detector] for r in runs[mode]])
            negative = np.array([r["scores"][WINDOW][detector] for r in runs["clean"]])

            def roc_tpr(pos, neg):
                k = neg.shape[-1] - math.ceil(FPR * neg.shape[-1])
                limit = np.partition(neg, k, axis=-1)[..., k, None]
                boundary = (FPR-(neg>limit).mean(axis=-1))/(neg==limit).mean(axis=-1)
                return (pos>limit).mean(axis=-1) + boundary*(pos==limit).mean(axis=-1)

            operating_point[mode] = (float(roc_tpr(positive, negative)), roc_tpr(positive[sample], negative[sample]))
        overall, posterior = operating_point["adaptive_hybrid"]
        output["holdout_roc_tpr_at_exact_5pct"] = {mode: {"estimate": value,
            "adaptive_minus": [overall-value, *np.quantile(posterior-samples, [.025,.975]).tolist()]}
            for mode, (value,samples) in operating_point.items()}
    text = json.dumps(output, indent=2, default=str)
    (args.out/"metrics.json").write_text(text+"\n")
    print(text, flush=True)
    print("TextSeal2 comparison completed", flush=True)


if __name__ == "__main__":
    main()
