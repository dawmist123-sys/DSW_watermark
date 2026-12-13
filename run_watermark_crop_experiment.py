"""Compare cumulative, block, and sliding-window watermark control under cropping."""

import argparse
import hashlib
import json
import math
import random
import re
from pathlib import Path

from run_text_watermark_pilot import GAMMA, GENERATED, PROMPT, WINDOW, trace_mean


MODES = ("fixed", "global", "block", "sliding")
FEEDBACK = ("observed", "centered", "two_windows")
LENGTHS = (30, WINDOW, 80, GENERATED)
FIXED_BIAS, MAX_BIAS, RECOVERY = 1.5, 3.0, 12
FPR = 0.05


def read_articles(source, needed, tokenizer, seed, excluded=()):
    import pyarrow.parquet as pq

    titles = {row["article"] for row in excluded}
    prefixes = {tuple(row["ids"]) for row in excluded}
    articles = []
    title, parts = None, []
    heading = re.compile(r"^=\s+([^=]+?)\s+=$")

    def save():
        if title is None or title in titles:
            return
        text = "\n\n".join(parts[:10])
        tokens = tokenizer.encode(text, add_special_tokens=False, truncation=True, max_length=PROMPT + GENERATED)
        prefix = tuple(tokens[:PROMPT])
        if len(tokens) >= PROMPT + GENERATED and prefix not in prefixes:
            titles.add(title)
            prefixes.add(prefix)
            articles.append({"article": title, "ids": tokens[:PROMPT]})

    for batch in pq.ParquetFile(source).iter_batches(columns=["text"], batch_size=512):
        for paragraph in batch.column(0).to_pylist():
            line = paragraph.strip()
            match = heading.fullmatch(line)
            if match:
                save()
                if len(articles) == needed:
                    random.Random(seed).shuffle(articles)
                    return articles
                title, parts = match.group(1), []
            elif line and not line.startswith("=") and len(parts) < 10:
                parts.append(line)
    raise ValueError(f"Found only {len(articles)} suitable articles, need {needed}")


def generate(model, cases, green, special, mode, target, batch_size, seed, evidence_rate=0.0):
    import torch

    results = []
    for start in range(0, len(cases), batch_size):
        batch = cases[start:start + batch_size]
        rng = torch.Generator(device=model.device).manual_seed(seed + start)
        with torch.inference_mode():
            tokens = torch.tensor([row["ids"] for row in batch], device=model.device)
            cache = None
            running = torch.zeros(len(batch), device=model.device)
            history, outputs, gains, costs, surprises = [], [], [], [], []
            evidence_history = []
            evidence_windows = (30, WINDOW) if mode == "two_windows" else (WINDOW,)
            evidence_totals = {length: torch.zeros_like(running) for length in evidence_windows}
            for step in range(GENERATED):
                state = model(input_ids=tokens, past_key_values=cache, use_cache=True)
                cache = state.past_key_values
                logits = state.logits[:, -1].float()
                logits[:, special] = -torch.inf
                log_green = torch.logsumexp(logits[:, green], dim=1)
                log_red = torch.logsumexp(logits[:, ~green], dim=1)
                log_odds = log_green - log_red
                p = log_odds.sigmoid()
                if mode == "fixed":
                    bias = torch.full_like(p, target)
                elif mode == "clean":
                    bias = torch.zeros_like(p)
                elif mode in FEEDBACK:
                    corrections = [(evidence_rate * min(step, length - 1) - evidence_totals[length])
                                   / math.sqrt(length) for length in evidence_windows]
                    bias = (torch.full_like(p, target) + 0.65 * sum(corrections) / len(corrections)).clamp(0, MAX_BIAS)
                else:
                    if mode == "block" and step % WINDOW == 0:
                        history.clear()
                        running.zero_()
                    deficit = target * len(history) - running
                    desired = (p + (target + deficit / RECOVERY).clamp_min(0)).clamp(1e-7, 1 - 1e-7)
                    bias = (torch.logit(desired) - log_odds).clamp(0, MAX_BIAS)
                q = (log_odds + bias).sigmoid()
                gain = q - p
                costs.append((bias * q - torch.log1p(p * torch.expm1(bias))).clamp_min(0))
                gains.append(gain)
                logits[:, green] += bias[:, None]
                tokens = torch.multinomial(logits.softmax(dim=-1), 1, generator=rng)
                green_hit = green[tokens.squeeze(1)]
                chosen = logits.gather(1, tokens).squeeze(1) - bias * green_hit
                surprises.append(torch.logaddexp(log_green, log_red) - chosen)
                if mode in FEEDBACK:
                    observed = green_hit.float() - p if mode == "centered" else green_hit.float()
                    evidence_history.append(observed)
                    for length in evidence_windows:
                        evidence_totals[length] += observed
                        if len(evidence_history) >= length:
                            evidence_totals[length] -= evidence_history[-length]
                    if len(evidence_history) >= WINDOW:
                        evidence_history.pop(0)
                outputs.append(tokens)
                if mode in ("global", "block", "sliding"):
                    history.append(gain)
                    running += gain
                    if mode == "sliding" and len(history) == WINDOW:
                        running -= history.pop(0)
        for row, ids, kl, gain, nll in zip(batch, torch.cat(outputs, dim=1).tolist(),
                                          torch.stack(costs, dim=1).tolist(), torch.stack(gains, dim=1).tolist(),
                                          torch.stack(surprises).mean(0).tolist()):
            results.append({"article": row["article"], "ids": ids, "kl": kl, "gain": gain, "base_nll": nll})
        if start == 0 or start + batch_size >= len(cases) or (start // batch_size + 1) % 8 == 0:
            print(f"{mode} target={target:.4f}: {min(start + batch_size, len(cases))}/{len(cases)}", flush=True)
    return results


def attach_scores(rows, tokenizer, green_ids, offsets):
    import numpy as np

    for row in rows:
        ids = row["ids"]
        row["text"] = tokenizer.decode(ids, skip_special_tokens=True)
        row["scores"] = {}
        for length in LENGTHS:
            start = offsets[row["article"]][length]
            visible = tokenizer.decode(ids[start:start+length], skip_special_tokens=True)
            observed = tokenizer.encode(visible, add_special_tokens=False)
            score = ((sum(token in green_ids for token in observed) - GAMMA * len(observed))
                     / math.sqrt(len(observed) * GAMMA * (1 - GAMMA))) if observed else None
            row["scores"][length] = score
        counts = np.r_[0, np.cumsum([token in green_ids for token in ids])]
        window_counts = counts[WINDOW:] - counts[:-WINDOW]
        row["window_q10_raw_ids"] = float(np.quantile((window_counts - WINDOW * GAMMA)
                                                       / math.sqrt(WINDOW * GAMMA * (1 - GAMMA)), .10))
        gains = np.r_[0, np.cumsum(row["gain"])]
        row["window_q10_expected_gain"] = float(np.quantile(gains[WINDOW:] - gains[:-WINDOW], .10))
        row["repeated_trigram_fraction"] = 1 - len(set(zip(ids, ids[1:], ids[2:]))) / (len(ids) - 2)


def thresholds(calibration):
    return {length: sorted((row["scores"][length] if row["scores"][length] is not None else -math.inf
                            for row in calibration), reverse=True)[int(FPR * len(calibration))] for length in LENGTHS}


def summarize(runs, cutoff, seed):
    import numpy as np

    sample = np.random.default_rng(seed).integers(0, len(runs["clean"]), (2000, len(runs["clean"])))
    fixed = runs["fixed"]

    def ci(values):
        values = np.asarray(values, dtype=float)
        return [float(values.mean()), *np.quantile(values[sample].mean(axis=1), [0.025, 0.975]).tolist()]

    def detected(row, length):
        score = row["scores"][length]
        return score is not None and score > cutoff[length]

    result = {}
    for mode, rows in runs.items():
        assert [r["article"] for r in rows] == [r["article"] for r in fixed]
        result[mode] = {
            "kl_per_token": trace_mean(rows, "kl"), "gain_per_token": trace_mean(rows, "gain"),
            "full_score_mean": float(np.mean([r["scores"][GENERATED] for r in rows if r["scores"][GENERATED] is not None])),
            "q10_raw_window_score": ci([r["window_q10_raw_ids"] for r in rows]),
            "q10_expected_window_gain": ci([r["window_q10_expected_gain"] for r in rows]),
            "base_nll_per_token": ci([r["base_nll"] for r in rows]),
            "repeated_trigram_fraction": ci([r["repeated_trigram_fraction"] for r in rows]),
            "detected": {length: ci([detected(row, length) for row in rows]) for length in LENGTHS},
            "tpr_difference_vs_fixed": {length: ci([int(detected(row, length)) - int(detected(ref, length))
                                                    for row, ref in zip(rows, fixed)]) for length in LENGTHS},
        }
    result["primary_sliding_difference"] = {mode: ci([int(detected(a, WINDOW)) - int(detected(b, WINDOW))
                                                      for a, b in zip(runs["sliding"], runs[mode])])
                                            for mode in ("fixed", "global", "block") if mode in runs}
    for candidate in FEEDBACK:
        if candidate in runs:
            result[f"primary_{candidate}_difference"] = {
                mode: ci([int(detected(a, WINDOW)) - int(detected(b, WINDOW))
                          for a, b in zip(runs[candidate], runs[mode])])
                for mode in ("fixed", "block", "sliding") if mode in runs}
    return result


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--dev", default=24, type=int)
    parser.add_argument("--calibration", default=240, type=int)
    parser.add_argument("--test", default=160, type=int)
    parser.add_argument("--batch", default=24, type=int)
    parser.add_argument("--seed", default=1501, type=int)
    parser.add_argument("--key", default="crop-screen-1")
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    parser.add_argument("--low-strength", action="store_true")
    parser.add_argument("--evidence-feedback", action="store_true")
    parser.add_argument("--fixed-bias", type=float, default=FIXED_BIAS)
    args = parser.parse_args()
    if min(args.dev, args.calibration, args.test, args.batch) <= 0:
        parser.error("sample counts and batch size must be positive")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    excluded = [json.loads(row) for path in args.exclude_manifest
                for row in path.read_text(encoding="utf-8").splitlines()]
    rows = read_articles(args.source, args.dev + args.calibration + args.test, tokenizer, args.seed, excluded)
    dev = rows[:args.dev]
    calibration = rows[args.dev:args.dev + args.calibration]
    test = rows[args.dev + args.calibration:]
    args.out.mkdir(parents=True)
    settings = dict(model=args.model, source=str(args.source), key=args.key, primary_crop=WINDOW,
                    prompt_tokens=PROMPT, generated_tokens=GENERATED, nominal_fpr=FPR, fixed_bias=args.fixed_bias,
                    max_bias=MAX_BIAS, recovery_tokens=RECOVERY, seed=args.seed, dev=args.dev,
                    calibration=args.calibration, test=args.test, batch=args.batch,
                    excluded_manifests=[str(path) for path in args.exclude_manifest],
                    low_strength=args.low_strength, evidence_feedback=args.evidence_feedback)
    (args.out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    write_rows(args.out / "prompt_manifest.jsonl", [{"split": name, **row} for name, split in
               (("dev", dev), ("calibration", calibration), ("test", test)) for row in split])

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, local_files_only=True).to("cuda").eval()
    vocab = model.config.vocab_size
    ranked = sorted(range(vocab), key=lambda i: hashlib.sha256(f"{settings['key']}:{i}".encode()).digest())
    green_ids = set(ranked[:int(vocab * GAMMA)])
    green = torch.zeros(vocab, device=model.device, dtype=torch.bool)
    green[list(green_ids)] = True
    special = list(set(tokenizer.all_special_ids) | set(range(len(tokenizer), vocab)))
    rng = random.Random(args.seed + 7)
    offsets = {r["article"]: {length: rng.randrange(GENERATED - length + 1) for length in LENGTHS} for r in rows}
    modes = ("fixed", "block", "sliding") if args.low_strength else MODES
    if args.evidence_feedback:
        modes = ("fixed", "block", "sliding", *FEEDBACK)
    fixed_bias = args.fixed_bias
    selection = []
    if args.low_strength:
        dev_clean = generate(model, dev, green, special, "clean", 0, args.batch, args.seed + 1)
        attach_scores(dev_clean, tokenizer, green_ids, offsets)
        dev_cutoff = thresholds(dev_clean)[WINDOW]
        for delta in (0.65, 0.85, 1.05, 1.25):
            trial = generate(model, dev, green, special, "fixed", delta, args.batch, args.seed + 1)
            attach_scores(trial, tokenizer, green_ids, offsets)
            tpr = sum(row["scores"][WINDOW] is not None and row["scores"][WINDOW] > dev_cutoff
                      for row in trial) / len(trial)
            selection.append((delta, tpr))
        fixed_bias = min(selection, key=lambda value: abs(value[1] - 0.65))[0]
        settings["fixed_bias"] = fixed_bias
        (args.out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        print(f"Development fixed sweep: {selection}, selected {fixed_bias}", flush=True)
    tuned = {}
    reference = generate(model, dev, green, special, "fixed", fixed_bias, args.batch, args.seed + 1)
    budget, target = trace_mean(reference, "kl"), trace_mean(reference, "gain")
    green_rate = sum(token in green_ids for row in reference for token in row["ids"]) / (len(reference) * GENERATED)
    print(f"Development reference: KL/token={budget:.5f}, gain/token={target:.5f}", flush=True)
    for mode in modes[1:]:
        trials = []
        evidence_rate = target if mode == "centered" else green_rate

        def evaluate_target(value):
            trial = generate(model, dev, green, special, mode, value, args.batch, args.seed + 1, evidence_rate)
            trials.append({"target": value, "kl_per_token": trace_mean(trial, "kl")})

        center = fixed_bias if mode in FEEDBACK else target
        for factor in (0.50, 0.75, 1.00, 1.25, 1.55):
            evaluate_target(center * factor)
        for _ in range(2):
            lower = max((row for row in trials if row["kl_per_token"] < budget),
                        key=lambda row: row["kl_per_token"], default=None)
            upper = min((row for row in trials if row["kl_per_token"] > budget),
                        key=lambda row: row["kl_per_token"], default=None)
            if lower is None or upper is None:
                break
            fraction = (budget - lower["kl_per_token"]) / (upper["kl_per_token"] - lower["kl_per_token"])
            evaluate_target(lower["target"] + fraction * (upper["target"] - lower["target"]))
        tuned[mode] = {"target": min(trials, key=lambda row: abs(row["kl_per_token"] - budget))["target"],
                       "evidence_rate": evidence_rate, "trials": trials}
    (args.out / "tuning.json").write_text(json.dumps({"reference_kl_per_token": budget,
        "fixed_bias_and_dev_tpr": selection, **tuned}, indent=2) + "\n", encoding="utf-8")

    negatives = generate(model, calibration, green, special, "clean", 0, args.batch, args.seed + 2)
    attach_scores(negatives, tokenizer, green_ids, offsets)
    write_rows(args.out / "calibration.jsonl", negatives)
    cutoff = thresholds(negatives)
    runs = {}
    for mode in ("clean", *modes):
        value = tuned[mode]["target"] if mode in tuned else fixed_bias if mode == "fixed" else 0
        evidence_rate = tuned[mode]["evidence_rate"] if mode in tuned else 0
        records = generate(model, test, green, special, mode, value, args.batch, args.seed + 3, evidence_rate)
        attach_scores(records, tokenizer, green_ids, offsets)
        for row in records:
            row["crop_starts"] = offsets[row["article"]]
        write_rows(args.out / f"{mode}.jsonl", records)
        runs[mode] = records
    metrics = {"settings": settings, "thresholds": cutoff, "results": summarize(runs, cutoff, args.seed + 4)}
    result = json.dumps(metrics, indent=2)
    (args.out / "metrics.json").write_text(result + "\n", encoding="utf-8")
    print(result, flush=True)
    print("Crop experiment completed", flush=True)


if __name__ == "__main__":
    main()
