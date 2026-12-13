"""Run a single-GPU pilot for random-contiguous-crop watermark detection."""

import argparse
import hashlib
import json
import math
import random
from collections import deque
from pathlib import Path


MODEL = "facebook/opt-1.3b"
PROMPT, GENERATED, WINDOW = 50, 200, 50
GAMMA, DELTA, MAX_DELTA = 0.5, 1.5, 2.5


def read_splits(tokenizer, sizes):
    from datasets import load_dataset

    rows = iter(load_dataset("allenai/c4", "realnewslike", split="validation", streaming=True))
    seen = set()
    for size in sizes:
        split = []
        while len(split) < size:
            row = next(rows)
            ids = tokenizer.encode(row["text"], add_special_tokens=False, max_length=250, truncation=True)
            if len(ids) < PROMPT + GENERATED:
                continue
            prefix = tuple(ids[:PROMPT])
            if prefix in seen:
                continue
            seen.add(prefix)
            split.append(ids)
        yield split


def generate(model, rows, green, mode, target, batch_size, seed):
    import torch

    results = []
    generator = torch.Generator(device="cuda").manual_seed(seed)
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        with torch.inference_mode():
            tokens = torch.tensor([row[:PROMPT] for row in batch], device="cuda")
            cache = None
            history = deque()
            running_gain = torch.zeros(len(batch), device="cuda")
            gains, costs, output = [], [], []
            for _ in range(GENERATED):
                prediction = model(input_ids=tokens, past_key_values=cache, use_cache=True)
                cache = prediction.past_key_values
                logits = prediction.logits[:, -1].float()
                p = logits.softmax(dim=-1)[:, green].sum(dim=-1).clamp(1e-7, 1 - 1e-7)
                log_odds = torch.logit(p)
                if mode == "fixed":
                    bias = torch.full_like(p, DELTA)
                else:
                    need = torch.full_like(p, target)
                    if mode == "window":
                        need = ((len(history) + 1) * target - running_gain).clamp_min(0)
                    goal = (p + need).clamp_max(1 - 1e-7)
                    bias = (torch.logit(goal) - log_odds).clamp(0, MAX_DELTA)
                q = (log_odds + bias).sigmoid()
                gain = q - p
                kl = bias * q - torch.log1p(p * torch.expm1(bias))
                logits[:, green] += bias[:, None]
                tokens = torch.multinomial(logits.softmax(dim=-1), 1, generator=generator)
                output.append(tokens)
                costs.append(kl)
                gains.append(gain)
                if mode == "window":
                    history.append(gain)
                    running_gain = running_gain + gain
                    if len(history) == WINDOW:
                        running_gain = running_gain - history.popleft()
        for ids, kl_trace, gain_trace in zip(
            torch.cat(output, dim=1).tolist(),
            torch.stack(costs, dim=1).tolist(),
            torch.stack(gains, dim=1).tolist(),
        ):
            results.append({"ids": ids, "kl": kl_trace, "gain": gain_trace})
    return results


def trace_mean(records, field):
    return sum(sum(record[field]) for record in records) / (len(records) * GENERATED)


def detect(ids, start, tokenizer, green_ids):
    visible = tokenizer.decode(ids[start:start + WINDOW], skip_special_tokens=True)
    observed = tokenizer.encode(visible, add_special_tokens=False)
    if not observed:
        return -math.inf
    count = sum(green_ids[token] for token in observed)
    return (count - GAMMA * len(observed)) / math.sqrt(GAMMA * (1 - GAMMA) * len(observed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("watermark_pilot"))
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("PyTorch cannot access CUDA on this host")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda").eval()
    vocab = model.config.vocab_size
    ranked = sorted(range(vocab), key=lambda token: hashlib.sha256(f"pilot-key-1:{token}".encode()).digest())
    selected = set(ranked[:int(GAMMA * vocab)])
    green_ids = [token in selected for token in range(vocab)]
    green = torch.tensor(green_ids, dtype=torch.bool, device="cuda")
    tune, test, calibration, negative_test = read_splits(tokenizer, (24, args.samples, 1000, 1000))
    rng = random.Random(42)
    starts = [[rng.randrange(GENERATED - WINDOW + 1) for _ in rows] for rows in (test, calibration, negative_test)]
    negative_scores = [
        [detect(row[PROMPT:], offset, tokenizer, green_ids) for row, offset in zip(rows, offsets)]
        for rows, offsets in zip((calibration, negative_test), starts[1:])
    ]
    cutoff = sorted(negative_scores[0], reverse=True)[len(calibration) // 100]
    fpr = sum(score > cutoff for score in negative_scores[1]) / len(negative_test)
    args.out.mkdir(parents=True, exist_ok=True)

    reference = generate(model, tune, green, "fixed", 0, args.batch_size, 14)
    budget = trace_mean(reference, "kl")
    reference_gain = trace_mean(reference, "gain")
    print(f"Tuning KL target={budget:.5f} and reference gain={reference_gain:.5f}", flush=True)
    summary = {"settings": {"model": MODEL, "key_count": 1, "window": WINDOW, "threshold": cutoff,
                            "test_samples": len(test), "calibration_negatives": len(calibration),
                            "test_negatives": len(negative_test), "fpr": fpr}}
    for mode in ("fixed", "pointwise", "window"):
        target = 0.0
        if mode != "fixed":
            candidates = [reference_gain * factor for factor in (0.6, 0.8, 1.0, 1.2, 1.4)]
            measurements = []
            for value in candidates:
                pilot = generate(model, tune, green, mode, value, args.batch_size, 14)
                measurements.append((abs(trace_mean(pilot, "kl") - budget), value))
            target = min(measurements)[1]
        records = generate(model, test, green, mode, target, args.batch_size, 15)
        for record, offset in zip(records, starts[0]):
            score = detect(record["ids"], offset, tokenizer, green_ids)
            record.update(crop_start=offset, score=score if math.isfinite(score) else None, detected=score > cutoff)
        metrics = {"target": target, "kl": trace_mean(records, "kl"),
                   "tpr_at_nominal_fpr_1pct": sum(row["detected"] for row in records) / len(records)}
        summary[mode] = metrics
        (args.out / f"{mode}.jsonl").write_text("\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8")
        (args.out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(mode, metrics, f"actual_fpr={fpr:.5f}", flush=True)


if __name__ == "__main__":
    main()
