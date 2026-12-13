"""Evaluate paired OPT continuations with lexical and independent-LM metrics."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np


WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n{2,}")
METHODS = ("clean", "unigram", "textseal2", "textseal2_short_context", "fixed_hybrid",
           "mixed_hybrid", "textseal", "morphmark", "synthid", "dualga")


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def duplicate_fraction(sequence, width):
    grams = list(zip(*(sequence[offset:] for offset in range(width))))
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def moving_diversity(words, window=30):
    if len(words) < window:
        return len(set(words)) / len(words) if words else 0.0
    counts = Counter(words[:window])
    total = len(counts)
    for old, new in zip(words, words[window:]):
        counts[old] -= 1
        if counts[old] == 0:
            del counts[old]
        counts[new] += 1
        total += len(counts)
    return total / (window * (len(words) - window + 1))


def lexical_metrics(text, ids):
    words = WORD.findall(text.casefold())
    sentences = [tuple(WORD.findall(s.casefold())) for s in SENTENCE_END.split(text)]
    sentences = [s for s in sentences if len(s) >= 5]
    repeated_loop = any(words[start:start + width] == words[start + width:start + 2 * width]
                        == words[start + 2 * width:start + 3 * width]
                        for width in range(2, 9) for start in range(len(words) - 3 * width + 1))
    repeat_word3 = duplicate_fraction(words, 3)
    return dict(words=len(words), mattr30=moving_diversity(words),
                repeat_word2=duplicate_fraction(words, 2), repeat_word3=repeat_word3,
                repeat_word4=duplicate_fraction(words, 4), repeat_opt3=duplicate_fraction(ids, 3),
                heavy_repeat_word3=float(repeat_word3 >= .20), visible_loop=float(repeated_loop),
                any_duplicate_sentence=float(len(sentences) != len(set(sentences))))


def external_loss(model, tokenizer, examples, batch_size):
    import torch

    results = []
    with torch.inference_mode():
        for start in range(0, len(examples), batch_size):
            batch = examples[start:start + batch_size]
            sequences = [prefix + continuation for prefix, continuation in batch]
            width = max(map(len, sequences))
            ids = torch.full((len(batch), width), tokenizer.eos_token_id, dtype=torch.long, device=model.device)
            attention = torch.zeros_like(ids)
            target = torch.zeros((len(batch), width - 1), dtype=torch.bool, device=model.device)
            for i, ((prefix, continuation), sequence) in enumerate(zip(batch, sequences)):
                ids[i, :len(sequence)] = torch.tensor(sequence, device=model.device)
                attention[i, :len(sequence)] = 1
                target[i, len(prefix) - 1:len(sequence) - 1] = True
            hidden = model.model(input_ids=ids, attention_mask=attention, use_cache=False).last_hidden_state
            for i, (_, continuation) in enumerate(batch):
                selected = hidden[i, :-1][target[i]]
                if not len(continuation):
                    raise ValueError("Continuation must contain at least one scoring token")
                logits = model.lm_head(selected).float()
                gold = ids[i, 1:][target[i]]
                loss = torch.nn.functional.cross_entropy(logits, gold, reduction="sum").item()
                results.append((loss, len(continuation)))
    return np.asarray(results)


def estimate(sample, bootstrap):
    return dict(value=float(sample.mean()), ci95=np.quantile(sample[bootstrap].mean(axis=1), [.025, .975]).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("multi-fresh"))
    parser.add_argument("--opt-tokenizer", required=True)
    parser.add_argument("--scorer", required=True)
    parser.add_argument("--dualga", type=Path, default=Path("multi-dualga/dualga.jsonl"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--candidate", default="mixed_hybrid")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    opt = AutoTokenizer.from_pretrained(args.opt_tokenizer, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(args.scorer, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.scorer, dtype=torch.float16, local_files_only=True).to("cuda").eval()
    manifests = [row for row in read(args.run / "prompt_manifest.jsonl") if row["split"] == "test"][:args.limit]
    articles = [row["article"] for row in manifests]
    prefixes = opt.batch_decode([row["ids"] for row in manifests], skip_special_tokens=True)
    prefix_ids = tokenizer(prefixes, add_special_tokens=False).input_ids
    assert all(prefix_ids)
    bootstrap = np.random.default_rng(2501831).integers(0, len(articles), (4000, len(articles)))
    outputs = {}
    for method in args.methods:
        path = args.run / f"{method}.jsonl"
        if method == "dualga" and not path.is_file():
            path = args.dualga
        rows = read(path)[:args.limit]
        assert [row["article"] for row in rows] == articles
        decoded = opt.batch_decode([row["ids"] for row in rows], skip_special_tokens=True)
        output_ids = tokenizer(decoded, add_special_tokens=False).input_ids
        external = external_loss(model, tokenizer, list(zip(prefix_ids, output_ids)), args.batch)
        lexical = [lexical_metrics(text, row["ids"]) for text, row in zip(decoded, rows)]
        results = {key: np.asarray([row[key] for row in lexical]) for key in lexical[0]}
        results["opt_nll"] = np.asarray([row["base_nll"] for row in rows])
        results["external_nll"] = external[:, 0] / external[:, 1]
        results["external_sum"] = external[:, 0]
        results["external_count"] = external[:, 1]
        outputs[method] = results
        print(f"Quality measured for {method} on {len(rows)} articles", flush=True)

    report = dict(articles=len(articles), scorer=args.scorer, score_prompt=False,
                  continuation_boundary="Encode prompt and completion separately, then concatenate tokens.",
                  confidence="4000 paired nonparametric bootstrap resamples over articles.", summaries={}, contrasts={})
    skip = {"external_sum", "external_count"}
    for method, results in outputs.items():
        summary = {key: estimate(values, bootstrap) for key, values in results.items() if key not in skip}
        summary["opt_ppl"] = float(np.exp(results["opt_nll"].mean()))
        summary["external_corpus_ppl"] = float(np.exp(results["external_sum"].sum() / results["external_count"].sum()))
        report["summaries"][method] = summary
    references = ("clean", "textseal2", "textseal2_short_context", "fixed_hybrid", "fixed_mixed", "short_context")
    for reference in (name for name in references if name in outputs and name != args.candidate):
        diffs = {key: estimate(values - outputs[reference][key], bootstrap)
                 for key, values in outputs[args.candidate].items() if key not in skip}
        pairs = []
        for method in (args.candidate, reference):
            results = outputs[method]
            pairs.append(results["external_sum"][bootstrap].sum(1) / results["external_count"][bootstrap].sum(1))
        observed = report["summaries"][args.candidate]["external_corpus_ppl"] / report["summaries"][reference]["external_corpus_ppl"]
        diffs["external_relative_ppl"] = dict(value=observed - 1, ci95=np.quantile(np.expm1(pairs[0]-pairs[1]), [.025, .975]).tolist())
        report["contrasts"][f"{args.candidate}_minus_{reference}"] = diffs
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
