"""Audit MorphMark and DualGA under the shared OPT fragment protocol."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binom
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from evaluate_watermark_attacks import align_lengths, edit, encode, matched_tpr
from evaluate_watermark_opt_natural import read_groups
from evaluate_watermark_optimization import channel_scores, edited_corpus, report_quality
from optimize_watermark_embedding import green_ids
from run_multicondition_watermark import read, roc_areas, transformed
from run_optimization_baselines import baseline_scorers, green_generator
from run_textseal_crop_comparison import load_reference


ATTACKS = ("crop", "delete_40", "replace_20", "composite_edit")
METHODS = ("morphmark_author", "dualga_026")


def author_greenlist(vocabulary, key):
    rng = torch.Generator(device="cuda").manual_seed(key)
    prf = torch.randperm(vocabulary, device="cuda", generator=rng).tolist()

    @lru_cache(maxsize=8192)
    def membership(previous):
        rng.manual_seed((key * prf[previous % vocabulary]) % vocabulary)
        selected = torch.randperm(vocabulary, device="cuda", generator=rng)[:vocabulary // 2]
        mask = torch.zeros(vocabulary, device="cuda", dtype=torch.bool)
        mask[selected] = True
        return mask.cpu().numpy()

    return membership


def green_hits(ids, lookup, dedup):
    pairs = list(zip(ids, ids[1:]))
    if dedup:
        pairs = list(dict.fromkeys(pairs))
    return sum(int(lookup(previous)[token]) for previous, token in pairs), len(pairs)


def dualga_membership(vocabulary, key):
    rng = torch.Generator()
    permutation = torch.empty(vocabulary, dtype=torch.long)
    mask = np.zeros(vocabulary, dtype=np.bool_)

    @lru_cache(maxsize=32768)
    def membership(previous):
        rng.manual_seed((key * 35317 + previous) % (2**64 - 1))
        torch.randperm(vocabulary, generator=rng, out=permutation)
        mask.fill(False)
        mask[permutation.numpy()[:vocabulary // 2]] = True
        return np.packbits(mask, bitorder="little")

    return membership


def dualga_hits(ids, lookup):
    pairs = dict.fromkeys(zip(ids, ids[1:]))
    hits = sum((int(lookup(previous)[token >> 3]) >> (token & 7)) & 1 for previous, token in pairs)
    return hits, len(pairs)


def green_score(documents, lookup, dedup=False, exact=False):
    hits, lengths = np.asarray([green_hits(ids, lookup, dedup) for ids in documents]).T
    if exact:
        return -binom.logsf(hits - 1, lengths, .5)
    return (hits - .5 * lengths) / np.sqrt(.25 * np.maximum(1, lengths))


def dualga_score(documents, lookup, exact=False):
    hits, lengths = np.asarray([dualga_hits(ids, lookup) for ids in documents]).T
    if exact:
        return -binom.logsf(hits - 1, lengths, .5)
    return (hits - .5 * lengths) / np.sqrt(.25 * np.maximum(1, lengths))


@torch.inference_mode()
def generate(model, cases, special, seed, lookup, method):
    for start in range(0, len(cases), 20):
        batch = cases[start:start + 20]
        rng = torch.Generator(device=model.device).manual_seed(seed + start)
        inputs = torch.tensor([row["ids"] for row in batch], device=model.device)
        delta = torch.ones(len(batch), device=model.device)
        cache = None
        tokens, losses, divergences, gains = [], [], [], []
        for _ in range(200):
            mask = torch.from_numpy(np.stack([np.asarray(lookup(t)) for t in inputs[:, -1].tolist()]))
            mask = mask.to(model.device)
            state = model(input_ids=inputs, past_key_values=cache, use_cache=True)
            cache = state.past_key_values
            logits = state.logits[:, -1].float()
            logits[:, special] = -torch.inf
            log_p = logits.log_softmax(dim=1)
            p = log_p.masked_fill(~mask, -torch.inf).logsumexp(dim=1).exp().clamp(0, 1)
            if method == "morphmark_author":
                r = torch.where(p >= .15, torch.expm1(1.30 * p), 0).clamp(max=1)
                q = p + r * (1 - p)
                green_factor = (1 + r * (1 - p) / p.clamp_min(1e-30)).log()
                red_factor = torch.log1p(-r)
            else:
                log_z = torch.log1p(p * torch.expm1(delta))
                green_factor = delta - log_z
                red_factor = -log_z
                q = (p * green_factor.exp()).clamp(0, 1)
                delta = (delta + .1 * (.26 - (q - p))).clamp(0, 15)
            log_weight = log_p + torch.where(mask, green_factor[:, None], red_factor[:, None])
            inputs = torch.multinomial(log_weight.softmax(dim=1), 1, generator=rng)
            tokens.append(inputs)
            losses.append(-log_p.gather(1, inputs).squeeze(1))
            divergences.append((q * green_factor + torch.nan_to_num((1 - q) * red_factor, nan=0)).clamp_min(0))
            gains.append(q - p)
        columns = (torch.cat(tokens, dim=1).tolist(), *(torch.stack(values).mean(dim=0).tolist()
                    for values in (losses, divergences, gains)))
        for row, ids, loss, cost, gain in zip(batch, *columns):
            yield dict(article=row["article"], ids=ids, base_nll=loss, tilt_kl=cost, expected_green_gain=gain)
        print(method, min(start + len(batch), len(cases)), "/", len(cases), flush=True)


def measure(positives, negatives, calibration):
    report = roc_areas(positives, negatives)
    for level in (.01, .05):
        threshold = np.sort(calibration)[::-1][int(level * len(calibration))]
        report[str(level)] = {
            "matched_tpr": float(matched_tpr(positives, negatives, level)),
            "heldout_fpr": float((negatives > threshold).mean()),
            "heldout_tpr": float((positives > threshold).mean()),
        }
    return report


def evaluate(clean, calibration, sources, scorers, tokenizer, seed):
    reports = {}
    for length in (30, 50, 80, 200):
        for attack in (("crop",) if length == 200 else ATTACKS):
            raw = {"clean": edited_corpus(clean, length, attack, seed, tokenizer)}
            for name, (rows, _) in sources.items():
                documents = []
                for i, row in enumerate(rows):
                    noise = clean[(i + 1) % len(clean)]["ids"]
                    documents.append(edit(row, noise, length, attack, tokenizer) if attack == "composite_edit" else
                                     encode(tokenizer, transformed(row, noise, length, attack, seed)))
                raw[name] = documents
            aligned = align_lengths(raw, length)
            null = edited_corpus(calibration, length, attack, seed, tokenizer)
            reports[f"{length}/{attack}"] = {name: measure(score(aligned[sources[name][1]]),
                                                            score(aligned["clean"]), score(null))
                                             for name, score in scorers.items()}
    return reports


def audit_rewrites(args, tokenizer, settings, vocabulary, native, clean_calibration, scorers):
    filename = "paraphrase.jsonl"
    groups = read_groups(Path("optimization-editor-test") / filename)
    groups.update(read_groups(Path("optimization-editor-ablation") / filename))
    groups.update(read_groups(Path("optimization-editor-baselines") / filename))
    groups.update(read_groups(args.rewrites / filename))
    names = ("clean", "canonical_guard", "morphmark", "morphmark_author", "dualga", "dualga_026")
    groups = {name: groups[name] for name in names}
    edit_calibration = read_groups(Path("optimization-editor-cal") / filename)["clean"]
    greens = green_ids(tokenizer, vocabulary, settings["green_key"], True,
                       settings.get("lexicon_style", "casefold"), clean_calibration)
    key = settings["keys"][0]
    author = author_greenlist(vocabulary, 15485863)
    lookup = dualga_membership(vocabulary, key)
    scorers["morphmark_author"] = lambda docs: green_score(docs, author)
    scorers["dualga_026"] = lambda docs: dualga_score(docs, lookup)
    results = {}
    statistic = "mean_roc_tpr_fpr_0_to_5pct"
    for length in (30, 50, 80):
        articles = [a for a in groups["clean"] if all(a in g and len(g[a]["ids"]) >= length
                                                       for g in groups.values())]
        docs = align_lengths({name: [encode(tokenizer, group[a]["ids"][:length]) for a in articles]
                              for name, group in groups.items()}, length)
        null = [r["ids"][:length] for r in edit_calibration.values() if len(r["ids"]) >= length]
        normalizer_docs = edited_corpus(clean_calibration[:len(clean_calibration) // 3],
                                        length, "crop", settings["seed"] + 320, tokenizer)
        standard = channel_scores(normalizer_docs, True, greens, settings["keys"], native)

        def canonical_score(ids):
            return channel_scores(ids, True, greens, settings["keys"], native, standard)["mixed_robust"]

        scorers["canonical_guard"] = canonical_score
        scored = {name: (scorer(docs[name]), scorer(docs["clean"]), scorer(null))
                  for name, scorer in scorers.items() if name in docs}
        result = {"paired_articles": len(docs["clean"]), "calibration_articles": len(null),
                  "metrics": {name: measure(*arrays) for name, arrays in scored.items()}}
        boot = np.random.default_rng(88986 + length)
        pairs = (("morphmark_author", "morphmark"), ("dualga_026", "dualga"),
                 ("canonical_guard", "morphmark_author"), ("canonical_guard", "dualga_026"))
        intervals = {p: [] for p in pairs}
        for ix in boot.integers(len(docs["clean"]), size=(1000, len(docs["clean"]))):
            values = {name: roc_areas(pos[ix], neg[ix])[statistic]
                      for name, (pos, neg, _) in scored.items()}
            for pair in pairs:
                intervals[pair].append(values[pair[0]] - values[pair[1]])
        result["paired_pauc_delta_ci95"] = {" - ".join(pair): np.quantile(values, [.025, .975]).tolist()
                                            for pair, values in intervals.items()}
        results[length] = result
        print("Rewrite audit", length, len(docs["clean"]), flush=True)
    (args.out / "rewrites.json").write_text(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", type=Path, default=Path("optimization-holdout"))
    parser.add_argument("--baselines", type=Path, default=Path("optimization-baselines"))
    parser.add_argument("--count", type=int, default=120)
    parser.add_argument("--original-only", action="store_true")
    parser.add_argument("--rewrites", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True)
    settings = json.loads((args.run / "settings.json").read_text())
    parent = json.loads((Path(settings["source"]) / "settings.json").read_text())
    model_path = settings.get("model", parent["model"])
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    vocab = AutoConfig.from_pretrained(model_path, local_files_only=True).vocab_size
    special = sorted(set(tokenizer.all_special_ids) | set(range(len(tokenizer), vocab)))
    cases = [row for row in read(args.run / "prompt_manifest.jsonl") if row["split"] == "test"]
    clean = read(args.run / "clean.jsonl")
    calibration = read(args.run / "calibration.jsonl")
    original = {name: (read(args.baselines / f"{name}.jsonl"), name) for name in ("morphmark", "dualga")}
    assert all([r["article"] for r in rows] == [r["article"] for r in cases]
               for rows in [clean, *(pair[0] for pair in original.values())])
    assert set(r["article"] for r in clean).isdisjoint(r["article"] for r in calibration)
    native = load_reference(Path(parent["reference"]))[1]
    scorers = baseline_scorers(["morphmark"], tokenizer, settings, vocab, None)
    key = settings["keys"][0]
    dualga = dualga_membership(vocab, key)
    legacy = green_generator(vocab, key, "dualga")
    for previous in (3, 28, vocab - 1):
        np.testing.assert_array_equal(legacy(previous).numpy(),
                                      np.unpackbits(dualga(previous), bitorder="little")[:vocab])
    scorers["dualga"] = lambda docs: dualga_score(docs, dualga)
    if args.rewrites:
        audit_rewrites(args, tokenizer, settings, vocab, native, calibration, scorers)
        return
    dualga_wrong_key = dualga_membership(vocab, key + 1)
    scorers["dualga_binomial"] = lambda docs: dualga_score(docs, dualga, exact=True)
    original["dualga_binomial"] = (original["dualga"][0], "dualga")
    results = {"original_articles": len(clean), "audit_articles": min(args.count, len(cases)),
               "calibration_articles": len(calibration)}
    for name, rows in (("clean", clean), ("dualga", original["dualga"][0])):
        raw = [r["ids"] for r in rows]
        results[f"{name}_green_rate"] = {
            label: float(sum(h for h, _ in counts) / sum(n for _, n in counts))
            for label, counts in ((label, [dualga_hits(ids, lookup) for ids in raw])
                                  for label, lookup in (("correct_key", dualga), ("wrong_key", dualga_wrong_key)))}
    seed = settings["seed"] + 320
    results["original"] = evaluate(clean, calibration, original, scorers, tokenizer, seed)
    (args.out / "original.json").write_text(json.dumps(results, indent=2))
    print("Original audit complete", flush=True)
    if args.original_only:
        return
    author = author_greenlist(vocab, 15485863)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float16,
                                                local_files_only=True).to("cuda").eval()
    sources = {name: (rows[:args.count], source) for name, (rows, source) in original.items()}
    for name, lookup in zip(METHODS, (author, legacy)):
        path = args.out / f"{name}.jsonl"
        if not path.exists():
            temporary = path.with_suffix(".tmp")
            with temporary.open("w") as output:
                for row in generate(model, cases[:args.count], special, settings["seed"] + 3, lookup, name):
                    output.write(json.dumps(row) + "\n")
            temporary.replace(path)
        sources[name] = (read(path), name)
    scorers["morphmark_author"] = lambda docs: green_score(docs, author)
    scorers["dualga_026"] = scorers["dualga"]
    results["paired"] = evaluate(clean[:args.count], calibration, sources, scorers, tokenizer, seed)
    results["quality"] = {name: report_quality(rows, tokenizer) for name, (rows, _) in sources.items()
                          if name != "dualga_binomial"}
    for name in METHODS:
        results["quality"][name]["expected_green_gain"] = float(np.mean(
            [r["expected_green_gain"] for r in sources[name][0]]))
    (args.out / "metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
