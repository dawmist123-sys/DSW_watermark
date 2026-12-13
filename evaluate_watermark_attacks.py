"""Evaluate paired composite, surface and instruction-model edits on saved watermarks."""

import argparse
import hashlib
import json
import math
import random
import re
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from generate_watermark_edited_text import INSTRUCTIONS, METHODS, read
from run_multicondition_watermark import (LENGTHS, LEVELS, detector_scores, extra_baselines, roc_areas,
                                          score_ids, transformed)
from run_textseal_crop_comparison import load_reference


SYNTHETIC = ("three_block_deletions", "composite_edit", "local_word_swap", "format_normalization", "two_source_splice")
SHORT = "textseal2_short_context"
PROPOSED = "mixed_hybrid_robust"
CORE_SPECS = {"textseal2": ("textseal2", "native", False), SHORT: (SHORT, "native", True),
              "fixed_hybrid": ("fixed_hybrid", "equal_joint", False),
              "mixed_hybrid_plain": ("mixed_hybrid", "equal_joint", True),
              PROPOSED: ("mixed_hybrid", "mixed_robust", True)}


def encode(tokenizer, ids):
    return tokenizer.encode(tokenizer.decode(ids, skip_special_tokens=True),
                            add_special_tokens=False)


def edit(row, noise, length, scenario, tokenizer):
    rng = random.Random(f"independent-edits-v1:{row['article']}:{length}:{scenario}")
    if scenario == "three_block_deletions":
        removed = math.ceil(length / 3)
        extent = length + removed
    elif scenario == "composite_edit":
        retained = round(.9 * length)
        extent = math.ceil(retained / .8)
    elif scenario in ("local_word_swap", "format_normalization"):
        extent = length + 40
    else:
        extent = length
    start = rng.randrange(len(row["ids"]) - extent + 1)
    ids = row["ids"][start:start + extent]
    if scenario == "three_block_deletions":
        drop = set()
        for third in range(3):
            lo, hi = (extent * third) // 3, (extent * (third + 1)) // 3
            size = (removed * (third + 1)) // 3 - (removed * third) // 3
            left = rng.randrange(lo, hi - size + 1)
            drop.update(range(left, left + size))
        ids = [token for i, token in enumerate(ids) if i not in drop]
    elif scenario == "composite_edit":
        removed = set(rng.sample(range(extent), extent - retained))
        ids = [token for i, token in enumerate(ids) if i not in removed]
        replace = rng.sample(range(len(ids)), round(.1 * len(ids)))
        for i, token in zip(replace, rng.sample(noise, len(replace))):
            ids[i] = token
        count = length - len(ids)
        noise_start = rng.randrange(len(noise) - count + 1)
        point = rng.randrange(1, len(ids))
        ids[point:point] = noise[noise_start:noise_start + count]
    elif scenario == "two_source_splice":
        replacements = round(.35 * length)
        for half in range(2):
            lo, hi = (length * half) // 2, (length * (half + 1)) // 2
            width = (replacements * (half + 1)) // 2 - (replacements * half) // 2
            point = rng.randrange(lo, hi - width + 1)
            other = rng.randrange(len(noise) - width + 1)
            ids[point:point + width] = noise[other:other + width]
    else:
        original = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if scenario == "format_normalization":
            normalized = re.sub(r"[^\w\s'’-]", " ", original.casefold())
            changed = re.sub(r"\s+", " ", normalized).strip()
        else:
            words = original.split()
            candidates = list(range(0, len(words) - 1, 2))
            for i in rng.sample(candidates, round(.15 * len(candidates))):
                words[i], words[i + 1] = words[i + 1], words[i]
            changed = " ".join(words)
        return tokenizer.encode(changed, add_special_tokens=False)[:length]
    return encode(tokenizer, ids)


def matched_tpr(positive, negative, alpha):
    n = negative.shape[-1]
    index = n - math.ceil(alpha * n)
    cut = np.partition(negative, index, axis=-1)[..., index, None]
    tie = (alpha - (negative > cut).mean(axis=-1)) / (negative == cut).mean(axis=-1)
    return (positive > cut).mean(axis=-1) + tie * (positive == cut).mean(axis=-1)


class Scorer:
    def __init__(self, tokenizer, settings, prior, calibration, expanded):
        self.greens = set(sorted(range(prior["vocab_size"]), key=lambda t: hashlib.sha256(
            f"{settings['green_key']}:{t}".encode()).digest())[:prior["vocab_size"] // 2])
        self.keys = settings["keys"]
        self.native = load_reference(Path(prior["reference"]))[1]
        self.extras = extra_baselines(None, tokenizer, self.keys[0], [], 1, vectorized_scores=True)[1] if expanded else {}
        self.normalizers = {}
        for length in LENGTHS:
            ids = [encode(tokenizer, transformed(r, [], length, "crop", settings["seed"] + 320)) for r in calibration]
            for mixed in (False, True):
                features = self.features(ids, mixed)
                split = len(features) // 3
                standard = features[:split]
                scores = detector_scores(features[split:], standard)
                if not mixed:
                    scores.update({name: score(ids[split:]) for name, score in self.extras.items()})
                self.normalizers[length, mixed] = (standard, {name: {
                    alpha: np.sort(values)[::-1][int(alpha * len(values))] for alpha in LEVELS}
                    for name, values in scores.items()})

    def features(self, ids, mixed):
        return score_ids(ids, self.keys, self.greens, self.native, mixed)

    def cell(self, documents, length, specs):
        n = len(documents["clean"])
        rng = np.random.default_rng(724191)
        bootstrap = rng.integers(0, n, (1600, n))
        values, samples, features = {}, {}, {}
        for name, (source, detector, mixed) in specs.items():
            standard, thresholds = self.normalizers[length, mixed]

            def scores_for(group):
                if detector in self.extras:
                    return self.extras[detector](documents[group])
                signature = group, mixed
                if signature not in features:
                    features[signature] = detector_scores(self.features(documents[group], mixed), standard)
                return features[signature][detector]

            pos, neg = scores_for(source), scores_for("clean")
            assert len(pos) == len(neg) == n
            values[name] = {"roc": roc_areas(pos, neg)}
            for alpha in LEVELS:
                cut = thresholds[detector][alpha]
                det = pos > cut
                fpr = neg > cut
                values[name][str(alpha)] = dict(matched_tpr=float(matched_tpr(pos, neg, alpha)),
                                                frozen_tpr=float(det.mean()), frozen_fpr=float(fpr.mean()),
                                                frozen_fp=int(fpr.sum()))
            if name in (SHORT, PROPOSED):
                samples[name] = {alpha: matched_tpr(pos[bootstrap], neg[bootstrap], alpha) for alpha in LEVELS}
        comparisons = {str(alpha): {"delta": values[PROPOSED][str(alpha)]["matched_tpr"] - values[SHORT][str(alpha)]["matched_tpr"],
                                   "paired_bootstrap_ci95": np.quantile(samples[PROPOSED][alpha] - samples[SHORT][alpha], [.025, .975]).tolist()}
                       for alpha in LEVELS}
        return dict(articles=n, actual_visible_tokens={name: float(np.mean([len(x) for x in ids]))
                                                       for name, ids in documents.items()}, methods=values,
                    proposed_minus_short_context=comparisons)


def lexical_retention(rows, tokenizer, encoder):
    from transformers import AutoModel, AutoTokenizer
    from evaluate_watermark_topic_retention import embed

    model = AutoModel.from_pretrained(encoder, local_files_only=True).eval()
    encoder_tokenizer = AutoTokenizer.from_pretrained(encoder, local_files_only=True)
    original = tokenizer.batch_decode([r["source"] for r in rows], skip_special_tokens=True)
    revised = tokenizer.batch_decode([r["ids"] for r in rows], skip_special_tokens=True)
    original_vec = embed(original, model, encoder_tokenizer)
    revised_vec = embed(revised, model, encoder_tokenizer)
    ratios = [SequenceMatcher(None, r["source"], r["ids"], autojunk=False).ratio() for r in rows]
    cosines = np.sum(original_vec * revised_vec, axis=-1)
    return dict(source_edited_opt_token_overlap=float(np.mean(ratios)), source_edited_embedding_cosine=float(cosines.mean()),
                output_tokens_mean=float(np.mean([len(r["ids"]) for r in rows])),
                exact_opt_token_match=float(np.mean([r["source"] == r["ids"] for r in rows])))


def align_lengths(raw, nominal):
    n = len(raw["clean"])
    common = [min(nominal, *(len(items[i]) for items in raw.values())) for i in range(n)]
    kept = [i for i in range(n) if common[i] >= max(4, nominal - 5)]
    return {name: [items[i][:common[i]] for i in kept] for name, items in raw.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("multi-fresh"))
    parser.add_argument("--natural", type=Path, default=Path("multi-natural-edits"))
    parser.add_argument("--encoder", type=Path, default=Path("quality-minilm"))
    parser.add_argument("--target", choices=("synthetic", *INSTRUCTIONS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from transformers import AutoConfig, AutoTokenizer

    torch.set_num_threads(1)
    settings = json.loads((args.run / "settings.json").read_text())
    prior = json.loads((Path(settings["source"]) / "settings.json").read_text())
    prior["vocab_size"] = AutoConfig.from_pretrained(prior["model"], local_files_only=True).vocab_size
    tokenizer = AutoTokenizer.from_pretrained(prior["model"], local_files_only=True)
    synthetic = args.target == "synthetic"
    scorer = Scorer(tokenizer, settings, prior, read(args.run / "calibration.jsonl"), synthetic)
    report = dict(target=args.target, conditions={}, frozen_threshold="unedited independent model null, per target length")
    if synthetic:
        sources = (*METHODS, "unigram", *scorer.extras)
        specs = {**CORE_SPECS, "unigram": ("unigram", "green", False),
                 **{name: (name, name, False) for name in scorer.extras}}
        rows = {name: read(args.run / f"{name}.jsonl") for name in sources}
        article_order = [row["article"] for row in rows["clean"]]
        assert all([row["article"] for row in method] == article_order for method in rows.values())
        for scenario in SYNTHETIC:
            report["conditions"][scenario] = {}
            for length in LENGTHS:
                raw = {name: [edit(row, rows["clean"][(i + 1) % len(article_order)]["ids"], length, scenario, tokenizer)
                              for i, row in enumerate(group)] for name, group in rows.items()}
                docs = align_lengths(raw, length)
                report["conditions"][scenario][str(length)] = scorer.cell(docs, length, specs)
            print(f"Completed {scenario}", flush=True)
    else:
        group = {name: {} for name in METHODS}
        for row in read(args.natural / f"{args.target}.jsonl"):
            assert row["article"] not in group[row["method"]]
            group[row["method"]][row["article"]] = row
        articles = list(group["clean"])
        assert all(list(rows) == articles for rows in group.values())
        report["edit_retention"] = {name: lexical_retention(list(rows.values()), tokenizer, args.encoder)
                                    for name, rows in group.items()}
        report["starting_cohort"] = len(articles)
        report["conditions"] = {"edited": {}, "same_articles_before_edit": {}}
        for length in LENGTHS:
            selected = [a for a in articles if all(len(rows[a]["ids"]) >= length for rows in group.values())]
            if len(selected) < 20:
                continue
            for result_name,field in (("edited", "ids"), ("same_articles_before_edit", "source")):
                docs = align_lengths({name: [encode(tokenizer, rows[a][field][:length]) for a in selected]
                                      for name, rows in group.items()}, length)
                report["conditions"][result_name][str(length)] = scorer.cell(docs, length, CORE_SPECS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
