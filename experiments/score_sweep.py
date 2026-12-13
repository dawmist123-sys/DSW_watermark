"""Score the NDSW quality sweep with the previously frozen detection protocol."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoTokenizer

from audit_watermark_baselines import measure
from compare_watermark_baselines_updated import METHODS, quality, setup, summarize
from evaluate_watermark_attacks import encode, matched_tpr
from evaluate_watermark_opt_natural import read_groups
from evaluate_watermark_optimization import edited_corpus
from iterate_fragment_detector import SpanEvidence, design, original
from iterate_fragment_embedding import group_ids
from optimize_watermark_embedding import green_ids
from run_multicondition_watermark import read, roc_areas, write_rows
from run_textseal_crop_comparison import load_reference

ROOT = Path("experiments")
MAIN = Path("iteration8h/new-key")
SPANS = Path("iteration8h-spans/development.json")


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def index(path):
    rows = read(path)
    result = {row["article"]: row for row in rows}
    assert len(result) == len(rows), path
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("development", "expanded", "refined", "mild", "micro", "confirmation"))
    parser.add_argument("action", choices=("prepare", "quality", "detection"))
    args = parser.parse_args()
    primary_method = os.environ.get("NDSW_PAIRED_PRIMARY", "candidate")
    torch.set_num_threads(1)
    dev = args.stage != "confirmation"
    first = args.stage == "development"
    expanded_source = Path("iteration8h/detector-larger")
    stage = ROOT / args.stage
    run = Path("optimization-dev") if first else expanded_source if dev else MAIN / "test"
    calibration = read(Path("multi-fresh/calibration.jsonl") if first else run / "calibration.jsonl")
    settings = json.loads((run / "settings.json").read_text())
    parent = json.loads((Path(settings["source"]) / "settings.json").read_text())
    checkpoint = settings.get("model", parent["model"])
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    cases = {row["article"]: row for row in read(run / "prompt_manifest.jsonl") if row["split"] == "test"}
    prepared = stage / "prepared"
    if args.action == "prepare":
        prepared.mkdir(exist_ok=True)
        candidate_dirs = sorted(path for path in stage.iterdir() if path.is_dir()
                                and any(path.glob("survival_*.jsonl")))
        sources = {}
        for folder in candidate_dirs:
            paths = list(folder.glob("survival_*.jsonl"))
            assert len(paths) == 1, folder
            sources[folder.name] = index(paths[0])
        if dev:
            sources["clean"] = index(Path("iteration8h/dev-source/clean.jsonl") if first else run / "clean.jsonl")
        else:
            for name in ("clean", *METHODS):
                sources[name] = index(MAIN / "editor-input" / f"{name}.jsonl")
            sources["published_ndsw"] = index(MAIN / "marked/blend_group_fusion.jsonl")
            for file in sorted((stage / "matched-baselines").glob("*.jsonl")):
                sources[file.stem] = index(file)
        names = [article for article in cases if all(article in rows for rows in sources.values())]
        assert len(names) >= (35 if first else 100 if dev else 200), len(names)
        assert all(len(sources[tag]) == len(names) for tag in [p.name for p in candidate_dirs])
        for tag, rows in sources.items():
            write_rows(prepared / f"{tag}.jsonl", [rows[article] for article in names])
        print(f"Prepared {len(names)} prompts for {list(sources)}", flush=True)
        return
    generated = {path.stem: index(path) for path in sorted(prepared.glob("*.jsonl"))}
    names = list(generated["clean"])
    if args.action == "quality":
        result = quality({name: [rows[a] for a in names] for name, rows in generated.items()},
                         tokenizer, [cases[a] for a in names],
                         "candidate" if "candidate" in generated else None)
        save(stage / "quality.json", result)
        return

    vocab = AutoConfig.from_pretrained(checkpoint, local_files_only=True).vocab_size
    native = load_reference(Path(parent["reference"]))[1]
    greens = green_ids(tokenizer, vocab, settings["green_key"], True,
                       settings.get("lexicon_style", "casefold"), calibration)
    mapping = group_ids(tokenizer, vocab)
    evidence = SpanEvidence(tokenizer, settings["keys"], greens, native, calibration, mapping)
    model_fit = json.loads(SPANS.read_text())
    fit = model_fit["fitted"][model_fit["selected"]]
    columns, weights = tuple(fit["columns"]), np.asarray(fit["weights"])
    seed = settings["seed"] + 320
    lengths = (30, 50, 80)
    baselines = {} if dev else setup(settings, tokenizer, vocab, parent["reference"], calibration, lengths)
    score_dualguard = not dev and os.environ.get("NDSW_AUDIT_NO_DUALGUARD") != "1"
    if score_dualguard:
        from run_dualguard_adapter import DualGuard

        dualguard = DualGuard(tokenizer, vocab, settings["keys"][0])
        for scorers in baselines.values():
            scorers["dualguard"] = dualguard.score
    edits = read_groups(stage / "edits/paraphrase.jsonl")
    if dev:
        existing = Path("iteration8h/dev-edited" if first else "iteration8h/detector-larger-edited")
        if "clean" not in edits:
            edits["clean"] = read_groups(existing / "paraphrase.jsonl")["clean"]
    else:
        published = read_groups(MAIN / "marked-edited/paraphrase.jsonl")
        official = read_groups(MAIN / "baseline-edited/paraphrase.jsonl")
        edits.update({name: official[name] for name in ("clean", *METHODS)})
        edits["published_ndsw"] = published["blend_group_fusion"]
    null_edits = read_groups((Path("optimization-editor-cal") if dev else MAIN / "editor-calibration")
                             / "paraphrase.jsonl")["clean"]
    results, paired = {}, {}
    export = {}
    export_path = os.environ.get("NDSW_EXPORT_SCORE_PATH")
    for length in lengths:
        null = edited_corpus(calibration[:len(calibration)//3], length, "crop", seed, tokenizer)
        ref = evidence(null)
        center, scale = ref.mean(0), ref.std(0).clip(.05)
        ref = (ref - center) / scale
        whole_ref, span_ref = original(ref), design(ref, columns) @ weights

        def standardized(docs):
            values = (evidence(docs) - center) / scale
            whole = (original(values) - whole_ref.mean()) / max(.05, whole_ref.std())
            span = (design(values, columns) @ weights - span_ref.mean()) / max(.05, span_ref.std())
            return .8 * whole + .2 * span

        for attack in ("crop", "paraphrase"):
            if attack == "crop":
                case_ids = names
                docs = {name: edited_corpus(list(rows.values()), length, "crop", seed, tokenizer)
                        for name, rows in generated.items()}
                threshold_data = edited_corpus(calibration[len(calibration)//3:], length, "crop", seed, tokenizer)
            else:
                active = {name: edits[name] for name in generated}
                shared = [a for a in names if all(a in group and len(group[a]["ids"]) >= length
                                                  for group in active.values())]
                encoded = {name: [encode(tokenizer, rows[a]["ids"][:length]) for a in shared]
                           for name, rows in active.items()}
                common = [min(length, *(len(rows[i]) for rows in encoded.values())) for i in range(len(shared))]
                keep = [i for i, n in enumerate(common) if n >= max(4, length - 5)]
                case_ids = [shared[i] for i in keep]
                docs = {name: [rows[i][:common[i]] for i in keep] for name, rows in encoded.items()}
                threshold_data = [row["ids"][:length] for row in null_edits.values() if len(row["ids"]) >= length]
            blind_threshold_data = edited_corpus(calibration[len(calibration)//3:], length, "crop", seed, tokenizer)
            n = len(docs["clean"])
            assert len(case_ids) == n
            assert (n >= (8 if dev and length == 80 else 20)) and len(threshold_data) >= 50, (attack, length, n, len(threshold_data))
            key = f"{attack}/{length}"
            results[key] = {"articles": n, "enrolled_articles": len(names),
                            "calibration_articles": len(threshold_data), "metrics": {}}
            scores = {}
            fixed = {}
            if export_path:
                export[key] = {"article_ids": case_ids, "token_lengths": [len(doc) for doc in docs["clean"]], "scores": {}}
            for name, rows in docs.items():
                if name == "clean" or (name == "dualguard" and not score_dualguard):
                    continue
                baseline_name = name.split("_",1)[0] if name.startswith(("automark_", "textseal2_")) else name
                scorer = baselines.get(length, {}).get(baseline_name, standardized)
                positive, negative = np.asarray(scorer(rows)), np.asarray(scorer(docs["clean"]))
                results[key]["metrics"][name] = summarize(positive, negative)
                thresholds = np.asarray(scorer(threshold_data))
                results[key]["metrics"][name]["independent_thresholds"] = measure(positive, negative, thresholds)
                cutoff = np.sort(thresholds)[::-1][int(.05 * len(thresholds))]
                fixed[name] = (positive > cutoff, negative > cutoff)
                if attack == "paraphrase":
                    results[key]["metrics"][name]["crop_calibrated"] = measure(positive, negative, scorer(blind_threshold_data))
                scores[name] = positive, negative
                if export_path:
                    export[key]["scores"][name] = {"positive": positive.tolist(), "negative": negative.tolist(),
                                                     "edit_calibration": thresholds.tolist(),
                                                     "crop_calibration": np.asarray(scorer(blind_threshold_data)).tolist()}
            if not dev and attack == "paraphrase" and primary_method in scores:
                draw = np.random.default_rng(20261209 + length).integers(n, size=(2500, n))
                primary, primary_null = scores[primary_method]
                for name, (pos, neg) in fixed.items():
                    metrics = results[key]["metrics"][name]
                    metrics["independent_ci95_at_nominal05"] = {
                        "fpr_ci95": np.quantile(neg[draw].mean(1), [.025,.975]).tolist(),
                        "tpr_ci95": np.quantile(pos[draw].mean(1), [.025,.975]).tolist(),
                    }
                for name, (other, other_null) in scores.items():
                    if name == primary_method:
                        continue
                    tpr_delta = (matched_tpr(primary[draw], primary_null[draw], .05)
                                 - matched_tpr(other[draw], other_null[draw], .05))
                    paired[f"{key}/{name}"] = {"tpr05_delta": float(matched_tpr(primary, primary_null, .05)
                                                             - matched_tpr(other, other_null, .05)),
                                               "ci95": np.quantile(tpr_delta, [.025, .975]).tolist()}
                    positive_difference = fixed[primary_method][0].astype(float) - fixed[name][0]
                    negative_difference = fixed[primary_method][1].astype(float) - fixed[name][1]
                    paired[f"{key}/{name}"]["independent_nominal05"] = {
                        "tpr_delta": float(positive_difference.mean()),
                        "tpr_delta_ci95": np.quantile(positive_difference[draw].mean(1), [.025,.975]).tolist(),
                        "fpr_delta": float(negative_difference.mean()),
                    }
            save(stage / "detection.json", {"conditions": results, "paired": paired})
            print(key, n, flush=True)
    if export_path:
        save(Path(export_path), {"generator": checkpoint, "manifest": str(run / "prompt_manifest.jsonl"),
                                 "seed": settings["seed"], "conditions": export})


if __name__ == "__main__":
    main()
