"""Compare the corrected baselines on common OPT test prompts and edit cohorts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from audit_watermark_baselines import author_greenlist, dualga_membership, dualga_score, green_score, measure
from evaluate_watermark_attacks import SYNTHETIC, align_lengths, edit, encode, matched_tpr
from evaluate_watermark_opt_natural import read_groups
from evaluate_watermark_optimization import ATTACKS, channel_scores, edited_corpus, report_quality
from evaluate_watermark_text_quality import estimate, external_loss, lexical_metrics
from optimize_watermark_embedding import green_ids
from run_multicondition_watermark import LENGTHS, detector_scores, read, roc_areas, score_ids, transformed
from run_optimization_baselines import baseline_scorers
from run_textseal_crop_comparison import load_reference


RUN = Path("optimization-holdout")
RESCORED = Path("baseline-audit-v1")
PROPOSED = "canonical_guard"
EXTERNAL = ("textseal2", "automark", "textseal", "synthid", "kgw", "unigram")
METHODS = (PROPOSED, "morphmark_author", "dualga", "dualga_026", *EXTERNAL, "dualguard")


def summarize(positive, negative):
    result = roc_areas(positive, negative)
    for fpr in (.01, .05):
        result[f"tpr@{fpr}"] = float(matched_tpr(positive, negative, fpr))
    return result


def compare(docs, scorers, calibration=None):
    report = {"articles": len(docs["clean"]), "metrics": {}}
    for name, scorer in scorers.items():
        scores = scorer(docs[name]), scorer(docs["clean"])
        report["metrics"][name] = summarize(*scores)
        if calibration is not None:
            report["metrics"][name]["independent_thresholds"] = measure(*scores, scorer(calibration))
    return report


def setup(settings, tokenizer, vocabulary, reference, calibration, lengths):
    key = settings["keys"][0]
    native = load_reference(Path(reference))[1]
    scorers = baseline_scorers(EXTERNAL, tokenizer, settings, vocabulary, native)
    author = author_greenlist(vocabulary, 15485863)
    dualga = dualga_membership(vocabulary, key)
    scorers["morphmark_author"] = lambda docs: green_score(docs, author)
    scorers["dualga"] = scorers["dualga_026"] = lambda docs: dualga_score(docs, dualga)
    greens = green_ids(tokenizer, vocabulary, settings["green_key"], True,
                       settings.get("lexicon_style", "casefold"), calibration)
    result = {}
    for length in lengths:
        baseline = edited_corpus(calibration[:len(calibration) // 3], length, "crop",
                                 settings["seed"] + 320, tokenizer)
        standard = channel_scores(baseline, True, greens, settings["keys"], native)

        def canonical(docs, standard=standard):
            return channel_scores(docs, True, greens, settings["keys"], native, standard)["mixed_robust"]

        result[length] = {PROPOSED: canonical, **scorers}
    return result


def mechanical(sources, tokenizer, seed, scorers):
    reports = {}
    clean = sources["clean"]
    for length in LENGTHS:
        for attack in ATTACKS:
            raw = {"clean": edited_corpus(clean, length, attack, seed, tokenizer)}
            for name in sources:
                if name == "clean":
                    continue
                raw[name] = []
                for i, row in enumerate(sources[name]):
                    noise = clean[(i + 1) % len(clean)]["ids"]
                    ids = (edit(row, noise, length, attack, tokenizer) if attack in SYNTHETIC else
                           encode(tokenizer, transformed(row, noise, length, attack, seed)))
                    raw[name].append(ids)
            reports[f"{attack}/{length}"] = compare(align_lengths(raw, length), scorers[length])
        print("Mechanical", length, flush=True)
    return reports


def model_edits(attack, tokenizer, scorers, methods=METHODS, additional=None,folders=None,
                calibration_dir=Path("optimization-editor-cal")):
    filename = attack + ".jsonl"
    groups = {}
    update = "baseline-audit-natural" if attack == "paraphrase" else "baseline-audit-copyedit"
    if folders is None:
        folders = ("optimization-editor-test", "optimization-editor-ablation",
                   "optimization-editor-baselines", "optimization-editor-dualguard", update)
    for folder in folders:
        groups.update(read_groups(Path(folder) / filename))
    if additional is not None:
        groups.update(read_groups(additional / filename))
    groups = {name: groups[name] for name in ("clean", *methods)}
    calibration = read_groups(calibration_dir / filename)["clean"]
    reports = {}
    for length in LENGTHS:
        shared = [article for article in groups["clean"]
                  if all(article in group and len(group[article]["ids"]) >= length for group in groups.values())]
        docs = align_lengths({name: [encode(tokenizer, group[a]["ids"][:length]) for a in shared]
                              for name, group in groups.items()}, length)
        null = [r["ids"][:length] for r in calibration.values() if len(r["ids"]) >= length]
        reports[f"{attack}/{length}"] = compare(docs, scorers[length], null)
        print(attack, length, len(docs["clean"]), flush=True)
    return reports


def quality(sources, tokenizer, cases, candidate=None):
    checkpoint = "assets/qwen"
    external_tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float16,
                                                local_files_only=True).to("cuda").eval()
    prompts = tokenizer.batch_decode([r["ids"] for r in cases], skip_special_tokens=True)
    prefixes = external_tokenizer(prompts, add_special_tokens=False).input_ids
    reports = {}
    samples = {}
    for name, rows in sources.items():
        completions = tokenizer.batch_decode([r["ids"] for r in rows], skip_special_tokens=True)
        output_ids = external_tokenizer(completions, add_special_tokens=False).input_ids
        scores = external_loss(model, external_tokenizer, list(zip(prefixes, output_ids)), 12)
        reports[name] = report_quality(rows, tokenizer)
        reports[name]["external_corpus_ppl"] = float(np.exp(scores[:, 0].sum() / scores[:, 1].sum()))
        if candidate is not None:
            lexical = [lexical_metrics(text,row["ids"]) for text,row in zip(completions,rows)]
            samples[name] = {field:np.array([item[field] for item in lexical])
                             for field in ("mattr30","repeat_word3","visible_loop","any_duplicate_sentence")}
            samples[name]["external_nll_sum"],samples[name]["external_token_count"] = scores.T
        print("Quality", name, flush=True)
    result = {"articles":len(cases),"scorer":checkpoint,"metrics":reports}
    if candidate is not None:
        draws = np.random.default_rng(851713).integers(len(cases),size=(2500,len(cases)))
        per_document = samples[candidate]
        candidate_nll = per_document["external_nll_sum"][draws].sum(1)/per_document["external_token_count"][draws].sum(1)
        contrasts = {}
        for name,opponent in samples.items():
            if name==candidate:
                continue
            contrasts[name] = {field:estimate(per_document[field]-opponent[field],draws)
                               for field in ("mattr30","repeat_word3","visible_loop","any_duplicate_sentence")}
            comparator_nll = opponent["external_nll_sum"][draws].sum(1)/opponent["external_token_count"][draws].sum(1)
            observed = reports[candidate]["external_corpus_ppl"]/reports[name]["external_corpus_ppl"]-1
            contrasts[name]["external_relative_ppl"] = {"value":observed,
                "ci95":np.quantile(np.expm1(candidate_nll-comparator_nll),[.025,.975]).tolist()}
        result["paired_differences"] = contrasts
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("mechanical", "copyedit", "paraphrase", "quality", "dualguard"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run",type=Path,default=RUN)
    parser.add_argument("--limit",type=int,default=120)
    parser.add_argument("--baselines",type=Path,default=Path("optimization-baselines"))
    parser.add_argument("--reproductions",type=Path,default=RESCORED)
    parser.add_argument("--dualguard-generation",type=Path,default=Path("optimization-strong-baselines"))
    parser.add_argument("--editor-folders",type=Path,nargs="+")
    parser.add_argument("--editor-calibration",type=Path,default=Path("optimization-editor-cal"))
    parser.add_argument("--additional-generation", type=Path)
    parser.add_argument("--additional-edits", type=Path)
    parser.add_argument("--additional-method", default="survival_0_6")
    parser.add_argument("--additional-key-mode", choices=("context","full","short","long"))
    parser.add_argument("--additional-key-normalization",choices=("full","keep-space","keep-case","stem"),default="full")
    parser.add_argument("--additional-fresh-windows",action="store_true")
    parser.add_argument("--alias-mix",type=float,default=0.)
    parser.add_argument("--short-reuse",type=float,default=0.)
    parser.add_argument("--position-weight",type=float,default=0.)
    parser.add_argument("--span-fit", type=Path)
    parser.add_argument("--span-blend", type=float)
    parser.add_argument("--only-additional", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run = args.run
    settings = json.loads((run / "settings.json").read_text())
    parent = json.loads((Path(settings["source"]) / "settings.json").read_text())
    model_path = settings.get("model", parent["model"])
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    vocabulary = AutoConfig.from_pretrained(model_path, local_files_only=True).vocab_size
    cases = [r for r in read(run / "prompt_manifest.jsonl") if r["split"] == "test"][:args.limit]
    calibration = read(run / "calibration.jsonl")
    sources = {name: read(run / f"{name}.jsonl")[:len(cases)] for name in ("clean", PROPOSED)}
    updated_sources = {"morphmark_author":args.reproductions,"dualga_026":args.reproductions,
                       "dualguard":args.dualguard_generation}
    for name in METHODS[1:]:
        base = updated_sources.get(name, args.baselines)
        sources[name] = read(base / f"{name}.jsonl")[:len(cases)]
    methods = METHODS
    if args.additional_generation is not None:
        name = args.additional_method
        assert name not in sources
        sources[name] = read(args.additional_generation / f"{name}.jsonl")[:len(cases)]
        methods = (*methods, name)
    assert all([r["article"] for r in rows] == [r["article"] for r in cases] for rows in sources.values())
    if args.part == "quality":
        results = quality(sources,tokenizer,cases,args.additional_method if args.additional_generation else None)
    elif args.part == "dualguard":
        from run_dualguard_adapter import DualGuard

        detector = DualGuard(tokenizer, vocabulary, settings["keys"][0])
        scorers = {length: {"dualguard": detector.score} for length in LENGTHS}
        results = mechanical(sources, tokenizer, settings["seed"] + 320, scorers)
        for attack in ("copyedit", "paraphrase"):
            results.update(model_edits(attack,tokenizer,scorers,methods,args.additional_edits,
                                       args.editor_folders,args.editor_calibration))
    else:
        scorers = setup(settings, tokenizer, vocabulary, parent["reference"], calibration, LENGTHS)
        if args.additional_generation is not None:
            for length in LENGTHS:
                scorers[length][args.additional_method] = scorers[length][PROPOSED]
        if args.additional_key_mode:
            from iterate_fragment_embedding import group_ids

            assert args.additional_generation is not None
            representative = group_ids(tokenizer, vocabulary,args.additional_key_normalization)
            keys = settings["keys"]
            native = load_reference(Path(parent["reference"]))[1]
            green = green_ids(tokenizer,vocabulary,settings["green_key"],True,
                              settings.get("lexicon_style","casefold"),calibration)

            mode = args.additional_key_mode
            context = None if mode=="short" else representative
            short_context = representative if mode=="short" else range(vocabulary) if mode=="long" else None

            def features(docs):
                return score_ids(docs,keys,green,native,mixed=True,context_ids=context,
                                 group_target=mode=="full",short_context_ids=short_context,
                                 fresh_windows=args.additional_fresh_windows,alias_mix=args.alias_mix,
                                 short_reuse=args.short_reuse)

            def phase(docs):
                from fragment_position_evidence import scores

                return scores(docs,native,keys[0])

            for length in LENGTHS:
                reference = edited_corpus(calibration[:len(calibration)//3], length, "crop",
                                          settings["seed"]+320, tokenizer)
                standard = features(reference)
                prior = detector_scores(standard,standard)["mixed_robust"]
                phase_prior = phase(reference) if args.position_weight else None

                def normalized(docs, standard=standard, prior=prior, phase_prior=phase_prior):
                    value = detector_scores(features(docs),standard)["mixed_robust"]
                    if phase_prior is None:
                        return value
                    strength = args.position_weight
                    channel = (phase(docs)-phase_prior.mean(0))/phase_prior.std(0).clip(.05)
                    return ((1-strength)*(value-prior.mean())/max(.05,prior.std())
                            +strength*(channel @ np.array([.25,.75])))

                scorers[length][args.additional_method] = normalized
        if args.span_fit:
            from iterate_fragment_detector import SpanEvidence, design, original

            assert args.additional_generation is not None
            training = json.loads(args.span_fit.read_text())
            fit = training["fitted"][training["selected"]]
            columns = tuple(fit["columns"])
            weights = np.asarray(fit["weights"])
            native = load_reference(Path(parent["reference"]))[1]
            greens = green_ids(tokenizer,vocabulary,settings["green_key"],True,
                              settings.get("lexicon_style","casefold"),calibration)
            mapped = representative if args.additional_key_mode == "context" else None
            evidence = SpanEvidence(tokenizer, settings["keys"], greens, native, calibration, mapped)
            for length in LENGTHS:
                reference = evidence(edited_corpus(calibration[:len(calibration)//3], length, "crop",
                                                   settings["seed"]+320, tokenizer))
                mean, std = reference.mean(0),reference.std(0).clip(.05)
                normal = (reference-mean)/std
                whole_ref = original(normal)
                span_ref = design(normal,columns) @ weights

                def fitted(docs, mean=mean, std=std, whole_ref=whole_ref, span_ref=span_ref):
                    data = (evidence(docs)-mean)/std
                    score = design(data,columns) @ weights
                    if args.span_blend is None:
                        return score
                    span = (score-span_ref.mean())/max(.05,span_ref.std())
                    whole = (original(data)-whole_ref.mean())/max(.05,whole_ref.std())
                    alpha = args.span_blend
                    return (1-alpha)*whole + alpha*span

                scorers[length][args.additional_method] = fitted
        if args.only_additional:
            assert args.additional_generation is not None
            keep = (PROPOSED,args.additional_method)
            scorers = {length:{name:choice[name] for name in keep} for length,choice in scorers.items()}
        if args.part == "mechanical":
            results = mechanical(sources, tokenizer, settings["seed"] + 320, scorers)
        else:
            results = model_edits(args.part,tokenizer,scorers,methods,args.additional_edits,
                                 args.editor_folders,args.editor_calibration)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
