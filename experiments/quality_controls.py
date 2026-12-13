"""Generate matched-quality comparison points without changing baseline algorithms."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from compare_watermark_baselines_updated import quality
from guarded_generation import candidate_guard
from optimize_watermark_embedding import green_ids
from run_multicondition_watermark import read, write_rows
from run_textseal_crop_comparison import generate_copula, load_reference

ROOT = Path("experiments")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rhos", type=float, nargs="+", default=(.90, .94, .96, .98))
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--guard-mix", type=float, default=1.)
    parser.add_argument("--guard-floors", type=float, nargs="*", default=(.000008, .00002, .00006, .00015, .005, .015, .035))
    args = parser.parse_args()
    torch.set_num_threads(1)
    settings = json.loads((args.run / "settings.json").read_text())
    parent = json.loads((Path(settings["source"]) / "settings.json").read_text())
    checkpoint = settings.get("model", parent["model"])
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float16, local_files_only=True).to("cuda").eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    cases = [row for row in read(args.run / "prompt_manifest.jsonl") if row["split"] == "test"]
    vocab = model.config.vocab_size
    special = sorted(set(tokenizer.all_special_ids) | set(range(len(tokenizer), vocab)))
    mask = torch.zeros(vocab, device=model.device, dtype=torch.bool)
    mask[list(green_ids(tokenizer, vocab, settings["green_key"], False))] = True
    ops = load_reference(Path(parent["reference"]))
    args.out.mkdir(parents=True, exist_ok=True)
    sources = {}
    for method, keys in (("automark", settings["keys"][:1]), ("textseal2", settings["keys"])):
        variants = [(f"{round(rho*100):03d}", rho, None) for rho in args.rhos]
        if args.only is not None:
            variants.extend(("guard" + format(floor, ".8f").rstrip("0").split(".")[1], .98, floor) for floor in args.guard_floors)
        for variant, rho, floor in variants:
            tag = f"{method}_{variant}"
            if args.only is not None and tag not in args.only:
                continue
            path = args.out / f"{tag}.jsonl"
            if path.exists():
                sources[tag] = read(path)
            else:
                print("Generating", tag, flush=True)
                sources[tag] = generate_copula(model, cases, mask, special, 20, settings["seed"]+3, keys,
                                                ops, rho, 0, skip_repeats=True,
                                                restrict_candidates=None if floor is None else candidate_guard(floor, args.guard_mix))
                write_rows(path, sources[tag])
            assert [r["article"] for r in sources[tag]] == [r["article"] for r in cases]
    del model, mask
    torch.cuda.empty_cache()
    assert sources
    result = quality(sources, tokenizer, cases)
    (args.out / "quality.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
