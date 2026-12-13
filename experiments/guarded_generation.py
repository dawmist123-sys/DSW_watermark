"""Test support restrictions derived from the unwatermarked language model."""
import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from iterate_fragment_embedding import group_ids
from optimize_watermark_embedding import generate_variant, green_ids
from run_multicondition_watermark import read, write_rows
from run_textseal_crop_comparison import load_reference


def candidate_guard(min_relative_prob, mix=1.):
    log_ratio = math.log(min_relative_prob)

    def guard(base, current, green, bias, history):
        eligible = base >= base.amax(1, keepdim=True) + log_ratio
        restricted = current.masked_fill(~eligible, -torch.inf)
        if mix == 1.:
            return restricted
        full_law = current.log_softmax(dim=1) + math.log1p(-mix)
        restricted_law = restricted.log_softmax(dim=1) + math.log(mix)
        return torch.logaddexp(full_law, restricted_law)

    return guard


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--bias", type=float, required=True)
    parser.add_argument("--rho", type=float, required=True)
    parser.add_argument("--short-power", type=float, required=True)
    parser.add_argument("--repeat-penalty", type=float, default=1.6)
    parser.add_argument("--min-relative-prob", type=float, required=True)
    parser.add_argument("--guard-mix", type=float, default=1.)
    parser.add_argument("--context-key-mode", choices=("normalized", "raw"), default="normalized")
    args = parser.parse_args()
    if not 0 <= args.rho <= 1 or not 0 <= args.short_power <= 1 or args.bias < 0:
        parser.error("Invalid watermark probabilities or bias")
    if not 0 < args.min_relative_prob < 1:
        parser.error("--min-relative-prob must be between zero and one")
    if not 0 <= args.guard_mix <= 1:
        parser.error("--guard-mix must be between zero and one")
    torch.set_num_threads(1)
    settings = json.loads((args.run / "settings.json").read_text())
    parent = json.loads((Path(settings["source"]) / "settings.json").read_text())
    checkpoint = settings.get("model", parent["model"])
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.float16, local_files_only=True).to("cuda").eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    cases = [row for row in read(args.run / "prompt_manifest.jsonl") if row["split"] == "test"]
    args.out.mkdir(parents=True, exist_ok=True)
    destination = args.out / "survival_0_guarded_groups_context.jsonl"
    details = {**vars(args), "run": str(args.run), "out": str(args.out),
               "generation_articles": len(cases), "group_keys": "context"}
    configuration = args.out / "settings.json"
    if configuration.exists():
        previous = json.loads(configuration.read_text())
        assert details == {"guard_mix": 1., "context_key_mode": "normalized", **previous}
    else:
        configuration.write_text(json.dumps(details, indent=2) + "\n")
    if destination.exists():
        assert [row["article"] for row in read(destination)] == [row["article"] for row in cases]
        return

    vocab = model.config.vocab_size
    special = sorted(set(tokenizer.all_special_ids) | set(range(len(tokenizer), vocab)))
    green = torch.zeros(vocab, dtype=torch.bool, device=model.device)
    green[list(green_ids(tokenizer, vocab, settings["green_key"], True))] = True
    representative = (torch.as_tensor(group_ids(tokenizer, vocab), device=model.device)
                      if args.context_key_mode == "normalized" else None)
    race = load_reference(Path(parent["reference"]))[2]
    reshape = candidate_guard(args.min_relative_prob, args.guard_mix) if args.guard_mix else None
    rows = generate_variant(
        model, cases, green, special, settings["keys"], race,
        (args.repeat_penalty, False, True), 20, settings["seed"]+3,
        fixed_bias=args.bias, redistribute_green=reshape,
        context_ids=representative, rho=args.rho, short_power=args.short_power)
    temporary = destination.with_suffix(".partial")
    write_rows(temporary, rows)
    temporary.replace(destination)


if __name__ == "__main__":
    main()
