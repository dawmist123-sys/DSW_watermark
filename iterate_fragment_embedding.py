"""Test green-list bias that prioritizes token groups likely to survive editing."""

import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import unicodedata

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluate_watermark_opt_natural import read_groups
from optimize_watermark_embedding import generate_variant, green_ids
from run_multicondition_watermark import read
from run_textseal_crop_comparison import load_reference
from run_watermark_crop_experiment import write_rows


ROOT = Path("iteration8h")
DEVELOPMENT = Path("optimization-dev")
NORMALIZATIONS = ("full", "keep-space", "keep-case", "stem")


def cohort(rows):
    return sorted(rows, key=lambda row: hashlib.sha256(("fragment-dev-v1:"+row["article"]).encode()).digest())


def labels(tokenizer, key_normalization="full"):
    vocabulary = len(tokenizer)
    stemmer = None
    if key_normalization == "stem":
        from nltk.stem.snowball import EnglishStemmer

        stemmer = EnglishStemmer()

    @lru_cache(maxsize=300000)
    def label(token):
        if token >= vocabulary:
            return f"#{token}"
        normalized = unicodedata.normalize("NFKC", tokenizer.decode([token], clean_up_tokenization_spaces=False))
        if key_normalization != "keep-space":
            normalized = normalized.strip()
        if key_normalization != "keep-case":
            normalized = normalized.casefold()
        if stemmer is not None and normalized.isascii() and normalized.isalpha() and len(normalized) >= 4:
            stem = stemmer.stem(normalized)
            if len(stem) >= 3:
                normalized = stem
        return normalized if normalized and "\ufffd" not in normalized else f"#{token}"
    return label


def shape(piece):
    if piece.isdigit():
        return "number", min(len(piece), 4)
    if piece.isalpha():
        return "letters", min(len(piece)//3, 4)
    if piece.isalnum():
        return "alphanumeric", min(len(piece)//3, 4)
    return "other", min(len(piece)//3, 4)


def group_ids(tokenizer, vocabulary, key_normalization="full"):
    label = labels(tokenizer,key_normalization)
    representatives = {}
    return [representatives.setdefault(label(t), t) for t in range(vocabulary)]


def lexical_anchors(tokenizer, vocabulary, primary_length):
    label = labels(tokenizer)
    words = [label(token) for token in range(vocabulary)]
    return [word.isalpha() and len(word)>=primary_length for word in words]


def learn_survival(tokenizer, size, cases, source_tokenizer=None):
    train = {r["article"] for r in cohort(cases)[:60]}
    source_label = labels(source_tokenizer or tokenizer)
    occurrence, survived, shape_count, shape_hits = Counter(), Counter(), Counter(), Counter()
    for attack in ("copyedit", "paraphrase"):
        clean = read_groups(ROOT/"dev-edited"/f"{attack}.jsonl")["clean"]
        for article in sorted(train):
            example = clean[article]
            before, after = [[source_label(t) for t in example[key]] for key in ("source","ids")]
            hit = {i + offset for i, _, length in SequenceMatcher(None, before, after, autojunk=False)
                   .get_matching_blocks() for offset in range(length)}
            for i, group in enumerate(before):
                unit = shape(group)
                occurrence[group] += 1
                shape_count[unit] += 1
                survived[group] += i in hit
                shape_hits[unit] += i in hit
    average = sum(survived.values())/sum(occurrence.values())

    def estimate(group):
        unit = shape(group)
        prior = (shape_hits[unit] + 20*average)/(shape_count[unit] + 20)
        return (survived[group] + 12*prior)/(occurrence[group] + 12)

    target_label = labels(tokenizer)
    survival = np.asarray([estimate(target_label(t)) for t in range(size)], dtype=np.float32)
    return survival, {"training_articles": len(train), "aligned_positions": sum(occurrence.values()),
                      "mean_survival": average, "distinct_groups": len(occurrence)}


def redistribution(survival, strength, candidate_margin=None, groupings=None, history_decay=0.,
                   group_cap=0.):
    def kl(log_prob, offset):
        logits = log_prob + offset
        log_z = logits.logsumexp(1, keepdim=True)
        return ((logits - log_z).exp()*offset).sum(1, keepdim=True) - log_z

    def reshape(base, current, green, delta, history=None):
        del base
        flat = delta[:, None]*green
        penalized = current - flat
        log_p = penalized.log_softmax(dim=1)
        target = kl(log_p, flat).clamp_min(0)
        favored = (2*green.float() - 1)/2
        survival_offset = delta[:, None]*strength*favored*survival
        if candidate_margin is not None:
            allowed = (penalized.amax(dim=1, keepdim=True) - penalized) <= candidate_margin
            survival_offset = survival_offset * allowed
        green_offset = flat.clone() if group_cap else flat
        if history_decay or group_cap:
            rows, columns, decays = [], [], []
            capped_rows, capped_columns = [], []
            groups, membership = groupings
            for i, counts in enumerate(history):
                repeated = Counter()
                for token, count in counts.items():
                    repeated[membership[token]] += count
                for group, count in repeated.items():
                    tokens = groups[group]
                    if history_decay:
                        rows.extend([i]*len(tokens))
                        columns.extend(tokens)
                        decays.extend([1/(1+history_decay*count)]*len(tokens))
                    if group_cap and count >= 2 and len(group) >= 4 and group.isalpha():
                        capped_rows.extend([i]*len(tokens))
                        capped_columns.extend(tokens)
            if rows:
                survival_offset[rows, columns] *= survival_offset.new_tensor(decays)
            if capped_rows:
                green_offset[capped_rows, capped_columns] *= 1-group_cap
        perturbation = green_offset + survival_offset
        lo = torch.zeros_like(target)
        hi = torch.full_like(target, 4.)
        for _ in range(9):
            mid = (lo + hi)/2
            enough = kl(log_p, mid*perturbation) >= target
            hi = torch.where(enough, mid, hi)
            lo = torch.where(enough, lo, mid)
        return penalized + ((hi+lo)/2)*perturbation
    return reshape


def context_policy(survival, average, strength):
    def weights(context):
        # Both short and long windows require the immediate neighbor. The long
        # window also requires the earlier two tokens. Use their survival
        # product as a relative proxy, with bounded changes from equal weights.
        earlier = survival[context[:, :2]].prod(1)
        power = (.5 + strength*(average**2 - earlier)).clamp(.28, .75)
        return power.sqrt()
    return weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--strength", nargs="+", type=float, default=(.6,1.2))
    parser.add_argument("--candidate-margin", nargs="*", type=float)
    parser.add_argument("--context-strength", type=float, default=0.)
    parser.add_argument("--history-decay", type=float, default=0.)
    parser.add_argument("--green-group-cap", type=float, default=0.)
    parser.add_argument("--group-keys", choices=("context", "full", "short", "long"))
    parser.add_argument("--key-normalization",choices=NORMALIZATIONS,default="full")
    parser.add_argument("--base-bias", type=float, default=.92)
    parser.add_argument("--copula-rho", type=float, default=.98)
    parser.add_argument("--short-power", type=float, default=.5)
    parser.add_argument("--repeat-penalty", type=float, default=1.6)
    parser.add_argument("--canonical-repeat-penalty", type=float, default=0.)
    parser.add_argument("--anchor-length", type=int, default=0)
    parser.add_argument("--fresh-windows", action="store_true")
    parser.add_argument("--morph-strength", type=float, default=0.)
    parser.add_argument("--position-power", type=float, default=0.)
    parser.add_argument("--entropy-floor", type=float, default=0.)
    parser.add_argument("--seed-offset",type=int,default=0)
    parser.add_argument("--alias-mix",type=float,default=0.)
    parser.add_argument("--short-reuse",type=float,default=0.)
    args = parser.parse_args()
    if args.anchor_length and args.group_keys != "context":
        parser.error("anchors require normalized context keys")
    if args.fresh_windows and (args.group_keys != "context" or args.anchor_length):
        parser.error("independent window freshness requires adjacent normalized context keys")
    if args.position_power and args.fresh_windows:
        parser.error("position-keyed experiments use the original window reuse policy")
    if args.alias_mix and (args.group_keys!="context" or args.fresh_windows or args.anchor_length):
        parser.error("raw and normalized window mixing requires conventional adjacent context keys")
    if args.short_reuse and not args.fresh_windows:
        parser.error("attenuated short-context reuse requires the independent-window policy")
    if not (0 < args.copula_rho <= 1 and 0 < args.short_power < 1 and args.base_bias >= 0
            and args.repeat_penalty >= 0 and args.canonical_repeat_penalty >= 0
            and 0 <= args.green_group_cap < 1 and 0 <= args.morph_strength <= 3
            and 0 <= args.position_power < 1 and args.entropy_floor >= 0 and 0 <= args.alias_mix < 1
            and 0 <= args.short_reuse <= 1):
        parser.error("rho and short power must be valid probabilities and penalties nonnegative")
    torch.set_num_threads(1)
    settings = json.loads((args.run/"settings.json").read_text())
    parent = json.loads((Path(settings["source"])/"settings.json").read_text())
    checkpoint = settings.get("model", parent["model"])
    model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True,
                                                dtype=torch.float16).to("cuda").eval()
    print("Model loaded", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    source_tokenizer = AutoTokenizer.from_pretrained(parent["model"], local_files_only=True) if checkpoint != parent["model"] else None
    vocab = model.config.vocab_size
    development = [r for r in read(DEVELOPMENT/"prompt_manifest.jsonl") if r["split"]=="test"]
    cases = [r for r in read(args.run/"prompt_manifest.jsonl") if r["split"]=="test"]
    if args.run == DEVELOPMENT:
        validation = {r["article"] for r in cohort(development)[60:]}
        cases = [r for r in cases if r["article"] in validation]
    survival, statistics = learn_survival(tokenizer, vocab, development, source_tokenizer)
    print("Learned survival", statistics, "generation samples", len(cases), flush=True)
    preference = torch.from_numpy(np.clip((survival-statistics["mean_survival"])*3., -1., 1.)).to(model.device)
    green = torch.zeros(vocab, dtype=torch.bool, device=model.device)
    green[list(green_ids(tokenizer, vocab, settings["green_key"], True))] = True
    special = sorted(set(tokenizer.all_special_ids) | set(range(len(tokenizer), vocab)))
    race = load_reference(Path(parent["reference"]))[2]
    args.out.mkdir(parents=True, exist_ok=True)
    margins = args.candidate_margin or [None]
    groupings = None
    if args.history_decay or args.green_group_cap:
        label = labels(tokenizer)
        membership = [label(t) for t in range(vocab)]
        groups = defaultdict(list)
        for token, group in enumerate(membership):
            groups[group].append(token)
        groupings = groups, membership
    (args.out/"settings.json").write_text(json.dumps({**statistics,"strengths":args.strength,"margins":margins,
                                                       "context_strength":args.context_strength,
                                                       "history_decay":args.history_decay,
                                                       "green_group_cap":args.green_group_cap,
                                                       "group_keys":args.group_keys,
                                                       "key_normalization":args.key_normalization,
                                                       "base_bias":args.base_bias,
                                                       "copula_rho":args.copula_rho,
                                                       "short_power":args.short_power,
                                                       "repeat_penalty":args.repeat_penalty,
                                                       "canonical_repeat_penalty":args.canonical_repeat_penalty,
                                                       "anchor_length":args.anchor_length,
                                                       "fresh_windows":args.fresh_windows,
                                                       "morph_strength":args.morph_strength,
                                                       "position_power":args.position_power,
                                                       "entropy_floor":args.entropy_floor,
                                                       "seed_offset":args.seed_offset,
                                                       "alias_mix":args.alias_mix,
                                                       "short_reuse":args.short_reuse,
                                                       "generation_articles":len(cases)}, indent=2))
    context_weight = None
    if args.context_strength:
        context_weight = context_policy(torch.from_numpy(survival).to(model.device),
                                        statistics["mean_survival"], args.context_strength)
    context_ids = (torch.tensor(group_ids(tokenizer,vocab,args.key_normalization),device=model.device)
                   if args.group_keys else None)
    canonical_repeat = None
    if args.canonical_repeat_penalty:
        repeat_groups = group_ids(tokenizer,vocab)
        aliases = defaultdict(list)
        for token, group in enumerate(repeat_groups):
            aliases[group].append(token)
        canonical_repeat = repeat_groups, aliases
    anchors = lexical_anchors(tokenizer,vocab,args.anchor_length) if args.anchor_length else None
    for strength, margin in ((s, m) for s in args.strength for m in margins):
        name = f"survival_{strength:g}".replace(".", "_")
        if margin is not None:
            name += f"_margin_{margin:g}".replace(".", "_")
        if args.context_strength:
            name += f"_context_{args.context_strength:g}".replace(".", "_")
        if args.history_decay:
            name += f"_history_{args.history_decay:g}".replace(".", "_")
        if args.green_group_cap:
            name += f"_group_cap_{args.green_group_cap:g}".replace(".", "_")
        if args.canonical_repeat_penalty:
            name += f"_canonical_repeat_{args.canonical_repeat_penalty:g}".replace(".", "_")
        if args.fresh_windows:
            name += "_freshwindows"
        if args.short_reuse:
            name += f"_reuse_{args.short_reuse:g}".replace(".","_")
        if args.morph_strength:
            name += f"_morph_{args.morph_strength:g}".replace(".","_")
        if args.position_power:
            name += f"_phase_{args.position_power:g}".replace(".","_")
        if args.entropy_floor:
            name += f"_entropy_{args.entropy_floor:g}".replace(".","_")
        if args.seed_offset:
            name += f"_seed_{args.seed_offset}"
        if args.alias_mix:
            name += f"_alias_mix_{args.alias_mix:g}".replace(".","_")
        for key, value, default in (("bias",args.base_bias,.92),("rho",args.copula_rho,.98),
                                     ("short",args.short_power,.5),("penalty",args.repeat_penalty,1.6)):
            if value != default:
                name += f"_{key}_{value:g}".replace(".", "_")
        if args.group_keys:
            if args.key_normalization != "full":
                name += "_"+args.key_normalization.replace("-","")
            if args.anchor_length:
                name += f"_anchor_{args.anchor_length}"
            name += f"_groups_{args.group_keys}"
        target = args.out/f"{name}.jsonl"
        if target.exists():
            assert [r["article"] for r in read(target)] == [r["article"] for r in cases]
            continue
        print(name, flush=True)
        redistribute = (redistribution(preference, strength, margin, groupings,
                                        args.history_decay, args.green_group_cap)
                        if strength or args.green_group_cap else None)
        rows = generate_variant(model, cases, green, special, settings["keys"], race, (args.repeat_penalty, False, True),
                                20, settings["seed"]+3+args.seed_offset, fixed_bias=args.base_bias, redistribute_green=redistribute,
                                context_weight=context_weight, context_ids=context_ids,
                                group_target=args.group_keys == "full", rho=args.copula_rho, short_power=args.short_power,
                                anchors=anchors, group_windows=args.group_keys if args.group_keys in ("short","long") else "both",
                                canonical_repeat=canonical_repeat, canonical_repeat_penalty=args.canonical_repeat_penalty,
                                fresh_windows=args.fresh_windows,morph_strength=args.morph_strength,
                                position_power=args.position_power,entropy_floor=args.entropy_floor,alias_mix=args.alias_mix,
                                short_reuse=args.short_reuse)
        write_rows(target, rows)


if __name__ == "__main__":
    main()
