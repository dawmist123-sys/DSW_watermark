"""Generate every reported baseline and the frozen DSW on the Llama manifest."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from audit_watermark_baselines import author_greenlist, generate as audited_generate
from evaluation import ROOT
from guarded_generation import candidate_guard
from iterate_fragment_embedding import group_ids
from optimize_watermark_embedding import generate_variant, green_ids
from run_dualguard_adapter import DualGuard
from run_multicondition_watermark import extra_baselines, read, write_rows
from run_optimization_baselines import green_generator, greenlist_generation
from run_textseal_crop_comparison import generate_copula, load_reference
from run_watermark_crop_experiment import GENERATED, generate

METHODS = ("dsw", "kgw", "morphmark_author", "automark", "textseal2", "textseal",
           "synthid", "dualguard", "unigram", "dualga_026", "dualga")
SOURCES = ("clean", *METHODS)
FINAL = dict(fixed_bias=.75, rho=.97, short_power=.65)
GUARD = dict(min_relative_prob=.000008, mix=.25)
PENALTY = 2.1
REFERENCE = ROOT / "llama"


def atomic_rows(path, rows):
    temporary = path.with_suffix(".partial")
    write_rows(temporary, rows)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    stages = out / "buckets"
    stages.mkdir(exist_ok=True)
    settings = json.loads((REFERENCE / "settings.json").read_text())
    parent = json.loads((Path(settings["source"]) / "settings.json").read_text())
    model_path = settings["model"]
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float16,
                                                device_map={"": 0}, local_files_only=True).eval()
    cases = [r for r in read(REFERENCE / "prompt_manifest.jsonl") if r["split"] == "test"]
    if args.smoke:
        cases = cases[:3]
    assert len(cases) == (3 if args.smoke else 220) and len({r["article"] for r in cases}) == len(cases)
    buckets = defaultdict(list)
    for r in cases:
        buckets[len(r["ids"])].append(r)
    batch_size = settings["batch_size"]
    ckpt = model.config.vocab_size
    special = sorted(set(tok.all_special_ids) | set(range(len(tok), ckpt)))
    keys = settings["keys"]
    green_raw = torch.zeros(ckpt, device=model.device, dtype=torch.bool)
    green_raw[list(green_ids(tok, ckpt, settings["green_key"], False))] = True
    green_canonical = torch.zeros_like(green_raw)
    green_canonical[list(green_ids(tok, ckpt, settings["green_key"], True))] = True
    groups = torch.as_tensor(group_ids(tok, ckpt), device=model.device)
    ops = load_reference(Path(parent["reference"]))
    reference_run, _ = extra_baselines(model, tok, keys[0], special, batch_size)
    lookup = {name:green_generator(ckpt, keys[0], name) for name in ("kgw", "dualga")}
    author = author_greenlist(ckpt, 15485863)
    target = json.loads(Path("joint-dualga/metrics.json").read_text())["tuned_target"]
    assert abs(target - .18) < 1e-8, target
    config = dict(model_repo=settings["model_repo"], model=model_path,
                  generation_tokens=GENERATED, seed=settings["seed"], batch_size=batch_size,
                  data_manifest=str(REFERENCE/"prompt_manifest.jsonl"), prompt_count=len(cases),
                  generation_length_buckets=True,
                  dsw={**FINAL, **GUARD, "repeat_penalty":PENALTY, "detector_blend":[.8,.2]},
                  methods=list(SOURCES))
    config_path = out / "run-config.json"
    if config_path.exists():
        assert json.loads(config_path.read_text()) == config
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n")

    dualguard = None
    timing = out / "generation-timings.json"
    timed = json.loads(timing.read_text()) if timing.exists() else {}
    for method in SOURCES:
        destination = out / f"{method}.jsonl"
        if destination.exists():
            rows = read(destination)
            assert [r["article"] for r in rows] == [r["article"] for r in cases]
            assert all(len(r["ids"]) == GENERATED for r in rows)
            continue
        if method == "dualguard":
            torch.cuda.empty_cache()
            dualguard = DualGuard(tok, ckpt, keys[0], short_batch=128, prefix_batch=32)
        started = perf_counter()
        result = {}
        for bucket_index, (width, batch) in enumerate(sorted(buckets.items()), 1):
            cache_path = stages / f"{method}-{width}.jsonl"
            seed = settings["seed"] + 3 + 1009 * width
            if cache_path.exists():
                vals = read(cache_path)
            else:
                if method == "dsw":
                    vals = generate_variant(model, batch, green_canonical, special, keys, ops[2],
                        (PENALTY,False,True),batch_size,seed,redistribute_green=candidate_guard(**GUARD),
                        context_ids=groups, **FINAL)
                elif method in ("automark", "textseal2"):
                    vals = generate_copula(model,batch,green_raw,special,batch_size,seed,
                        keys if method=="textseal2" else keys[:1],ops,.98,skip_repeats=True)
                elif method in ("kgw", "dualga"):
                    vals = greenlist_generation(model,batch,special,seed,batch_size,lookup[method],method)
                elif method in ("morphmark_author", "dualga_026"):
                    local_lookup = author if method=="morphmark_author" else lookup["dualga"]
                    vals = [row for i in range(0,len(batch),batch_size)
                            for row in audited_generate(model,batch[i:i+batch_size],special,seed+i,
                                                        local_lookup,method)]
                elif method=="dualguard":
                    vals = dualguard.generate(model,batch,batch_size,seed,special)
                elif method in ("textseal", "synthid"):
                    vals = reference_run(method,batch,seed)
                else:
                    mode, strength = ("clean",0.) if method=="clean" else ("fixed",1.05)
                    vals = generate(model,batch,green_raw,special,mode,strength,batch_size,seed)
                assert [r["article"] for r in vals] == [r["article"] for r in batch], (method,width)
                assert all(len(r["ids"]) == GENERATED for r in vals), (method,width)
                atomic_rows(cache_path, vals)
            assert [r["article"] for r in vals] == [r["article"] for r in batch]
            result.update({r["article"]:r for r in vals})
            print("Generated",method,bucket_index,len(buckets),len(result),len(cases),flush=True)
        atomic_rows(destination,[result[r["article"]] for r in cases])
        timed[method] = {"elapsed_seconds_this_run":perf_counter()-started,"articles":len(cases)}
        timing.write_text(json.dumps(timed,indent=2)+"\n")
    print("All Llama generations complete",flush=True)


if __name__=="__main__":
    main()
