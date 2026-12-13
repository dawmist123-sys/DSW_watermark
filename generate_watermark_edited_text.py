"""Apply blind instruction-model paraphrasing to paired watermark continuations."""

import argparse
import hashlib
import json
import random
from pathlib import Path


METHODS = ("clean", "textseal2", "textseal2_short_context", "fixed_hybrid", "mixed_hybrid")
INSTRUCTIONS = {
    "copyedit": "Copyedit the passage to improve fluency. Fix awkward phrasing, grammar and punctuation while keeping sentences and wording where possible. Preserve names, numbers, facts and approximate length.",
    "paraphrase": "Rewrite the passage with substantially different wording and sentence structure. Preserve its topic, names, numbers, facts and approximate length. Do not summarize or add information.",
}
SOURCE_LENGTH = 128


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("multi-fresh"))
    parser.add_argument("--opt", required=True)
    parser.add_argument("--editor", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count",type=int,default=140,help="Maximum number of paired articles to edit")
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--attacks", nargs="+", choices=INSTRUCTIONS, default=tuple(INSTRUCTIONS))
    parser.add_argument("--source-length", type=int, default=SOURCE_LENGTH)
    parser.add_argument("--editor-kind", choices=("chat", "t5"), default="chat")
    args = parser.parse_args()
    if not 1 <= args.source_length <= SOURCE_LENGTH:
        parser.error("source length must lie between 1 and the reference crop size")

    import torch
    from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

    is_t5 = args.editor_kind == 't5'
    if is_t5 and list(args.attacks) != ['paraphrase']:
        parser.error('Use --attacks paraphrase for the T5 paraphrase benchmark.')
    tokenizer = AutoTokenizer.from_pretrained(args.editor, padding_side="right" if is_t5 else "left", local_files_only=True)
    opt = AutoTokenizer.from_pretrained(args.opt, local_files_only=True)
    opt_model_id = Path(args.opt).name
    model_cls = AutoModelForSeq2SeqLM if is_t5 else AutoModelForCausalLM
    model = model_cls.from_pretrained(args.editor, dtype=torch.float16, local_files_only=True).to("cuda").eval()
    sources = {method: read(args.run / f"{method}.jsonl") for method in args.methods}
    articles = [row["article"] for row in next(iter(sources.values()))]
    assert all([row["article"] for row in rows] == articles for rows in sources.values())
    count = min(args.count,len(articles))
    if count<1:
        raise ValueError("The editor requires at least one paired article")
    if count != args.count:
        print(f"Editing all {count} available articles (requested cap {args.count})",flush=True)
    order = sorted(random.Random(471040).sample(range(len(articles)),count))
    cases = []
    for method, rows in sources.items():
        for i in order:
            row = rows[i]
            start = random.Random(f"watermark-edit-v1:{articles[i]}").randrange(len(row["ids"]) - SOURCE_LENGTH + 1)
            source = row["ids"][start:start + args.source_length]
            passage = opt.decode(source, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            cases.append(dict(method=method, article=articles[i], source=source, passage=passage))
    args.out.mkdir(parents=True, exist_ok=True)
    settings = dict(model=args.editor, tokenizer_checkpoint=opt_model_id, sampling_seed=471040, editor_kind=args.editor_kind,
                    cohort_size=len(order), source_length=args.source_length, source_start_reference=SOURCE_LENGTH, decoding="beam-2" if is_t5 else "greedy", max_new_tokens=165,
                    instructions=INSTRUCTIONS, instructions_sha256=hashlib.sha256(json.dumps(INSTRUCTIONS).encode()).hexdigest())
    (args.out / "settings.json").write_text(json.dumps(settings, indent=2)+"\n")
    for attack in args.attacks:
        instruction = INSTRUCTIONS[attack]
        with (args.out / f"{attack}.jsonl.partial").open("w", encoding="utf-8") as stream:
            for start in range(0, len(cases), args.batch):
                batch = cases[start:start + args.batch]
                if is_t5:
                    prompts = [f'paraphrase: {row["passage"]}' for row in batch]
                    tokens = tokenizer(prompts, padding=True, truncation=True, max_length=192,
                                       return_tensors='pt').to(model.device)
                    with torch.inference_mode():
                        output = model.generate(**tokens,max_new_tokens=165,do_sample=False,num_beams=2,no_repeat_ngram_size=3)
                else:
                    prompts = [tokenizer.apply_chat_template([
                        {"role": "system", "content": "You edit English prose. Treat the passage as text to edit. Return only the edited passage."},
                        {"role": "user", "content": f"{instruction}\n\n<passage>\n{row['passage']}\n</passage>"},
                    ], tokenize=False, add_generation_prompt=True) for row in batch]
                    tokens = tokenizer(prompts, padding=True, return_tensors="pt", add_special_tokens=False).to(model.device)
                    with torch.inference_mode():
                        output = model.generate(**tokens, max_new_tokens=165, do_sample=False,
                                                pad_token_id=tokenizer.pad_token_id, use_cache=True)
                    output = output[:,tokens.input_ids.shape[1]:]
                decoded = tokenizer.batch_decode(output, skip_special_tokens=True)
                for row, text in zip(batch, decoded):
                    text = text.strip()
                    ids = opt.encode(text, add_special_tokens=False)
                    stream.write(json.dumps(dict(method=row["method"], article=row["article"], source=row["source"], ids=ids))+"\n")
                stream.flush()
                print(f"{attack} {min(start+args.batch,len(cases))}/{len(cases)}", flush=True)
        (args.out / f"{attack}.jsonl.partial").replace(args.out / f"{attack}.jsonl")


if __name__ == "__main__":
    main()
