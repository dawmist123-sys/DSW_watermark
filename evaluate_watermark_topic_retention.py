"""Compare continuation-topic alignment under paired watermark generators."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from evaluate_watermark_text_quality import METHODS, WORD, estimate, read


@torch.inference_mode()
def embed(texts, model, tokenizer):
    chunks = []
    for start in range(0, len(texts), 32):
        encoded = tokenizer(texts[start:start + 32], padding=True, truncation=True, max_length=256,
                            return_tensors="pt").to(model.device)
        vectors = model(**encoded).last_hidden_state
        mask = encoded.attention_mask.unsqueeze(-1)
        pooled = (vectors * mask).sum(1) / mask.sum(1)
        chunks.append(torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy())
    return np.concatenate(chunks)


def word_ngrams(text):
    words = WORD.findall(text.casefold())
    return list(zip(words, words[1:], words[2:], words[3:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("multi-fresh"))
    parser.add_argument("--dualga", type=Path, default=Path("multi-dualga/dualga.jsonl"))
    parser.add_argument("--opt-tokenizer", required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--candidate", default="mixed_hybrid")
    args = parser.parse_args()
    opt = AutoTokenizer.from_pretrained(args.opt_tokenizer, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(args.encoder, local_files_only=True)
    model = AutoModel.from_pretrained(args.encoder, local_files_only=True).to("cuda").eval()
    manifest = [row for row in read(args.run / "prompt_manifest.jsonl") if row["split"] == "test"]
    articles = [row["article"] for row in manifest]
    prefixes = opt.batch_decode([row["ids"] for row in manifest], skip_special_tokens=True)
    prefix_vectors = embed(prefixes, model, tokenizer)
    prompt_ngrams = [set(word_ngrams(text)) for text in prefixes]
    n = len(articles)
    i = np.arange(n)
    rng = np.random.default_rng(2501831)
    bootstrap = rng.integers(0, n, (4000, n))
    distractors = np.array([rng.choice(n - 1, 7, replace=False) for _ in articles])
    distractors += distractors >= i[:, None]
    outputs = {}
    for method in args.methods:
        path = args.run / f"{method}.jsonl"
        if method == "dualga" and not path.is_file():
            path = args.dualga
        rows = read(path)
        assert [row["article"] for row in rows] == articles
        decoded = opt.batch_decode([row["ids"] for row in rows], skip_special_tokens=True)
        similarity = embed(decoded, model, tokenizer) @ prefix_vectors.T
        paired = similarity[i, i]
        unmatched = similarity[i[:, None], distractors]
        copied = []
        for text, original in zip(decoded, prompt_ngrams):
            ngrams = word_ngrams(text)
            copied.append(sum(gram in original for gram in ngrams) / len(ngrams) if ngrams else 0)
        outputs[method] = dict(topic_cosine=paired, topic_cosine_gap=paired-unmatched.mean(axis=1),
                               topic_top1=(paired > unmatched.max(axis=1)).astype(float), prompt_copy4=np.array(copied))
    summary = {method: {name: estimate(values, bootstrap) for name, values in result.items()}
               for method, result in outputs.items()}
    references = ("clean", "textseal2", "textseal2_short_context", "fixed_hybrid", "fixed_mixed", "short_context")
    contrasts = {reference: {name: estimate(values-outputs[reference][name], bootstrap)
                            for name, values in outputs[args.candidate].items()}
                 for reference in references if reference in outputs and reference != args.candidate}
    result = dict(articles=n, encoder=str(args.encoder), revision=(args.encoder/"revision.txt").read_text().strip(),
                  candidates=8, summaries=summary)
    result[f"{args.candidate}_minus"] = contrasts
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
