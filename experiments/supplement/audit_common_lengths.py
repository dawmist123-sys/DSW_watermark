"""Compare natural-edit length tiers on the same set of source articles."""
import argparse
import json
from pathlib import Path

from llama_full_audit import independent_metric, PAUC


def compare(conditions, methods, attack):
    rows = {length: conditions[f"{attack}/{length}"] for length in (30, 50, 80)}
    shared = set.intersection(*(set(row["article_ids"]) for row in rows.values()))
    if not shared:
        return {"shared_articles": 0}
    results = {}
    for length, row in rows.items():
        offsets = [index for index, article in enumerate(row["article_ids"]) if article in shared]
        source = row.get("scores", row.get("results"))
        values = {}
        for method in methods:
            sample = source[method]
            positive = [sample["positive"][index] for index in offsets]
            negative = [sample["negative"][index] for index in offsets]
            metrics = independent_metric(positive, negative)
            values[method] = {"pauc": metrics[PAUC], "tpr05": metrics["tpr@0.05"]}
        results[length] = {"eligible_articles": len(row["article_ids"]), "methods": values}
    return {"shared_articles": len(shared), "lengths": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=("opt", "llama"))
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    conditions = json.loads(args.raw.read_text(encoding="utf-8"))["conditions"]
    if args.experiment == "opt":
        methods = ("candidate", "automark_094", "textseal2_090")
        attacks = ("paraphrase",)
    else:
        methods = ("dsw", "automark", "textseal2", "dualguard")
        attacks = ("copyedit", "paraphrase")
    results = {attack: compare(conditions, methods, attack) for attack in attacks}
    draft = args.output.with_suffix(".partial")
    draft.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    draft.replace(args.output)


if __name__ == "__main__":
    main()
