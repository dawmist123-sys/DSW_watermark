"""Paired article bootstrap for the released OPT benchmark."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

from evaluate_watermark_attacks import matched_tpr
from run_multicondition_watermark import roc_areas

ROOT = Path("experiments/supplement")
BOOTSTRAP_SEED = 2026121033
N_BOOT = 2500
PRIMARY = "candidate"
COMPARATORS = ("textseal2", "automark")


def metrics(positive, negative):
    return np.array([roc_areas(positive, negative)["mean_roc_tpr_fpr_0_to_5pct"],
                     matched_tpr(positive, negative, .05)])


def summarize(point, draws):
    return {name: {"value": float(point[index]), "ci95": np.quantile(
        draws[:, index], [.025,.975]).tolist()} for index, name in enumerate(("pauc_0_05","tpr_at_0_05"))}


def compute(conditions, master, draws):
    summary = {}
    for key, condition in conditions.items():
        index = {article:i for i,article in enumerate(condition["article_ids"])}
        local = np.array([index.get(a,-1) for a in master])
        selected = local[draws]
        selected = [row[row>=0] for row in selected]
        complete = local[local>=0]
        values = {}
        paired_draws = {}
        point = {}
        for method in (PRIMARY, *COMPARATORS):
            s = condition["scores"][method]
            p,n = np.array(s["positive"]),np.array(s["negative"])
            point[method] = metrics(p[complete],n[complete])
            estimates = np.stack([metrics(p[row],n[row]) for row in selected])
            paired_draws[method] = estimates
            values[method] = summarize(point[method],estimates)
        summary[key] = {"articles":len(complete),"metrics":values,
                        "delta":{b:summarize(point[PRIMARY]-point[b],paired_draws[PRIMARY]-paired_draws[b]) for b in COMPARATORS}}
    return summary


def exact_count(data, threshold):
    k = int(np.sum(np.array(data)>threshold))
    ci = binomtest(k,len(data)).proportion_ci(method="exact")
    return {"hits": k, "total": len(data), "rate": k/len(data), "ci95":[ci.low,ci.high]}


def main():
    source = json.loads((ROOT.parent/"fresh-evaluation/item-scores.json").read_text())
    conditions = source["conditions"]
    master = sorted(set().union(*(map(lambda row: set(row["article_ids"]), conditions.values()))))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    standard = compute(conditions, master, rng.integers(len(master),size=(N_BOOT,len(master))))
    keys = [f"paraphrase/{n}" for n in (30,50,80)]
    common = sorted(set.intersection(*(set(conditions[k]["article_ids"]) for k in keys)))
    common_conditions = {k:conditions[k] for k in keys}
    same_articles = compute(common_conditions, common, rng.integers(len(common),size=(N_BOOT,len(common))))
    fixed = {}
    for key, row in conditions.items():
        fixed[key] = {}
        for method in (PRIMARY,*COMPARATORS):
            fixed[key][method] = {}
            data = row["scores"][method]
            for policy in ("edit_calibration","crop_calibration"):
                ref = sorted(data[policy], reverse=True)
                result = {}
                for alpha in (.01,.05):
                    threshold = ref[int(alpha * len(ref))]
                    result[str(alpha)] = {"threshold":threshold,
                                          "calibration_articles":len(ref),
                                          "fpr":exact_count(data["negative"],threshold),
                                          "tpr":exact_count(data["positive"],threshold)}
                fixed[key][method][policy] = result
    audited = standard["paraphrase/50"]["metrics"][PRIMARY]
    assert all(0 <= audited[k]["value"] <= 1 for k in ("pauc_0_05","tpr_at_0_05"))
    report = {"seed":BOOTSTRAP_SEED,"replicates":N_BOOT, "conditions":standard,
              "common_30_50_80_articles":same_articles,"fixed_wording_matched_negative":fixed}
    (ROOT/"opt-confidence.json").write_text(json.dumps(report,indent=2) + "\n")
    print(json.dumps(standard["paraphrase/50"],indent=2),flush=True)


if __name__=="__main__":
    main()
