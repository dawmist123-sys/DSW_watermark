"""Fit and evaluate short-fragment detector alternatives on separated cohorts."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import unicodedata

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
from transformers import AutoConfig, AutoTokenizer

from evaluate_watermark_attacks import SYNTHETIC, align_lengths, edit, encode, matched_tpr
from evaluate_watermark_opt_natural import read_groups
from evaluate_watermark_optimization import ATTACKS, edited_corpus
from optimize_watermark_embedding import green_ids
from run_multicondition_watermark import read, roc_areas, score_ids, transformed
from run_textseal_crop_comparison import load_reference


LENGTHS = (30, 50, 80)
PAUC = "mean_roc_tpr_fpr_0_to_5pct"
REFERENCE = "original"


def original(x):
    a, b, tail, short = x[:, :4].T
    return np.maximum.reduce([a, .6*a+b, .65*short+b, .45*tail+b, .4*a+.35*short+b])


class Evidence:
    def __init__(self, tokenizer, keys, greens, native, representation=None):
        self.tokenizer = tokenizer
        self.keys = keys
        self.greens = greens
        self.native = native
        self.representation = representation

    def key_token(self, token):
        return token if self.representation is None else self.representation[token]

    @lru_cache(maxsize=32768)
    def label(self, token):
        piece = self.tokenizer.decode([token], clean_up_tokenization_spaces=False)
        canonical = unicodedata.normalize("NFKC", piece).strip().casefold()
        return canonical if canonical and "\ufffd" not in canonical else f"#{token}"

    def group_vote(self, ids):
        groups = Counter((self.label(token), token in self.greens) for token in ids)
        signed = sum((1 if green else -1)*np.sqrt(count) for (_, green), count in groups.items())
        return signed / np.sqrt(max(1, len(ids)))

    def gap_votes(self, docs):
        # Score likely left neighbors at distances 1–3 with the existing short key.
        # Taking maxima across distances is also done for the independent null.
        owner, slot, previous, target = [], [], [], []
        slots = 0
        for index, ids in enumerate(docs):
            seen = set()
            for t in range(3, len(ids)):
                window = tuple(self.key_token(token) for token in ids[t-3:t])
                row = (window, ids[t])
                if row in seen:
                    continue
                seen.add(row)
                for token in dict.fromkeys(window):
                    slot.append(slots)
                    previous.append(token)
                    target.append(ids[t])
                owner.append(index)
                slots += 1
        if not slots:
            return np.zeros(len(docs))
        owners = np.asarray(owner)
        prev = torch.tensor(previous)
        contexts = torch.stack((torch.zeros_like(prev), torch.zeros_like(prev), prev), dim=1)
        raw = self.native(contexts, torch.tensor(target), self.keys[:1], "hires").numpy()
        best = np.zeros(slots)
        np.maximum.at(best, slot, raw)
        total = np.bincount(owners, weights=best, minlength=len(docs))
        counts = np.bincount(owners, minlength=len(docs))
        return (total - 1.7 * counts) / np.sqrt(np.maximum(1, counts))

    def __call__(self, docs):
        base = score_ids(docs, self.keys, self.greens, self.native, mixed=True,
                         context_ids=self.representation)
        votes = np.asarray([self.group_vote(ids) for ids in docs])
        return np.column_stack((base, votes, self.gap_votes(docs)))


class NormalizedEvidence(Evidence):
    def __init__(self, tokenizer, keys, greens, native, calibration, representation=None):
        super().__init__(tokenizer, keys, greens, native, representation)
        frequency = Counter(t for row in calibration for t in row["ids"])
        groups = defaultdict(list)
        for token in range(len(tokenizer)):
            groups[self.label(token)].append(token)
        self.aliases = {label: sorted(ids, key=lambda t: (-frequency[t], t))[:3]
                        for label, ids in groups.items() if len(ids) > 1}

    def lexical_context(self, docs):
        owner, slot, previous, target = [], [], [], []
        slots = 0
        for i, ids in enumerate(docs):
            for left, right in dict.fromkeys(zip(ids, ids[1:])):
                owner.append(i)
                pairs = [(left, right)]
                pairs.extend((alias, right) for alias in self.aliases.get(self.label(left), []) if alias != left)
                pairs.extend((left, alias) for alias in self.aliases.get(self.label(right), []) if alias != right)
                for p, t in dict.fromkeys((self.key_token(p),t) for p,t in pairs):
                    slot.append(slots)
                    previous.append(p)
                    target.append(t)
                slots += 1
        prev = torch.tensor(previous)
        contexts = torch.stack((torch.zeros_like(prev), torch.zeros_like(prev), prev), dim=1)
        raw = self.native(contexts, torch.tensor(target), self.keys[:1], "hires").numpy()
        best = np.zeros(slots)
        np.maximum.at(best, slot, raw)
        count = np.bincount(owner, minlength=len(docs))
        total = np.bincount(owner, weights=best, minlength=len(docs))
        return (total - 1.6*count)/np.sqrt(np.maximum(1, count))

    def localized(self, docs):
        chunks = []
        for ids in docs:
            width = max(12, round(.65*len(ids)))
            extra = max(0, len(ids)-width)
            chunks.extend(ids[start:start+width] for start in (0, extra//2, extra))
        base = score_ids(chunks, self.keys, self.greens, self.native, mixed=True,
                         context_ids=self.representation)
        value = base[:, 0] + base[:, 1]
        return np.max(value.reshape(len(docs), 3), axis=1)

    def __call__(self, docs):
        return np.column_stack((super().__call__(docs), self.lexical_context(docs), self.localized(docs)))


class MixtureEvidence(NormalizedEvidence):
    def retained_values(self, docs, dedup=True):
        pairs, owners = [], []
        for index, ids in enumerate(docs):
            context = [self.key_token(token) for token in ids]
            unique = list(zip(context, context[1:], context[2:], ids[3:]))
            if dedup:
                unique = list(dict.fromkeys(unique))
            pairs.extend(unique)
            owners.extend([index]*len(unique))
        tokens = torch.tensor(pairs)
        short = tokens[:, :3].clone()
        short[:, :2] = 0
        a = self.native(short, tokens[:, 3], self.keys[:1], "hires")
        b = self.native(tokens[:, :3], tokens[:, 3], self.keys[1:], "hires")
        av = torch.special.ndtri((-a).exp().clamp(1e-12,1-1e-12))
        bv = torch.special.ndtri((-b).exp().clamp(1e-12,1-1e-12))
        combined = -torch.special.log_ndtr((av+bv)/np.sqrt(2)).numpy()
        return combined, a.numpy(), owners, pairs

    def surviving_mark(self, docs, rate):
        # Final tails are calibrated empirically since both channels and nearby
        # observations share evidence.
        combined, sa, owners, _ = self.retained_values(docs)
        reference = np.log(1-rate)
        retained = np.log(rate*.5)
        weights = np.logaddexp(reference, retained+.5*combined) + np.logaddexp(reference, retained+.5*sa)
        total = np.bincount(owners, weights=weights, minlength=len(docs))
        count = np.bincount(owners, minlength=len(docs))
        return total / np.sqrt(np.maximum(1,count))

    def __call__(self, docs):
        return np.column_stack((super().__call__(docs), self.surviving_mark(docs,.20),
                                self.surviving_mark(docs,.50)))


class SpanEvidence(MixtureEvidence):
    def state_score(self, docs):
        a, b, owners, pairs = self.retained_values(docs, dedup=False)
        width = max(len(ids) for ids in docs)-3
        emission = np.zeros((len(docs),width))
        seen = [set() for _ in docs]
        seen_groups = [set() for _ in docs]
        position = np.zeros(len(docs),dtype=int)
        for i,pair,av,bv in zip(owners,pairs,a,b):
            token = pair[-1]
            group = self.label(token)
            mark = 0.
            if pair not in seen[i]:
                mark += .38*min(av,10.) + .10*min(bv,10.) - .68
            if group not in seen_groups[i]:
                mark += np.log(1.35 if token in self.greens else .65)
            seen[i].add(pair)
            seen_groups[i].add(group)
            emission[i,position[i]] = mark
            position[i] += 1

        def forward(transitions, prior):
            absent = np.full(len(docs),np.log(1-prior))
            present = np.full(len(docs),np.log(prior))
            enter, leave = transitions
            for t, values in enumerate(emission.T):
                new_absent = np.logaddexp(absent+np.log1p(-enter), present+np.log(leave))
                new_present = values+np.logaddexp(absent+np.log(enter), present+np.log1p(-leave))
                eligible = t < position
                absent = np.where(eligible,new_absent,absent)
                present = np.where(eligible,new_present,present)
            return np.logaddexp(absent,present)/np.sqrt(np.maximum(1,position))

        return np.column_stack((forward((.08,.16),.35),forward((.28,.32),.50)))

    def __call__(self, docs):
        return np.column_stack((super().__call__(docs),self.state_score(docs)))


class FrequencyEvidence(SpanEvidence):
    def __init__(self, tokenizer, keys, greens, native, calibration, representation=None):
        super().__init__(tokenizer,keys,greens,native,calibration,representation)
        fitted = calibration[:len(calibration)//3]
        self.frequencies = Counter(self.label(t) for row in fitted for t in row["ids"])
        counts, green_counts = Counter(), Counter()
        for row in fitted:
            for token in row["ids"]:
                category = self.category(self.label(token))
                counts[category] += 1
                green_counts[category] += token in greens
        self.null_probability = {k:(green_counts[k]+10)/(n+20) for k,n in counts.items()}

    @lru_cache(maxsize=32768)
    def category(self, label):
        frequency = int(np.log2(1+self.frequencies[label]))
        return label.isalpha(),min(4,len(label)//2),min(6,frequency)

    def adjusted_votes(self, docs):
        result = []
        for doc in docs:
            expected, labels = [], []
            for token in doc:
                label = self.label(token)
                labels.append(label)
                expected.append(self.null_probability.get(self.category(label),.5))
            p = np.asarray(expected)
            g = np.asarray([t in self.greens for t in doc],dtype=float)
            indices = list({label:i for i,label in enumerate(labels)}.values())
            residual = (g-p)/np.sqrt(np.maximum(.05,p*(1-p)))
            result.append([sum(residual)/np.sqrt(max(1,len(doc))),
                           sum(residual[indices])/np.sqrt(max(1,len(indices)))])
        return np.asarray(result)

    def __call__(self, docs):
        return np.column_stack((super().__call__(docs),self.adjusted_votes(docs)))


class CounterfactualEvidence(FrequencyEvidence):
    def conditional_link_votes(self, docs):
        owners, windows, targets = [], [], []
        for owner, ids in enumerate(docs):
            context = [self.key_token(token) for token in ids]
            links = list(zip(context, context[1:], context[2:], ids[3:]))
            if len(links) < 12:
                continue
            shifts = (len(links)//3, len(links)//2, 2*len(links)//3)
            seen = set()
            for i, link in enumerate(links):
                if link in seen:
                    continue
                seen.add(link)
                controls = [links[(i+shift)%len(links)][:3] for shift in shifts]
                windows.extend((link[:3], *controls))
                targets.extend([link[-1]]*4)
                owners.append(owner)
        if not owners:
            return np.zeros((len(docs),2))
        long = torch.tensor(windows)
        short = long.clone()
        short[:, :2] = 0
        token = torch.tensor(targets)
        a = self.native(short,token,self.keys[:1],"hires").numpy().reshape(-1,4)
        b = self.native(long,token,self.keys[1:],"hires").numpy().reshape(-1,4)
        count = np.bincount(owners,minlength=len(docs))

        def vote(scores):
            # Keep the target token fixed while replacing its context. Tied
            # keyed inputs contribute a zero-centered midrank.
            difference = scores[:, :1] - scores[:, 1:]
            rank = np.sign(difference).mean(1)
            return np.bincount(owners,weights=rank,minlength=len(docs))/np.sqrt(np.maximum(1,count))

        return np.column_stack((vote(a),vote(a+b)))

    def __call__(self, docs):
        return np.column_stack((super().__call__(docs),self.conditional_link_votes(docs)))


def load_context(folders):
    run = Path(folders["run"])
    settings = json.loads((run / "settings.json").read_text())
    parent = json.loads((Path(settings["source"]) / "settings.json").read_text())
    model = settings.get("model", parent["model"])
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    size = AutoConfig.from_pretrained(model, local_files_only=True).vocab_size
    calibration = read(Path(folders["calibration"]))
    native = load_reference(Path(parent["reference"]))[1]
    green = green_ids(tokenizer, size, settings["green_key"], True, "casefold", calibration)
    mapping = None
    if folders.get("normalized_keys"):
        from iterate_fragment_embedding import group_ids

        mapping = group_ids(tokenizer,size)
    if folders.get("counterfactual"):
        evidence = CounterfactualEvidence(tokenizer,settings["keys"],green,native,calibration,mapping)
    elif folders.get("frequency"):
        evidence = FrequencyEvidence(tokenizer,settings["keys"],green,native,calibration,mapping)
    elif folders.get("span"):
        evidence = SpanEvidence(tokenizer, settings["keys"], green, native, calibration,mapping)
    elif folders.get("mixture"):
        evidence = MixtureEvidence(tokenizer, settings["keys"], green, native, calibration)
    elif folders.get("advanced"):
        evidence = NormalizedEvidence(tokenizer, settings["keys"], green, native, calibration)
    else:
        evidence = Evidence(tokenizer, settings["keys"], green, native)
    return tokenizer, calibration, settings["seed"] + 320, evidence


def mechanical(clean, marked, attack, length, seed, tokenizer):
    inputs = {"clean": edited_corpus(clean, length, attack, seed, tokenizer)}
    inputs["marked"] = [
        edit(row, clean[(i+1) % len(clean)]["ids"], length, attack, tokenizer) if attack in SYNTHETIC else
        encode(tokenizer, transformed(row, clean[(i+1) % len(clean)]["ids"], length, attack, seed))
        for i, row in enumerate(marked)]
    return inputs


def natural(folders, attack):
    if "editor" in folders:
        groups = read_groups(Path(folders["editor"]) / f"{attack}.jsonl")
        return groups["clean"], groups[folders.get("marked_method","canonical_guard")]
    clean = read_groups(Path("optimization-editor-test") / f"{attack}.jsonl")["clean"]
    marked = read_groups(Path("optimization-editor-ablation") / f"{attack}.jsonl")["canonical_guard"]
    return clean, marked


def extract(folders, location):
    tokenizer, calibration, seed, evidence = load_context(folders)
    clean = read(Path(folders["clean"]))
    marked = {row["article"]: row for row in read(Path(folders["marked"]))}
    articles = [r["article"] for r in clean]
    assert set(articles).isdisjoint({r["article"] for r in calibration})
    paired = [marked[article] for article in articles]
    normal, scoring_null = calibration[:len(calibration)//3], calibration[len(calibration)//3:]
    features = {}
    for length in LENGTHS:
        reference = evidence(edited_corpus(normal, length, "crop", seed, tokenizer))
        center = reference.mean(axis=0)
        scale = reference.std(axis=0).clip(.05)
        for attack in (*ATTACKS, "copyedit", "paraphrase"):
            if attack in ATTACKS:
                inputs = mechanical(clean, paired, attack, length, seed, tokenizer)
                identities = articles
                null = edited_corpus(scoring_null, length, attack, seed, tokenizer)
            else:
                clean_edits, marked_edits = natural(folders, attack)
                identities = [a for a in articles if a in clean_edits and a in marked_edits
                              and min(len(clean_edits[a]["ids"]), len(marked_edits[a]["ids"])) >= length]
                inputs = {
                    name: [encode(tokenizer, rows[a]["ids"][:length]) for a in identities]
                    for name, rows in (("clean", clean_edits), ("marked", marked_edits))}
                edited_null = read_groups(Path("optimization-editor-cal") / f"{attack}.jsonl")["clean"]
                null = [r["ids"][:length] for r in edited_null.values() if len(r["ids"]) >= length]
            keep = [i for i in range(len(identities))
                    if min(len(inputs["clean"][i]), len(inputs["marked"][i]), length) >= max(4, length-5)]
            aligned = align_lengths(inputs, length)
            assert len(keep) == len(aligned["clean"])
            assert len(keep) >= 10
            key = f"{attack}/{length}"
            features[f"{key}:articles"] = np.asarray([identities[i] for i in keep])
            for name, docs in (*aligned.items(), ("calibration", null)):
                features[f"{key}:{name}"] = (evidence(docs) - center)/scale
        print("Extracted", length, location, flush=True)
    np.savez_compressed(location, **features)


def design(x, columns):
    return x[:, columns].clip(-8, 8)


def fit(x, y, columns, ridge):
    matrix = design(x, columns)

    def loss(weights):
        logit = matrix @ weights
        objective = np.mean(np.logaddexp(0, logit) - y*logit) + ridge*np.dot(weights, weights)/2
        gradient = matrix.T @ (expit(logit) - y)/len(y) + ridge*weights
        return objective, gradient

    result = minimize(loss, np.zeros(len(columns)), jac=True, method="L-BFGS-B",
                      bounds=[(0, None)]*len(columns))
    assert result.success, result.message
    return result.x


def fit_hard_negative_pairs(dev, train, columns, rarity, ridge):
    comparisons = []
    for key in condition_keys():
        keep = np.isin(dev[key+":articles"], train)
        clean = dev[key+":clean"][keep]
        marked = dev[key+":marked"][keep]
        harder = np.argsort(original(clean))[-max(1, round(rarity*len(clean))):]
        pairwise = design(marked, columns)[:, None] - design(clean[harder], columns)[None, :]
        comparisons.append(pairwise.reshape(-1, len(columns)))
    matrix = np.concatenate(comparisons)

    def loss(weights):
        margin = matrix @ weights
        objective = np.mean(np.logaddexp(0, -margin)) + ridge*np.dot(weights, weights)/2
        gradient = -(matrix.T @ expit(-margin))/len(margin) + ridge*weights
        return objective, gradient

    result = minimize(loss, np.zeros(len(columns)), jac=True, method="L-BFGS-B",
                      bounds=[(0, None)]*len(columns))
    assert result.success, result.message
    return result.x


def candidates(dev, train, hard_pairs=False):
    scores = {
        REFERENCE: original,
        "equal": lambda x: x[:, 0] + x[:, 1],
        "repeat_weighted": lambda x: original(np.column_stack((x[:, 0], (.55*x[:, 1]+.45*x[:, 4]),
                                                               x[:, 2], x[:, 3]))),
        "one_gap": lambda x: np.maximum(original(x), .60*x[:, 5] + x[:, 1]),
        "gap_and_repeat": lambda x: np.maximum(original(x), .60*x[:, 5] + .50*x[:, 1] + .50*x[:, 4]),
    }
    fit_x, fit_y = [], []
    for key in condition_keys():
        ids = dev[key+":articles"]
        keep = np.isin(ids, train)
        for kind in ("clean","marked"):
            fit_x.append(dev[key+":"+kind][keep])
            fit_y.append(np.full(sum(keep), float(kind == "marked")))
    specifications = {}
    designs = [(0,1,2,3), (0,1,2,3,4), (0,1,2,3,5), tuple(range(6))]
    if fit_x[0].shape[1] > 6:
        designs.extend([(0,1,2,3,6), (0,1,2,3,7), (0,1,2,3,6,7), tuple(range(8))])
        scores.update({
            "lexical_context": lambda x: np.maximum(original(x), .60*x[:, 6] + x[:, 1]),
            "localized": lambda x: np.maximum(original(x), 1.2*x[:, 7]),
            "lexical_and_local": lambda x: np.maximum.reduce([original(x), .60*x[:, 6]+x[:, 1], 1.2*x[:, 7]]),
        })
    if fit_x[0].shape[1] > 8:
        designs.extend([(0,1,2,3,8,9), tuple(range(10))])
        scores.update({
            "survival_mixture": lambda x: np.maximum(original(x), .65*x[:,8]+x[:,1]),
            "mixture_only": lambda x: .65*x[:,8]+.65*x[:,9]+x[:,1],
        })
    if fit_x[0].shape[1] > 10:
        designs.extend([(0,1,2,3,10,11),tuple(range(12))])
        scores.update({
            "spans": lambda x: np.maximum.reduce([original(x),1.4*x[:,10],1.4*x[:,11]]),
            "spans_only": lambda x: np.maximum(x[:,10],x[:,11]),
        })
    if fit_x[0].shape[1] > 12:
        designs.extend([(0,1,2,3,12,13),(0,1,2,3,10,11,12,13),tuple(range(14))])
        scores.update({
            "frequency_adjusted": lambda x: original(np.column_stack((x[:,0],x[:,12],x[:,2],x[:,3]))),
            "frequency_distinct": lambda x: original(np.column_stack((x[:,0],.65*x[:,12]+.35*x[:,13],
                                                                        x[:,2],x[:,3]))),
        })
    if fit_x[0].shape[1] > 14:
        designs.extend([(0,1,2,3,14,15),(0,1,2,3,10,11,14,15),tuple(range(16))])
        scores["counterfactual_links"] = lambda x: np.maximum(original(x), .45*x[:,14]+.55*x[:,15]+x[:,1])
    for columns in designs:
        for ridge in (.05,.25):
            name = "fit_" + "".join(map(str, columns)) + f"_{ridge}"
            weights = fit(np.concatenate(fit_x), np.concatenate(fit_y), columns, ridge)
            scores[name] = lambda x, cols=columns, w=weights: design(x, cols) @ w
            specifications[name] = {"columns": list(columns), "weights": weights.tolist(), "ridge": ridge}
    if hard_pairs and fit_x[0].shape[1] > 6:
        for columns in ((0,1,2,3,6,7), tuple(range(8))):
            for rarity in (.10,.25):
                name = "hard_"+"".join(map(str,columns))+f"_{rarity}"
                weights = fit_hard_negative_pairs(dev, train, columns, rarity, .1)
                scores[name] = lambda x, cols=columns, w=weights: design(x, cols) @ w
                specifications[name] = {"columns":list(columns), "weights":weights.tolist(), "hard_fraction":rarity}
    return scores, specifications


def condition_keys():
    return [f"{attack}/{length}" for length in LENGTHS for attack in (*ATTACKS, "copyedit", "paraphrase")]


def report(features, scores, allowed=None):
    results = {}
    for key in condition_keys():
        ids = features[key+":articles"]
        keep = np.ones(len(ids), dtype=bool) if allowed is None else np.isin(ids, allowed)
        assert keep.sum() >= 10, key
        metrics = {}
        for name, detector in scores.items():
            pos = detector(features[key+":marked"][keep])
            neg = detector(features[key+":clean"][keep])
            reference = detector(features[key+":calibration"])
            entry = roc_areas(pos, neg)
            for alpha in (.01, .05):
                entry[f"matched_tpr_{alpha}"] = float(matched_tpr(pos, neg, alpha))
                cut = np.sort(reference)[::-1][int(alpha*len(reference))]
                entry[f"fixed_tpr_{alpha}"] = float(np.mean(pos > cut))
                entry[f"fixed_fpr_{alpha}"] = float(np.mean(neg > cut))
            metrics[name] = entry
        results[key] = {"n": int(keep.sum()), "metrics": metrics}
    return results


def macro(results, name):
    groups = {attack: [results[f"{attack}/{length}"]["metrics"][name][PAUC] for length in LENGTHS]
              for attack in (*ATTACKS,"copyedit","paraphrase")}
    return {**{attack: float(np.mean(values)) for attack, values in groups.items()},
            "mechanical": float(np.mean([v for attack, v in groups.items()
                                         if attack in ATTACKS and attack != "crop"]))}


def select_development(features, hard_pairs=False):
    articles = sorted(str(v) for v in features["crop/50:articles"])
    order = sorted(articles, key=lambda value: hashlib.sha256(("fragment-dev-v1:"+value).encode()).digest())
    divide = max(60,int(.6*len(order)))
    train, validation = order[:divide], order[divide:]
    scores, specification = candidates(features, train, hard_pairs)
    rows = report(features, scores, validation)
    macros = {name: macro(rows, name) for name in scores}
    dimensions = ("mechanical", "copyedit", "paraphrase")
    origin = macros[REFERENCE]

    def rank(name):
        gains = [macros[name][a] - origin[a] for a in dimensions]
        return min(gains), np.mean(gains)

    proposed = max((n for n in scores if n != REFERENCE), key=rank)
    return proposed, rows, macros, scores, specification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("extract-dev","extract-held","develop","verify"))
    parser.add_argument("--out", type=Path, default=Path("iteration8h"))
    parser.add_argument("--advanced", action="store_true")
    parser.add_argument("--mixture", action="store_true")
    parser.add_argument("--span", action="store_true")
    parser.add_argument("--frequency", action="store_true")
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--hard-pairs", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True)
    dev_path, held_path = (args.out / name for name in ("dev-features.npz","held-features.npz"))
    if args.cohort:
        assert args.part in ("extract-dev","extract-held")
        folders = json.loads(args.cohort.read_text())
        extract(folders, dev_path if args.part=="extract-dev" else held_path)
        return
    if args.part == "extract-dev":
        extract({"run":"optimization-dev", "clean":"iteration8h/dev-source/clean.jsonl",
                 "marked":"optimization-dev/canonical_guard.jsonl", "calibration":"multi-fresh/calibration.jsonl",
                 "editor":"iteration8h/dev-edited", "advanced":args.advanced,
                 "mixture":args.mixture, "span":args.span,"frequency":args.frequency}, dev_path)
    elif args.part == "extract-held":
        extract({"run":"optimization-holdout", "clean":"optimization-holdout/clean.jsonl",
                 "marked":"optimization-holdout/canonical_guard.jsonl",
                 "calibration":"optimization-holdout/calibration.jsonl", "advanced":args.advanced,
                 "mixture":args.mixture, "span":args.span,"frequency":args.frequency}, held_path)
    else:
        with np.load(dev_path) as features:
            proposed, rows, macros, scores, spec = select_development(features, args.hard_pairs)
            if args.part == "develop":
                details = {"selected": proposed, "fitted": spec, "conditions": rows, "macros": macros}
                (args.out/"development.json").write_text(json.dumps(details, indent=2)+"\n")
                print(proposed, {k: {g: round(m[g],4) for g in ("mechanical","copyedit","paraphrase")}
                                  for k,m in macros.items()}, flush=True)
            else:
                selected = json.loads((args.out/"development.json").read_text())["selected"]
                assert proposed == selected
                with np.load(held_path) as held:
                    assert set(features["crop/50:articles"]).isdisjoint(held["crop/50:articles"])
                    report_scores = {REFERENCE:scores[REFERENCE], selected:scores[selected]}
                    rows = report(held, report_scores)
                macros = {name:macro(rows,name) for name in report_scores}
                details = {"selected":selected, "conditions":rows, "macros":macros}
                (args.out/"verification.json").write_text(json.dumps(details, indent=2)+"\n")
                print(selected, {k: {g: round(m[g],4) for g in ("mechanical","copyedit","paraphrase")}
                                 for k,m in macros.items()}, flush=True)


if __name__ == "__main__":
    main()
