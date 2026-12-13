"""Check the selected embedding variants under a blind model editor."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_watermark_attacks import align_lengths, encode, matched_tpr
from evaluate_watermark_optimization import ATTACKS, channel_scores, edited_corpus
from optimize_watermark_embedding import green_ids
from run_multicondition_watermark import LENGTHS, LEVELS, read, roc_areas
from run_textseal_crop_comparison import load_reference


def read_groups(path):
    groups = {}
    for row in read(path):
        method = groups.setdefault(row['method'], {})
        assert row['article'] not in method
        method[row['article']] = row
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--edits', type=Path, required=True)
    parser.add_argument('--editor-calibration', type=Path)
    parser.add_argument('--extra-edits', type=Path, action='append', default=[])
    parser.add_argument('--attacks', nargs='+', choices=('copyedit','paraphrase'), default=('copyedit','paraphrase'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    import torch
    from transformers import AutoConfig, AutoTokenizer

    torch.set_num_threads(1)
    points = args.attacks
    sets = {name: read_groups(args.edits / f'{name}.jsonl') for name in points}
    for location in args.extra_edits:
        for name in points:
            extra = read_groups(location / f'{name}.jsonl')
            for method, group in extra.items():
                if method in sets[name]:
                    raise ValueError(f'Duplicate edited method {method}')
                if list(group) != list(sets[name]['clean']):
                    raise ValueError(f'Article pairing for {method} is inconsistent')
                sets[name][method] = group
    editor_cals = {name: list(read_groups(args.editor_calibration / f'{name}.jsonl')['clean'].values()) for name in points
                   } if args.editor_calibration else {}
    settings = json.loads((args.run/'settings.json').read_text())
    parent = json.loads((Path(settings['source'])/'settings.json').read_text())
    model = settings.get('model', parent['model'])
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    vocabulary = AutoConfig.from_pretrained(model, local_files_only=True).vocab_size
    native = load_reference(Path(parent['reference']))[1]
    keys, seed = settings['keys'], settings['seed'] + 320
    clean_cal = read(args.run/'calibration.jsonl')
    greens = {flag:green_ids(tokenizer,vocabulary,settings['green_key'],flag,settings.get('lexicon_style','casefold'),clean_cal)
              for flag in (False, True)}
    names = [name for name in sets[points[0]] if name != 'clean']
    canonical = {name: settings['options'][name][2] for name in names if name in settings['options']}
    external = {}
    external_names = set(names)-set(canonical)
    if external_names:
        from run_optimization_baselines import baseline_scorers

        external = baseline_scorers(external_names,tokenizer,settings,vocabulary,native)
    report = {attack: {} for attack in points}

    for length in LENGTHS:
        baseline = edited_corpus(clean_cal,length,'crop',seed,tokenizer)
        split = len(baseline)//3
        standards = {flag: channel_scores(baseline[:split],True,greens[flag],keys,native) for flag in set(canonical.values())}
        threshold_pool = {attack: edited_corpus(clean_cal,length,attack,seed,tokenizer)[split:] for attack in ATTACKS}
        for attack, rows in editor_cals.items():
            threshold_pool[attack] = [r['ids'][:length] for r in rows if len(r['ids'])>=length]
        null = {name: {flag: channel_scores([ids for ids in docs if len(ids)>=4],True,greens[flag],keys,native,standard)
                       for flag,standard in standards.items()} for name,docs in threshold_pool.items()}
        for attack in points:
            by_method = sets[attack]
            articles = [a for a in by_method['clean'] if all(len(group[a]['ids'])>=length for group in by_method.values())]
            if len(articles)<20:
                continue
            docs = align_lengths({name:[encode(tokenizer, group[a]['ids'][:length]) for a in articles]
                                  for name,group in by_method.items()},length)
            size=len(docs['clean'])
            rng=np.random.default_rng(349922)
            boots=rng.integers(0,size,(1600,size))
            metrics, deltas = {}, {}
            for name in names:
                if name in external:
                    scorer = external[name]
                    pos, neg = scorer(docs[name]), scorer(docs['clean'])
                    null_scores = {key:scorer([ids for ids in pool if len(ids)>=4]) for key,pool in threshold_pool.items()}
                else:
                    flag=canonical[name]
                    stat='native' if name in ('short_context','guard_short_context') else 'mixed_robust'
                    pos=channel_scores(docs[name],True,greens[flag],keys,native,standards[flag])[stat]
                    neg=channel_scores(docs['clean'],True,greens[flag],keys,native,standards[flag])[stat]
                    null_scores = {key:scores[flag][stat] for key,scores in null.items()}
                metrics[name]=roc_areas(pos,neg)
                deltas[name]={}
                for alpha in LEVELS:
                    allowed = {key:np.sort(scores)[::-1][int(alpha*len(scores))] for key,scores in null_scores.items()}
                    old=allowed['crop']; envelope=max(allowed.values())
                    metrics[name][str(alpha)]={'matched_tpr':float(matched_tpr(pos,neg,alpha)),
                        'frozen_tpr':float((pos>old).mean()),'frozen_fpr':float((neg>old).mean()),
                        'envelope_tpr':float((pos>envelope).mean()),'envelope_fpr':float((neg>envelope).mean())}
                    deltas[name][alpha]=matched_tpr(pos[boots],neg[boots],alpha)
            for name,values in metrics.items():
                for alpha in LEVELS:
                    if name!='fixed_mixed':
                        values[str(alpha)]['minus_fixed_ci95']=np.quantile(
                            deltas[name][alpha]-deltas['fixed_mixed'][alpha],[.025,.975]).tolist()
            report[attack][str(length)]={'articles':size,'methods':metrics}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps({'editor_calibration_sizes':{name:len(v) for name,v in editor_cals.items()},
                                    'conditions':report},indent=2)+'\n')


if __name__=='__main__':
    main()
