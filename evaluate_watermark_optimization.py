"""Evaluate an optimization batch along the original attack and quality axes."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_watermark_attacks import SYNTHETIC, align_lengths, edit, encode, matched_tpr
from evaluate_watermark_text_quality import lexical_metrics
from optimize_watermark_embedding import green_ids
from run_multicondition_watermark import LENGTHS, LEVELS, SCENARIOS, detector_scores, read, roc_areas, score_ids, transformed
from run_textseal_crop_comparison import load_reference


ATTACKS = (*SCENARIOS, *SYNTHETIC)


def edited_corpus(rows, length, attack, seed, tokenizer):
    documents = []
    for i, row in enumerate(rows):
        noise = rows[(i+1) % len(rows)]['ids']
        documents.append(edit(row, noise, length, attack, tokenizer) if attack in SYNTHETIC else
                         encode(tokenizer, transformed(row, noise, length, attack, seed)))
    return documents


def channel_scores(documents, mixed, greens, keys, native, standard=None):
    features = score_ids(documents, keys, greens, native, mixed)
    return features if standard is None else detector_scores(features, standard)


def report_quality(rows, tokenizer):
    decoded = tokenizer.batch_decode([row['ids'] for row in rows], skip_special_tokens=True)
    items = [lexical_metrics(text, row['ids']) for text, row in zip(decoded, rows)]
    metrics = {name: float(np.mean([row[name] for row in items])) for name in items[0]}
    metrics['opt_perplexity'] = float(np.exp(np.mean([r['base_nll'] for r in rows])))
    if 'tilt_kl' in rows[0]:
        metrics['logit_kl'] = float(np.mean([r['tilt_kl'] for r in rows]))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--baselines', type=Path)
    args = parser.parse_args()

    import torch
    from transformers import AutoConfig, AutoTokenizer

    torch.set_num_threads(1)
    settings = json.loads((args.run/'settings.json').read_text())
    base = Path(settings['base'])
    prior = json.loads((Path(settings['source'])/'settings.json').read_text())
    model_path = settings.get('model',prior['model'])
    tokenizer = AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    vocabulary = AutoConfig.from_pretrained(model_path,local_files_only=True).vocab_size
    native = load_reference(Path(prior['reference']))[1]
    keys, seed = settings['keys'], settings['seed']+320
    manifest = [r['article'] for r in read(args.run/'prompt_manifest.jsonl') if r['split']=='test']
    sources = {name: read(args.run/f'{name}.jsonl') for name in settings['options']}
    specs = {name: (name, 'mixed_robust', True, config[2]) for name, config in settings['options'].items()}
    for name in ('short_context','guard_short_context'):
        if name in specs:
            specs[name] = (name, 'native', True, False)
    if settings['fresh']:
        clean = read(args.run/'clean.jsonl')
        calibration = read(args.run/'calibration.jsonl')
    else:
        reference = {'fixed_mixed': 'mixed_hybrid', 'short_context': 'textseal2_short_context', 'fixed_hybrid': 'fixed_hybrid'}
        for name, origin in reference.items():
            lookup = {row['article']: row for row in read(base/f'{origin}.jsonl')}
            sources[name] = [lookup[article] for article in manifest]
        specs.update(fixed_mixed=('fixed_mixed','mixed_robust',True,False),
                     short_context=('short_context','native',True,False), fixed_hybrid=('fixed_hybrid','equal_joint',False,False))
        clean_lookup = {r['article']:r for r in read(base/'clean.jsonl')}
        clean = [clean_lookup[a] for a in manifest]
        calibration = read(base/'calibration.jsonl')
    assert all([r['article'] for r in rows] == manifest for rows in [clean,*sources.values()])
    external = {}
    if args.baselines:
        from run_optimization_baselines import baseline_scorers

        paths = sorted(p for p in args.baselines.glob('*.jsonl') if p.stem != 'prompt_manifest')
        for path in paths:
            rows = read(path)
            assert [r['article'] for r in rows] == manifest
            sources[path.stem] = rows
        external = baseline_scorers([p.stem for p in paths],tokenizer,settings,vocabulary,native)
    greens = {flag:green_ids(tokenizer,vocabulary,settings['green_key'],flag,settings.get('lexicon_style','casefold'),calibration)
              for flag in (False,True)}
    needed = {(mixed, vocab) for _,_,mixed,vocab in specs.values()}
    reports = {}
    for length in LENGTHS:
        baseline = edited_corpus(calibration,length,'crop',seed,tokenizer)
        split = len(baseline)//3
        normalizers = {pair:channel_scores(baseline[:split],pair[0],greens[pair[1]],keys,native) for pair in needed}
        editor_nulls = {}
        external_nulls = {}
        for attack in ATTACKS:
            revised = edited_corpus(calibration,length,attack,seed,tokenizer)[split:]
            revised = [ids for ids in revised if len(ids)>=4]
            editor_nulls[attack] = {pair:channel_scores(revised,pair[0],greens[pair[1]],keys,native,normalizers[pair])
                                    for pair in needed}
            external_nulls[attack] = {name:score(revised) for name,score in external.items()}
        for attack in ATTACKS:
            negatives = edited_corpus(clean,length,attack,seed,tokenizer)
            raw = {'clean':negatives}
            for name, rows in sources.items():
                docs = []
                for i, row in enumerate(rows):
                    noise = clean[(i+1)%len(clean)]['ids']
                    docs.append(edit(row,noise,length,attack,tokenizer) if attack in SYNTHETIC else
                                encode(tokenizer,transformed(row,noise,length,attack,seed)))
                raw[name] = docs
            aligned = align_lengths(raw,length)
            example = {'articles':len(aligned['clean']),'methods':{}}
            control = {pair:channel_scores(aligned['clean'],pair[0],greens[pair[1]],keys,native,normalizers[pair])
                       for pair in needed}
            for name,(source,statistic,mixed,canonical) in specs.items():
                pair = (mixed,canonical)
                pos = channel_scores(aligned[source],mixed,greens[canonical],keys,native,normalizers[pair])[statistic]
                neg = control[pair][statistic]
                metrics = roc_areas(pos,neg)
                for level in LEVELS:
                    thresholds = {key: np.sort(null[pair][statistic])[::-1][int(level*len(null[pair][statistic]))]
                                  for key,null in editor_nulls.items()}
                    cut = thresholds['crop']
                    envelope = max(thresholds.values())
                    metrics[str(level)] = {'matched_tpr':float(matched_tpr(pos,neg,level)),
                                           'crop_fpr':float((neg>cut).mean()),'crop_tpr':float((pos>cut).mean()),
                                           'envelope_fpr':float((neg>envelope).mean()),'envelope_tpr':float((pos>envelope).mean())}
                example['methods'][name] = metrics
            for name, scorer in external.items():
                pos, neg = scorer(aligned[name]), scorer(aligned['clean'])
                metrics = roc_areas(pos,neg)
                for level in LEVELS:
                    cuts = {case: np.sort(null[name])[::-1][int(level*len(null[name]))] for case,null in external_nulls.items()}
                    cut, envelope = cuts['crop'], max(cuts.values())
                    metrics[str(level)] = {'matched_tpr':float(matched_tpr(pos,neg,level)),
                                           'crop_fpr':float((neg>cut).mean()),'crop_tpr':float((pos>cut).mean()),
                                           'envelope_fpr':float((neg>envelope).mean()),'envelope_tpr':float((pos>envelope).mean())}
                example['methods'][name] = metrics
            reports.setdefault(attack,{})[str(length)] = example
        print(f'Completed all mechanical cases at {length} tokens',flush=True)
    scores = [case['methods'] for matrix in reports.values() for case in matrix.values()]
    summary = {}
    for name in sources:
        summary[name] = {'quality': report_quality(sources[name],tokenizer)}
        summary[name]['low_fpr_area'] = float(np.mean([block[name]['mean_roc_tpr_fpr_0_to_5pct'] for block in scores]))
        for level in map(str,LEVELS):
            records = [block[name][level] for block in scores]
            summary[name][level] = {metric: float(np.mean([r[metric] for r in records])) for metric in records[0]}
            for metric in ('matched_tpr','envelope_tpr','crop_tpr'):
                summary[name][level][f'worst_{metric}'] = float(min(r[metric] for r in records))
            for metric in ('envelope_fpr','crop_fpr'):
                summary[name][level][f'max_{metric}'] = float(max(r[metric] for r in records))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(dict(settings=settings,summary=summary,conditions=reports),indent=2)+'\n')


if __name__=='__main__':
    main()
