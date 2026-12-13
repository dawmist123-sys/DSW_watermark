"""Screen repetition control, position-wise signal allocation and normalized lexical keys."""

import argparse
import hashlib
import json
import math
import random
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from fragment_position_evidence import PERIOD, POSITION_KEY_DOMAIN, position_context
from run_multicondition_watermark import read, recent_anchor
from run_textseal_crop_comparison import load_reference
from run_watermark_crop_experiment import GENERATED, PROMPT, generate, read_articles, write_rows


OPTIONS = {
    'guard_only': (1.6, False, False),
    'adaptive_guard': (1.6, True, False),
    'canonical_guard': (1.6, False, True),
    'combined': (1.6, True, True),
    'adaptive_only': (0.0, True, False),
    'canonical_only': (0.0, False, True),
    'fixed_mixed': (0.0, False, False),
    'short_context': (0.0, False, False),
    'guard_short_context': (1.6, False, False),
    'canonical_boost': (1.6, False, True),
    'adaptive_boost': (1.6, True, True),
}


def green_ids(tokenizer, vocabulary, green_key, canonical, style='casefold', calibration=()):
    if not canonical:
        return set(sorted(range(vocabulary), key=lambda i: hashlib.sha256(
            f'{green_key}:{i}'.encode()).digest())[:vocabulary // 2])
    if style in ('stem','wordnet'):
        from nltk.stem.snowball import EnglishStemmer

        stemmer = EnglishStemmer()
    if style=='wordnet':
        from nltk.corpus import wordnet

        wordnet.ensure_loaded()
    groups = defaultdict(list)
    normalized_labels = {}
    for i in range(len(tokenizer)):
        piece = tokenizer.decode([i], clean_up_tokenization_spaces=False)
        normalized = unicodedata.normalize('NFKC', piece).strip().casefold()
        label = normalized if normalized and '\ufffd' not in normalized else f'#{i}'
        if normalized.isascii() and normalized.isalpha() and len(normalized)>=4 and style in ('stem','wordnet'):
            if normalized not in normalized_labels:
                semantic = wordnet.synsets(normalized) if style=='wordnet' else []
                if semantic and len(semantic[0].lemmas())>=2:
                    root = f'synset:{semantic[0].name()}'
                else:
                    root = f'stem:{stemmer.stem(normalized)}'
                normalized_labels[normalized] = root
            label = normalized_labels[normalized]
        groups[label].append(i)
    if style!='balanced':
        return {i for label, ids in groups.items()
                if hashlib.sha256(f'{green_key}:lexical:{label}'.encode()).digest()[0]<128 for i in ids}
    if not calibration:
        raise ValueError('Frequency balancing requires independently generated null calibration rows.')
    token_freq = Counter(token for row in calibration[:len(calibration)//3] for token in row['ids'])
    masses = {label:sum(token_freq[i] for i in ids) for label,ids in groups.items()}
    sorted_labels = sorted(groups,key=lambda label:(-masses[label],label))
    pairs=list(zip(sorted_labels[::2],sorted_labels[1::2]))
    target = sum(masses.values())/2
    selected_groups=[]
    best_error=float('inf')
    for seed in range(8):
        draw=random.Random(f'{green_key}:balanced:{seed}')
        chosen=[pair[draw.randrange(2)] for pair in pairs]
        if len(sorted_labels)%2 and draw.randrange(2):
            chosen.append(sorted_labels[-1])
        error=abs(sum(masses[label] for label in chosen)-target)
        if error<best_error:
            best_error=error
            selected_groups=chosen
    return {i for label in selected_groups for i in groups[label]}


def generate_variant(model, cases, green, special, keys, race, parameters, batch_size, seed, fixed_bias=.92,
                     redistribute_green=None, context_weight=None, context_ids=None, group_target=False,
                     rho=.98, short_power=.5, anchors=None, anchor_lookback=5, group_windows="both",
                     canonical_repeat=None, canonical_repeat_penalty=0., fresh_windows=False, morph_strength=0.,
                     position_power=0., entropy_floor=0., alias_mix=0., short_reuse=0.):
    import torch
    from textseal.watermarking.core import keyed_uniform

    penalty, adaptive, _ = parameters
    result = []
    epsilon, budget = 1e-7, .067*(fixed_bias/.92)**2
    candidates = torch.arange(len(green), device=model.device)
    for start in range(0, len(cases), batch_size):
        batch = cases[start:start + batch_size]
        torch.manual_seed(seed + start)
        with torch.inference_mode():
            tokens = torch.tensor([row['ids'] for row in batch], device=model.device)
            context = tokens[:, -3:]
            history = tokens[:, -anchor_lookback:] if anchors is not None else None
            cache = None
            histories = [defaultdict(set) for _ in batch]
            canonical_histories = [defaultdict(set) for _ in batch] if canonical_repeat else None
            seen_context = [set() for _ in batch]
            seen_short = [set() for _ in batch] if fresh_windows else None
            short_counts = [Counter() for _ in batch]
            emitted = [Counter() for _ in batch] if redistribute_green is not None else None
            selected, losses, costs, green_costs = [], [], [], []
            remaining = torch.zeros(len(batch), device=model.device)
            initial_phase = None
            if position_power:
                phase_rng = torch.Generator(device=model.device).manual_seed(seed+start+4099)
                initial_phase = torch.randint(PERIOD,(len(batch),),generator=phase_rng,device=model.device)
            for step in range(GENERATED):
                state = model(input_ids=tokens, past_key_values=cache, use_cache=True)
                cache = state.past_key_values
                base = state.logits[:, -1].float()
                base[:, special] = -torch.inf
                log_z = base.logsumexp(1)
                p = (base[:, green].logsumexp(1) - log_z).exp()
                context_rows = list(map(tuple, context.tolist()))
                short_frequencies = torch.tensor([counts[ctx[-1]] for counts, ctx in zip(short_counts, context_rows)],
                                                 device=model.device, dtype=torch.float32)
                if adaptive:
                    gain = (4 * p * (1 - p)).clamp_min(0).sqrt()
                    delta = ((.61 + .43 * gain)*(fixed_bias/.92) + .10*remaining.clamp(-2,2)).clamp(.35,1.6)
                    short_weight = (.74 / (1 + .16 * short_frequencies).sqrt()).clamp(.43, .74)
                else:
                    delta = torch.full_like(p, fixed_bias)
                    short_weight = torch.full_like(p, math.sqrt(short_power))
                if morph_strength:
                    stable = p.clamp(1e-6,1-1e-6)
                    morph = torch.where(stable>=.15,torch.expm1(morph_strength*stable),0.).clamp_max(.75)
                    adjusted = (stable+morph*(1-stable)).clamp_max(1-1e-6)
                    delta = torch.logit(adjusted)-torch.logit(stable)
                if entropy_floor:
                    log_prob = base-log_z[:,None]
                    entropy = -torch.nan_to_num(log_prob.exp()*log_prob,nan=0.).sum(1)
                    delta = delta*(entropy>=entropy_floor)
                if context_weight is not None:
                    short_weight = context_weight(context)
                log_q = torch.log1p(p * torch.expm1(delta))
                q = (p * (delta - log_q).exp()).clamp(0, 1)
                green_kl = (q * delta - log_q).clamp_min(0)
                remaining += budget - green_kl
                altered = base.clone()
                altered[:, green] += delta[:, None]
                if penalty:
                    indexes = [(i, v) for i, (history, ctx) in enumerate(zip(histories, context_rows))
                               for v in history.get(ctx[-2:], ())]
                    if indexes:
                        i, v = zip(*indexes)
                        altered[list(i), list(v)] -= penalty
                if canonical_histories is not None:
                    membership, aliases = canonical_repeat
                    canonical_prefixes = [(membership[ctx[-2]], membership[ctx[-1]]) for ctx in context_rows]
                    novel_aliases = []
                    for i, (past, prefix, exact, ctx) in enumerate(zip(canonical_histories, canonical_prefixes,
                                                                       histories, context_rows)):
                        already_penalized = exact.get(ctx[-2:], ()) if penalty else ()
                        for group in past.get(prefix, ()):
                            novel_aliases.extend((i, token) for token in aliases[group]
                                                 if token not in already_penalized)
                    if novel_aliases:
                        i, v = zip(*novel_aliases)
                        altered[list(i), list(v)] -= canonical_repeat_penalty
                if redistribute_green is not None:
                    altered = redistribute_green(base, altered, green, delta, emitted)
                key_context = context if context_ids is None or group_windows=="short" else context_ids[context]
                key_rows = (context_rows if context_ids is None or group_windows=="short"
                            else list(map(tuple, key_context.tolist())))
                short = key_context.clone()
                short[:, :2] = 0
                if group_windows!="both":
                    short[:, 2] = context_ids[context[:, 2]] if group_windows=="short" else context[:, 2]
                    key_rows = [(*window,t) for window,t in zip(key_rows,short[:, 2].tolist())]
                if anchors is not None:
                    anchor = context_ids[torch.tensor([recent_anchor(row,anchors) for row in history.tolist()],
                                                       device=model.device)]
                    short[:, 2] = anchor
                    key_rows = [(*window,t) for window,t in zip(key_rows,anchor.tolist())]
                vocab = candidates.expand(len(batch), -1)
                a = torch.special.ndtri(keyed_uniform(short, vocab, keys[0], 'hires').clamp(epsilon, 1-epsilon))
                b = torch.special.ndtri(keyed_uniform(key_context, vocab, keys[1], 'hires').clamp(epsilon, 1-epsilon))
                if alias_mix:
                    short_raw = context.clone()
                    short_raw[:, :2] = 0
                    raw_a = torch.special.ndtri(keyed_uniform(short_raw,vocab,keys[0],'hires').clamp(epsilon,1-epsilon))
                    raw_b = torch.special.ndtri(keyed_uniform(context,vocab,keys[1],'hires').clamp(epsilon,1-epsilon))
                    original_weight, canonical_weight = math.sqrt(1-alias_mix),math.sqrt(alias_mix)
                    a = torch.where((short==short_raw).all(1)[:,None],a,canonical_weight*a+original_weight*raw_a)
                    b = torch.where((key_context==context).all(1)[:,None],b,canonical_weight*b+original_weight*raw_b)
                    key_rows = [(*raw,*mapped) for raw,mapped in zip(context_rows,key_rows)]
                long_weight = (1-short_weight.square()).sqrt()
                if fresh_windows:
                    short_values = short[:, 2].tolist()
                    short_fresh = torch.as_tensor([w not in seen for w,seen in zip(short_values,seen_short)],device=model.device)
                    long_fresh = torch.as_tensor([w not in seen for w,seen in zip(key_rows,seen_context)],device=model.device)
                    reuse = torch.where(long_fresh,short_reuse,0.)
                    short_weight *= torch.where(short_fresh,1.,reuse)
                    long_weight *= long_fresh
                    norm = torch.hypot(short_weight,long_weight).clamp_min(epsilon)
                    short_weight /= norm
                    long_weight /= norm
                    noise = torch.where(short_fresh|long_fresh, math.sqrt(1-rho*rho), 1.)[:, None]
                else:
                    noise = math.sqrt(1-rho*rho)
                repeated = ([] if fresh_windows else
                            [i for i,(seen,ctx) in enumerate(zip(seen_context,key_rows)) if ctx in seen])
                z = rho * (short_weight[:, None] * a + long_weight[:, None] * b)
                if initial_phase is not None:
                    phase = position_context((initial_phase+step)%PERIOD)
                    u = keyed_uniform(phase,vocab,keys[0]^POSITION_KEY_DOMAIN,'hires')
                    c = torch.special.ndtri(u.clamp(epsilon,1-epsilon))
                    z = math.sqrt(1-position_power)*z + rho*math.sqrt(position_power)*c
                gaussian = torch.randn_like(a)
                z += noise * gaussian
                if initial_phase is not None and repeated:
                    z[repeated] = (rho*math.sqrt(position_power)*c[repeated]
                                   +math.sqrt(1-rho*rho*position_power)*gaussian[repeated])
                law = altered.softmax(1)
                clocks = -torch.special.ndtr(z).clamp(epsilon, 1-epsilon).log()
                if group_target:
                    groups = context_ids.expand_as(law)
                    mass = torch.zeros_like(law).scatter_add_(1, groups, law)
                    chosen_group = race(clocks, mass)
                    within = law * (groups == chosen_group[:, None])
                    index = torch.multinomial(within, 1)[:, 0]
                else:
                    index = race(clocks, law)
                if repeated and initial_phase is None:
                    index[repeated] = torch.multinomial(law[repeated], 1)[:, 0]
                for i, (ctx, idx) in enumerate(zip(context_rows, index.tolist())):
                    histories[i][ctx[-2:]].add(idx)
                    if canonical_histories is not None:
                        canonical_histories[i][canonical_prefixes[i]].add(membership[idx])
                    seen_context[i].add(key_rows[i])
                    if fresh_windows:
                        seen_short[i].add(short_values[i])
                    short_counts[i][ctx[-1]] += 1
                    if emitted is not None:
                        emitted[i][idx] += 1
                difference = (altered - base).nan_to_num()
                total_kl = (law * difference).sum(1) - (altered.logsumexp(1) - log_z)
                costs.append(total_kl.clamp_min(0))
                green_costs.append(green_kl)
                losses.append(log_z - base.gather(1, index[:, None])[:, 0])
                selected.append(index)
                tokens = index[:, None]
                context = torch.cat((context[:, 1:], tokens), dim=1)
                if history is not None:
                    history = torch.cat((history[:, 1:],tokens),dim=1)
            for row, ids, nll, cost, green_cost in zip(batch, torch.stack(selected, dim=1).tolist(),
                    torch.stack(losses).mean(0).tolist(), torch.stack(costs).mean(0).tolist(), torch.stack(green_costs).mean(0).tolist()):
                result.append(dict(article=row['article'], ids=ids, base_nll=nll, tilt_kl=cost, green_kl=green_cost))
        print(f'{min(start+batch_size,len(cases))}/{len(cases)}', flush=True)
    return result


def original_mixed_clocks(context, candidates, keys, rho, prf, eps):
    import torch
    from textseal.watermarking.core import keyed_uniform

    short = context.clone()
    short[:, :2] = 0
    a = torch.special.ndtri(keyed_uniform(short, candidates, keys[0], prf).clamp(eps, 1-eps))
    b = torch.special.ndtri(keyed_uniform(context, candidates, keys[1], prf).clamp(eps, 1-eps))
    z = rho * (a + b) / math.sqrt(2) + math.sqrt(1-rho*rho) * torch.randn_like(a)
    return -torch.special.ndtr(z).clamp(eps, 1-eps).log()


def read_news(source, count, tokenizer, seed, excluded=()):
    import pyarrow.parquet as parquet

    table = parquet.read_table(source,columns=['article','id']).to_pylist()
    random.Random(seed).shuffle(table)
    rows = []
    prefixes = {tuple(row["ids"][:PROMPT]) for row in excluded if "ids" in row}
    articles = {row["article"] for row in excluded}
    for start in range(0,len(table),160):
        chunk = table[start:start+160]
        ids = tokenizer([row['article'] for row in chunk],add_special_tokens=False,
                        max_length=PROMPT+GENERATED,truncation=True).input_ids
        for row,tokens in zip(chunk,ids):
            prefix = tuple(tokens[:PROMPT])
            if len(tokens) == PROMPT+GENERATED and prefix not in prefixes and row["id"] not in articles:
                prefixes.add(prefix)
                rows.append({'article':row['id'],'ids':list(prefix)})
                if len(rows)==count:
                    return rows
    raise ValueError(f'Found only {len(rows)} eligible news articles.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=Path('multi-fresh'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--names', nargs='+', choices=OPTIONS, required=True)
    parser.add_argument('--count', type=int, default=100)
    parser.add_argument('--batch', type=int, default=20)
    parser.add_argument('--fresh', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--calibration', type=int, default=520)
    parser.add_argument('--model')
    parser.add_argument('--seed', type=int, default=267105)
    parser.add_argument('--exclude', type=Path, action='append', default=[])
    parser.add_argument('--news', type=Path)
    parser.add_argument('--lexicon-style', choices=('casefold','balanced','stem','wordnet'), default='casefold')
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    original = json.loads((args.base/'settings.json').read_text())
    prior = json.loads((Path(original['source'])/'settings.json').read_text())
    resume_settings = json.loads((args.out/'settings.json').read_text()) if args.resume else {}
    model_path = args.model or resume_settings.get('model', prior['model'])
    if args.resume and model_path != resume_settings.get('model', prior['model']):
        raise ValueError('Resume requires the original generation model.')
    if args.resume and args.lexicon_style != resume_settings.get('lexicon_style','casefold'):
        raise ValueError('Resume requires the original lexicon style.')
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float16, local_files_only=True).to('cuda').eval()
    _, native, race = load_reference(Path(prior['reference']))
    vocabulary = model.config.vocab_size
    args.out.mkdir(parents=True, exist_ok=True)
    seed = original['seed']
    keys, green_key = original['keys'], original['green_key']
    if args.resume:
        saved = resume_settings
        if not args.fresh or not saved['fresh'] or saved['base'] != str(args.base):
            raise ValueError('Resume requires the original fresh-run base and output directory.')
        seed, keys, green_key = saved['seed'], saved['keys'], saved['green_key']
        manifest = read(args.out/'prompt_manifest.jsonl')
        cases = [r for r in manifest if r['split']=='test']
        calibration = [r for r in manifest if r['split']=='calibration']
    elif args.fresh:
        seed = args.seed
        keys, green_key = [seed+383007, seed+395352], f'multi-{seed}'
        excluded = []
        for location in ('pilot','replication','evidence-screen','textseal-screen','edit-screen','stress-screen',
                         'joint-feedback','multi-smoke',args.base,*args.exclude):
            path = Path(location)/'prompt_manifest.jsonl'
            if path.exists():
                excluded.extend(read(path))
        count = args.calibration+args.count
        pool = (read_news(args.news,count,tokenizer,seed,excluded) if args.news else
                read_articles(Path(prior['source']),count,tokenizer,seed,excluded))
        calibration, cases = pool[:args.calibration], pool[args.calibration:]
        manifest = [dict(split=split, **row) for split, batch in (('calibration',calibration),('test',cases)) for row in batch]
    else:
        pool = [r for r in read(args.base/'prompt_manifest.jsonl') if r['split']=='test']
        selected = sorted(random.Random(38203).sample(range(len(pool)), args.count))
        cases = [pool[i] for i in selected]
        manifest = cases
    if not args.resume:
        write_rows(args.out/'prompt_manifest.jsonl', manifest)
    options = dict(saved['options']) if args.resume else {}
    settings = dict(base=str(args.base), source=original['source'], model=model_path, seed=seed, keys=keys,
                    green_key=green_key, fresh=args.fresh, options=options, clean_test_seed=seed+3,
                    lexicon_style=args.lexicon_style, corpus=str(args.news) if args.news else
                    resume_settings.get('corpus',prior['source']))
    special = sorted(set(tokenizer.all_special_ids) | set(range(len(tokenizer), vocabulary)))
    masks = {False:torch.zeros(vocabulary,device=model.device,dtype=torch.bool)}
    masks[False][list(green_ids(tokenizer,vocabulary,green_key,False))] = True
    if args.fresh:
        for name, rows in (('calibration', calibration), ('clean', cases)):
            sampling_seed = seed+2 if name=='calibration' else seed+3
            current = name=='calibration' or (args.resume and saved.get('clean_test_seed')==sampling_seed)
            if args.resume and current and (args.out/f'{name}.jsonl').is_file():
                continue
            print(name, flush=True)
            write_rows(args.out/f'{name}.jsonl', generate(model, rows, masks[False], special, 'clean', 0, args.batch, sampling_seed))
    if any(OPTIONS[name][2] for name in args.names):
        fit_rows = []
        if args.lexicon_style=='balanced':
            fit_rows = read((args.out if args.fresh else args.base)/'calibration.jsonl')
        masks[True]=torch.zeros(vocabulary,device=model.device,dtype=torch.bool)
        masks[True][list(green_ids(tokenizer,vocabulary,green_key,True,args.lexicon_style,fit_rows))]=True
    for name in args.names:
        if args.resume and name in options and (args.out/f'{name}.jsonl').is_file():
            continue
        print(name, flush=True)
        parameters = OPTIONS[name]
        if name in ('fixed_mixed', 'short_context'):
            from run_textseal_crop_comparison import generate_copula

            rows = generate_copula(model, cases, masks[False], special, args.batch, seed+3, keys,
                                   (original_mixed_clocks, native, race), .98,
                                   .92 if name == 'fixed_mixed' else 0, skip_repeats=True)
        else:
            bias = {'guard_short_context':0.,'canonical_boost':1.22,'adaptive_boost':1.22}.get(name,.92)
            rows = generate_variant(model,cases,masks[parameters[2]],special,keys,race,parameters,args.batch,seed+3,
                                    fixed_bias=bias)
        write_rows(args.out/f'{name}.jsonl',rows)
        options[name] = parameters
        (args.out/'settings.json').write_text(json.dumps(settings,indent=2)+'\n')


if __name__ == '__main__':
    main()
