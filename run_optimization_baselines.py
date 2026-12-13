"""Generate and score generation-time watermarks on the locked optimization cohort."""

import argparse
import importlib.util
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from optimize_watermark_embedding import green_ids
from run_multicondition_watermark import extra_baselines, read, score_ids
from run_textseal_crop_comparison import generate_copula, load_reference
from run_watermark_crop_experiment import GENERATED, generate, write_rows


METHODS = ('textseal2','automark','unigram','kgw','dualga','textseal','morphmark','synthid','textgrain','dualguard')


def green_generator(vocabulary, key, method):
    import torch

    @lru_cache(maxsize=8192)
    def membership(previous):
        if method == 'dualga':
            seed = (key * 35317 + previous) % (2**64 - 1)
            count = vocabulary//2
        else:
            seed = (15485863 * previous) % (2**64 - 1)
            count = int(.25 * vocabulary)
        rng = torch.Generator().manual_seed(seed)
        mask = torch.zeros(vocabulary, dtype=torch.bool)
        mask[torch.randperm(vocabulary, generator=rng)[:count]] = True
        return mask
    return membership


def greenlist_generation(model, cases, special, seed, batch_size, lookup, method):
    import torch

    dualga = None
    if method == 'dualga':
        reference = Path('DualGA-main/WatermarkAlgorithm/utils/DualGD_generator.py')
        spec = importlib.util.spec_from_file_location('dualga_reference', reference)
        dualga = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dualga)
        target = json.loads(Path('joint-dualga/metrics.json').read_text())['tuned_target']
    output = []
    for start in range(0, len(cases), batch_size):
        batch = cases[start:start+batch_size]
        rng = torch.Generator(device=model.device).manual_seed(seed+start)
        with torch.inference_mode():
            previous = torch.tensor([row['ids'] for row in batch], device=model.device)
            delta = torch.full((len(batch),), 1. if dualga else 2., device=model.device)
            cache = None
            tokens, nll, costs = [], [], []
            for _ in range(GENERATED):
                mask = torch.stack([lookup(t) for t in previous[:, -1].tolist()]).to(model.device)
                state = model(input_ids=previous, past_key_values=cache, use_cache=True)
                cache = state.past_key_values
                base = state.logits[:, -1].float()
                base[:, special] = -torch.inf
                normalizer = base.logsumexp(1)
                p = (base.masked_fill(~mask,-torch.inf).logsumexp(1)-normalizer).exp()
                log_z = torch.log1p(p*torch.expm1(delta))
                q = (p*(delta-log_z).exp()).clamp(0,1)
                previous = torch.multinomial((base+delta[:,None]*mask).softmax(1),1,generator=rng)
                tokens.append(previous)
                nll.append(normalizer - base.gather(1,previous).squeeze(1))
                costs.append((delta*q-log_z).clamp_min(0))
                if dualga:
                    delta = (delta + .1*(target-dualga.DGt(delta,p))).clamp(0,15)
        for row, ids, loss, cost in zip(batch,torch.cat(tokens,1).tolist(),torch.stack(nll).mean(0).tolist(),
                                        torch.stack(costs).mean(0).tolist()):
            output.append(dict(article=row['article'],ids=ids,base_nll=loss,tilt_kl=cost))
        print(f'{method} {min(start+batch_size,len(cases))}/{len(cases)}',flush=True)
    return output


def textgrain_generation(model, tokenizer, cases, special, seed, batch_size, key):
    import torch
    from textseal.watermarking.config import WatermarkConfig
    from textseal.watermarking.generator import build_generator

    config=WatermarkConfig(watermark_type='textgrain',secret_key=key,ngram=3,textgrain_solver='chunked32')
    generator=build_generator(model,tokenizer,config)
    output=[]
    for start in range(0,len(cases),batch_size):
        batch=cases[start:start+batch_size]
        torch.manual_seed(seed+start)
        with torch.inference_mode():
            inputs=torch.tensor([r['ids'] for r in batch],device=model.device)
            context=inputs[:,-3:]
            cache=None
            tokens,nll=[],[]
            for _ in range(GENERATED):
                state=model(input_ids=inputs,past_key_values=cache,use_cache=True)
                cache=state.past_key_values
                base=state.logits[:,-1].float()
                base[:,special]=-torch.inf
                chosen=generator.sample_next(base,context,1.,1.)
                inputs=chosen[:,None]
                context=torch.cat((context[:,1:],inputs),1)
                nll.append(base.logsumexp(1)-base.gather(1,inputs).squeeze(1))
                tokens.append(chosen)
        for row,ids,loss in zip(batch,torch.stack(tokens,1).tolist(),torch.stack(nll).mean(0).tolist()):
            output.append(dict(article=row['article'],ids=ids,base_nll=loss))
        print(f'textgrain {len(output)}/{len(cases)}',flush=True)
    return output


def baseline_scorers(methods, tokenizer, settings, vocabulary, native):
    import torch
    names = set(methods)
    keys = settings['keys']
    score = {}
    if names & {'textseal','morphmark','synthid'}:
        score.update({k:v for k,v in extra_baselines(None,tokenizer,keys[0],[],1,vectorized_scores=True)[1].items() if k in names})
    for name, local_keys in (('textseal2',keys),('automark',keys[:1])):
        if name in names:
            score[name] = lambda ids,local_keys=local_keys: score_ids(ids,local_keys,set(),native,False)[:,0]
    if 'unigram' in names:
        greens = green_ids(tokenizer,vocabulary,settings['green_key'],False)
        score['unigram'] = lambda docs: np.asarray([(sum(t in greens for t in ids)-len(ids)*.5)/np.sqrt(max(1,len(ids)*.25)) for ids in docs])
    for name, ratio, dedup in (('kgw',.25,True),('dualga',.5,True)):
        if name not in names:
            continue
        lookup=green_generator(vocabulary,keys[0],name)

        def score_context(docs,lookup=lookup,ratio=ratio,dedup=dedup):
            result=[]
            for ids in docs:
                pairs = list(zip(ids,ids[1:]))
                if dedup:
                    pairs = list(dict.fromkeys(pairs))
                hit = sum(lookup(a)[b].item() for a,b in pairs)
                result.append((hit-ratio*len(pairs))/np.sqrt(max(1,ratio*(1-ratio)*len(pairs))))
            return np.asarray(result)
        score[name] = score_context
    if 'textgrain' in names:
        from textseal.watermarking.config import WatermarkConfig
        from textseal.watermarking.detector import build_detector
        detector=build_detector(tokenizer,WatermarkConfig(watermark_type='textgrain',secret_key=keys[0],ngram=3))

        def grain(docs):
            values=detector.get_scores_by_t(docs,scoring_method='v2')
            return np.asarray([-np.log(max(1e-200,float(detector.get_pvalue(sum(v),len(v),1e-200)))) if v else 0. for v in values])
        score['textgrain'] = grain
    if 'dualguard' in names:
        from run_dualguard_adapter import DualGuard

        score['dualguard'] = DualGuard(tokenizer,vocabulary,keys[0]).score
    return score


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--methods',choices=METHODS,nargs='+',required=True)
    parser.add_argument('--batch',type=int,default=20)
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer

    torch.set_num_threads(1)
    settings=json.loads((args.run/'settings.json').read_text())
    parent=json.loads((Path(settings['source'])/'settings.json').read_text())
    model_path=settings.get('model',parent['model'])
    model=AutoModelForCausalLM.from_pretrained(model_path,dtype=torch.float16,local_files_only=True).to('cuda').eval()
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    cases=[r for r in read(args.run/'prompt_manifest.jsonl') if r['split']=='test'][:args.limit]
    vocab=model.config.vocab_size
    special=sorted(set(tokenizer.all_special_ids)|set(range(len(tokenizer),vocab)))
    seed=settings['seed']+3
    keys=settings['keys']
    mask=torch.zeros(vocab,device=model.device,dtype=torch.bool)
    mask[list(green_ids(tokenizer,vocab,settings['green_key'],False))]=True
    ops=load_reference(Path(parent['reference']))
    reference_runner,_=extra_baselines(model,tokenizer,keys[0],special,args.batch)
    args.out.mkdir(parents=True,exist_ok=True)
    for name in args.methods:
        target=args.out/f'{name}.jsonl'
        if target.exists():
            assert [r['article'] for r in read(target)]==[r['article'] for r in cases]
            continue
        print(f'Generating baseline {name}',flush=True)
        if name in ('textseal2','automark'):
            rows=generate_copula(model,cases,mask,special,args.batch,seed,keys if name=='textseal2' else keys[:1],
                                 ops,.98,0,skip_repeats=True)
        elif name=='unigram':
            rows=generate(model,cases,mask,special,'fixed',1.05,args.batch,seed)
            for r in rows:
                r['tilt_kl']=float(np.mean(r['kl']))
        elif name in ('dualga','kgw'):
            rows=greenlist_generation(model,cases,special,seed,args.batch,green_generator(vocab,keys[0],name),name)
        elif name=='textgrain':
            rows=textgrain_generation(model,tokenizer,cases,special,seed,args.batch,keys[0])
        elif name=='dualguard':
            from run_dualguard_adapter import DualGuard

            dualguard=DualGuard(tokenizer,vocab,keys[0])
            dualguard.verify_author_detector([r['ids'][:40] for r in cases[:3]])
            rows=dualguard.generate(model,cases,args.batch,seed,special)
        else:
            rows=reference_runner(name,cases,seed)
        stage=target.with_suffix('.pending')
        write_rows(stage,rows)
        stage.replace(target)


if __name__=='__main__':
    main()
