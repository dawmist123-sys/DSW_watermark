"""Batch the authors' DualGuard watermark on the paired OPT cohort."""

import importlib.util
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from run_watermark_crop_experiment import GENERATED


class DualGuard:
    def __init__(self, tokenizer, vocabulary, key, *, short_batch=512, prefix_batch=96):
        self.short_batch = short_batch
        self.prefix_batch = prefix_batch
        reference = Path('research-baselines/DualGuard').resolve()
        checkpoint = Path('research-baselines/cbert').resolve()
        if not (checkpoint/'revision.txt').is_file():
            raise FileNotFoundError(f'Unverified DualGuard embedding model at {checkpoint}')
        model_definition = importlib.util.spec_from_file_location('dualguard_author_mapping',reference/'model.py')
        module = importlib.util.module_from_spec(model_definition)
        sys.path.insert(0,str(reference))
        try:
            model_definition.loader.exec_module(module)
        finally:
            sys.path.pop(0)
        self.projection = module.TransformModel(input_dim=1024).to('cuda').eval()
        state = torch.load(reference/'model/model_cbert.pth',map_location='cpu',weights_only=True)
        self.projection.load_state_dict(state)
        self.encoder = AutoModel.from_pretrained(checkpoint,local_files_only=True).to('cuda').eval()
        self.encoder_tokenizer = AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
        self.tokenizer = tokenizer
        rng = random.Random(key)
        self.mapping = torch.tensor([rng.randrange(300) for _ in range(vocabulary)],device='cuda')
        strings = tokenizer.batch_decode([[i] for i in range(len(tokenizer))],skip_special_tokens=True)
        strings.extend(['']*(vocabulary-len(strings)))
        strings += ['']
        pool = list(dict.fromkeys(strings))
        indices = {text:i for i,text in enumerate(pool)}
        short_scores = self._encode_short(pool)
        lookup = torch.tensor([indices[text] for text in strings],device='cuda')
        self.short = short_scores[:,lookup]
        self.empty = vocabulary

    @torch.inference_mode()
    def _encode_short(self, strings):
        chunks=[]
        for start in range(0,len(strings),self.short_batch):
            inputs=self.encoder_tokenizer(strings[start:start+self.short_batch], max_length=4,truncation=True,
                                          padding='max_length',return_tensors='pt').to('cuda')
            p,n=self.projection(self.encoder(**inputs).last_hidden_state[:,0])
            logits=torch.stack((p,n))
            chunks.append(torch.tanh(1e3*(logits-logits.mean(-1,keepdim=True))))
        return torch.cat(chunks,dim=1)

    @torch.inference_mode()
    def _flag(self, rows):
        results=[]
        for start in range(0,len(rows),self.prefix_batch):
            texts=self.tokenizer.batch_decode(rows[start:start+self.prefix_batch],skip_special_tokens=True)
            inputs=self.encoder_tokenizer(texts,max_length=512,truncation=True,padding=True,
                                          return_tensors='pt').to('cuda')
            p,n=self.projection(self.encoder(**inputs).last_hidden_state[:,0])
            results.append((1-torch.nn.functional.cosine_similarity(p,n)>=1.7).long())
        return torch.cat(results)

    @torch.inference_mode()
    def generate(self, model, cases, batch_size, seed, special):
        output=[]
        for start in range(0,len(cases),batch_size):
            rows=cases[start:start+batch_size]
            rng=torch.Generator(device=model.device).manual_seed(seed+start)
            inputs=torch.tensor([r['ids'] for r in rows],device=model.device)
            continuation=torch.empty((len(rows),0),dtype=torch.long,device=model.device)
            prev=torch.full((len(rows),),self.empty,dtype=torch.long,device=model.device)
            cache=None; losses=[]
            for position in range(GENERATED):
                if position%12==0:
                    flags=self._flag(continuation.tolist())
                state=model(input_ids=inputs,past_key_values=cache,use_cache=True)
                cache=state.past_key_values
                original=state.logits[:,-1].float()
                original[:,special]=-torch.inf
                bias=self.short[flags,prev][:,self.mapping]
                probabilities=(original*(1+.1*bias)).softmax(1)
                inputs=torch.multinomial(probabilities,1,generator=rng)
                prev=inputs[:,0]
                continuation=torch.cat((continuation,inputs),1)
                losses.append(original.logsumexp(1)-original.gather(1,inputs).squeeze(1))
            for row, ids, loss in zip(rows,continuation.tolist(),torch.stack(losses).mean(0).tolist()):
                output.append(dict(article=row['article'],ids=ids,base_nll=loss))
            print(f'DualGuard {len(output)}/{len(cases)}',flush=True)
        return output

    @torch.inference_mode()
    def score(self, documents):
        prefixes={tuple(ids[:j]):None for ids in documents for j in range(12,len(ids),12)}
        if prefixes:
            prefixes=dict(zip(prefixes,self._flag(list(prefixes)).tolist()))
        records=[]
        for i,ids in enumerate(documents):
            flag=0
            for j in range(1,len(ids)):
                if j%12==0:
                    flag=prefixes[tuple(ids[:j])]
                records.append((i,flag,ids[j-1],ids[j]))
        indexes=torch.tensor(records,device='cuda')
        owner,head,prev,cur=indexes.T
        item=self.short[head,prev,self.mapping[cur]]
        counts=torch.bincount(owner,minlength=len(documents)).clamp_min(1)
        return (torch.bincount(owner,weights=item,minlength=len(documents))/counts).cpu().numpy().astype(np.float64)

    @torch.inference_mode()
    def verify_author_detector(self, documents):
        source = Path('research-baselines/DualGuard').resolve()
        sys.path.insert(0,str(source))
        try:
            import dualguard as authors
        finally:
            sys.path.pop(0)
        config = SimpleNamespace(generation_tokenizer=self.tokenizer,device='cuda',watermark_prefix=1,
                                 prefix_length=12,z_threshold=0.,arg_config=SimpleNamespace(alpha=1.7))
        reference = authors.DualGuard.__new__(authors.DualGuard)
        reference.config = config
        reference.utils = authors.DualGuardUtils.__new__(authors.DualGuardUtils)
        reference.utils.config = config
        reference.utils.transform_model = self.projection
        reference.utils.mapping = self.mapping.cpu().tolist()
        reference.utils.emb_model = authors.EmbeddingModel.__new__(authors.EmbeddingModel)
        reference.utils.emb_model.tokenizer = self.encoder_tokenizer
        reference.utils.emb_model.model = self.encoder
        reference.utils.emb_model.device = 'cuda'
        text = self.tokenizer.batch_decode(documents,skip_special_tokens=True)
        encoded = self.tokenizer(text,add_special_tokens=False).input_ids
        expected = [reference.detect_watermark(doc)['score'] for doc in text]
        np.testing.assert_allclose(self.score(encoded),expected,atol=5e-5,rtol=5e-5)
