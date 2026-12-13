"""A position-keyed evidence stream with approximate edit alignment."""

import numpy as np
import torch


PERIOD = 256
POSITION_KEY_DOMAIN = 0x4F67C2AC


def position_context(phases):
    # Use only positions and a separate domain from the two contextual keys.
    return torch.stack((torch.zeros_like(phases),torch.zeros_like(phases),phases),dim=-1)


def scores(docs, native, context_key):
    phases = position_context(torch.arange(PERIOD))
    lengths = [len(doc) for doc in docs]
    if not lengths or max(lengths)==0:
        return np.zeros((len(docs),2))
    words = torch.as_tensor([token for doc in docs for token in doc])
    values = []
    for start in range(0,len(words),128):
        target = words[start:start+128]
        windows = phases.repeat(len(target),1)
        target = target.repeat_interleave(PERIOD)
        raw = native(windows,target,[context_key^POSITION_KEY_DOMAIN],"hires").numpy()
        values.append(raw.reshape(-1,PERIOD))
    cards = np.concatenate(values)
    split = np.split(cards,np.cumsum(lengths)[:-1])
    return np.asarray([align(row) for row in split])


def align(observations):
    length = len(observations)
    if not length:
        return 0.,0.
    start = np.arange(PERIOD)
    same_phase = observations[np.arange(length)[:,None],(start[None,:]+np.arange(length)[:,None])%PERIOD]
    consecutive = np.max(same_phase.sum(0)-length)/np.sqrt(length)
    size = PERIOD+2*length+1
    columns = np.arange(size-1)
    steps = columns*1.4
    previous = np.zeros(size)
    for observed in observations:
        matched = previous[:-1]+np.minimum(observed[columns%PERIOD],8.)-1.
        omitted = previous[1:]-1.4
        active = np.maximum(matched,omitted)
        right = np.maximum.accumulate(active+steps)-steps
        previous = np.r_[previous[0]-1.4,right]
    return consecutive,np.max(previous)/np.sqrt(length)
