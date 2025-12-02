import math, numpy as np

def perplexity(loss):
    if loss is None or math.isnan(loss) or math.isinf(loss):
        return float('inf')
    loss = min(loss, 20.0)
    return math.exp(loss)

def bits_per_token(loss):
    if loss is None or math.isnan(loss) or math.isinf(loss):
        return float('inf')
    return loss / math.log(2)

def ppl_by_length(losses_by_length):
    out = {}
    for length, losses in losses_by_length.items():
        if losses:
            avg = float(np.mean(losses))
            out[f'ppl_length_{length}'] = perplexity(avg)
    return out
