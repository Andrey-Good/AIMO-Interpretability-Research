"""Aggregate metrics, label-blind deterministic coin and private artifact helpers."""
import hashlib,json
from collections import Counter
from pathlib import Path
import numpy as np
from research.qwen_task_length_v2_features import weights

QWEN='Qwen/Qwen3.5-4B'
SKYWORK='Skywork/Skywork-OR1-Math-7B'
KEPT=('allenai/Olmo-3-7B-Think','openai/gpt-oss-120b','deepseek-ai/DeepSeek-R1-0528-Qwen3-8B')
COIN_DOMAIN=b'aimo-skywork-coin-v2;seed=20261006\x00'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,data):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def coin(model_id,reasoning_effort,problems):
    if model_id!='Skywork/Skywork-OR1-Math-7B':raise ValueError('Coin is only for exact Skywork ID')
    out=[]
    for problem in problems:
        if not isinstance(problem,str) or not problem.strip():raise ValueError('Problems must be nonempty strings')
        h=hashlib.sha256(b'aimo-skywork-coin-v2;seed=20261006\x00')
        for value in (model_id,reasoning_effort,problem):
            b=value.encode('utf-8');h.update(len(b).to_bytes(8,'big'));h.update(b)
        out.append(bool(h.digest()[0]&1))
    return out

def metrics(y,p,g):
    w=weights(g);correct=((p>=.5)==y);clipped=np.clip(p,1e-12,1-1e-12)
    loss=-(y*np.log(clipped)+(1-y)*np.log1p(-clipped))
    both=len(set(y))==2
    return {'row_accuracy':float(correct.mean()),'family_weighted_accuracy':float(np.sum(w*correct)),
            'row_balanced_accuracy':float(np.mean([correct[y==c].mean() for c in (0,1)])) if both else None,
            'family_weighted_balanced_accuracy':float(np.mean([np.average(correct[y==c],weights=w[y==c]) for c in (0,1)])) if both else None,
            'row_logloss':float(loss.mean()),'family_weighted_logloss':float(np.sum(w*loss)),
            'rows':len(y),'families':len(set(g)),'class_counts':dict(Counter(str(v) for v in y))}

def intervals(y,p,g):
    rng=np.random.default_rng(4242);unique=np.unique(g);stats=[]
    for _ in range(2000):
        sampled=rng.choice(unique,len(unique),replace=True)
        ids=np.concatenate([np.flatnonzero(g==v) for v in sampled])
        bootg=np.concatenate([np.full(np.sum(g==v),i) for i,v in enumerate(sampled)])
        stats.append(metrics(y[ids],p[ids],bootg))
    return {k:{'conditional_95pct':np.quantile([s[k] for s in stats if s[k] is not None],[.025,.975]).tolist(),'valid_replicates':sum(s[k] is not None for s in stats)} for k in ('family_weighted_accuracy','family_weighted_balanced_accuracy','family_weighted_logloss')}
