"""Visible train-only transforms, learned linear compression and full-sequence GRU.

One complete case is one optimizer step, one GRU layer, final hidden -> one logit.
All temporal gradients are retained. No batching/padding/truncation/TBPTT.
Signed-log geometry is standardized using equal-family/equal-case token moments.
Z-scores are explicitly clipped to [-20,20] as a numerical safeguard. Case-loss
coefficients sum equally per family per epoch; Adam/gradient clipping do not
guarantee equal family influence on optimizer updates.
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict, OrderedDict
from functools import lru_cache

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, log_loss, roc_auc_score)
from torch import nn

from research.geometry_gru_features import case_moments, coordinates, sequence
from research.geometry_gru_support import CHANNELS


def family_points(rows, probabilities):
    groups = defaultdict(list)
    for row,p in zip(rows,probabilities):
        groups[row["family_id"]].append((int(row["historical_robust"] == "True"),float(p)))
    ids = sorted(groups)
    y = np.array([groups[f][0][0] for f in ids])
    p = np.array([np.mean([v for _,v in groups[f]]) for f in ids])
    return ids,y,p


def metrics(y,p):
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite predicted probabilities")
    return dict(AUROC=float(roc_auc_score(y,p)), logloss=float(log_loss(y,p,labels=[0,1])),
                AP=float(average_precision_score(y,p)), Brier=float(brier_score_loss(y,p)),
                balanced_accuracy=float(balanced_accuracy_score(y,p>=.5)))


def family_loss(rows,p):
    _,y,p = family_points(rows,p)
    return float(log_loss(y,p,labels=[0,1]))


def train_moments(rows,stream):
    count = Counter(r["family_id"] for r in rows)
    families = len(count)
    mean = cross = None
    for row in rows:
        m,c = case_moments(row,stream)
        weight = 1/(families*count[row["family_id"]])
        if mean is None:
            mean,cross = np.zeros_like(m),np.zeros_like(c)
        mean += weight*m; cross += weight*c
    covariance = cross - np.outer(mean,mean)
    return mean,(covariance+covariance.T)/2


def fit_transform(rows,config):
    stream = config.get("stream","generated")
    mean,cov = train_moments(rows,stream)
    indices = np.arange(3) if stream == "output" else coordinates(config.get("channels",list(range(13))))
    scale = np.maximum(np.sqrt(np.maximum(np.diag(cov)[indices],0)),1e-3)
    state = dict(stream=stream, indices=indices, mean=mean[indices], scale=scale, projection=None,
                 fitted_families=sorted({r["family_id"] for r in rows}), clip=20.,mode=config["mode"])
    if config["mode"] == "pca":
        standardized = cov[np.ix_(indices,indices)]/scale[:,None]/scale[None,:]
        eigval,eigvec = np.linalg.eigh(standardized)
        order = np.argsort(eigval)[::-1]
        d = min(config["compression"],len(indices))
        state["projection"] = eigvec[:,order[:d]].astype(np.float32)
        state["pca_variance_fraction"] = float(np.maximum(eigval[order[:d]],0).sum()/max(np.maximum(eigval,0).sum(),1e-12))
    if config["mode"] == "l1":
        # Supervised L1 is fit on inner-train family means only, never token labels.
        ids = sorted({r["family_id"] for r in rows})
        x = np.stack([np.mean([case_moments(r,stream)[0][indices] for r in rows if r["family_id"]==f],axis=0) for f in ids])
        x = np.clip((x-state["mean"])/state["scale"],-20,20)
        y = np.array([int(next(r for r in rows if r["family_id"]==f)["historical_robust"]=="True") for f in ids])
        l1 = LogisticRegression(penalty="l1",solver="liblinear",C=config.get("l1_C",1.),random_state=42,max_iter=5000).fit(x,y)
        coef = np.abs(l1.coef_[0]); nonzero=np.flatnonzero(coef>1e-10)
        keep = sorted(nonzero,key=lambda i:(-coef[i],i))[:config["compression"]]
        state["l1_nonzero_count"] = len(nonzero)
        state["l1_selected_coordinates"] = indices[keep].tolist()
        state["indices"] = indices[keep]; state["mean"] = mean[indices[keep]]; state["scale"] = scale[keep]
    if not np.isfinite(state["mean"]).all() or not np.isfinite(state["scale"]).all():
        raise ValueError("Nonfinite train transform")
    return state


def apply_transform(x,state):
    if len(state["indices"]) == 0:
        # L1 selected no coordinate: explicitly record a constant input control.
        return np.zeros((len(x),1),dtype=np.float32),0
    z = (x[:,state["indices"]].astype(np.float64)-state["mean"])/state["scale"]
    if state["projection"] is not None:
        z = z @ state["projection"]
    # PCA is fit to unclipped standardized moments; clip its output, not its fit input.
    clipped = int(np.sum(np.abs(z)>state["clip"]))
    z = np.clip(z,-state["clip"],state["clip"]).astype(np.float32)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite transformed sequence")
    return z,clipped


class GeometryGRU(nn.Module):
    def __init__(self,input_dim,hidden,compression=None):
        super().__init__()
        self.compression = nn.Identity() if compression is None else nn.Linear(input_dim,compression)
        self.gru = nn.GRU(input_dim if compression is None else compression,hidden,batch_first=True)
        self.head = nn.Linear(hidden,1)

    def forward(self,x):
        _,h = self.gru(self.compression(x).unsqueeze(0))
        return self.head(h[-1]).squeeze()


class SequenceValues:
    """Bounded RAM cache; full cases are transformed lazily without discarding tokens."""
    def __init__(self,rows,state):
        self.rows={r["case_id"]:r for r in rows};self.state=state
        self.cache=OrderedDict();self.bytes=0;self.clips={}

    def __getitem__(self,key):
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        x,n=apply_transform(sequence(self.rows[key],self.state["stream"]),self.state)
        self.clips[key]=n
        while self.cache and self.bytes+x.nbytes>256*1024**2:
            _,old=self.cache.popitem(last=False);self.bytes-=old.nbytes
        if x.nbytes<=256*1024**2:
            self.cache[key]=x;self.bytes+=x.nbytes
        return x


def transformed(rows,state):
    values=SequenceValues(rows,state)
    return values,values.clips


def init_model(config,state,device,seed):
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    d = len(state["indices"]) or 1
    if state["projection"] is not None:
        d = state["projection"].shape[1]
    compression = config.get("compression") if config["mode"] == "learned" else None
    model = GeometryGRU(d,config.get("hidden",8),compression).to(device)
    return model,torch.optim.Adam(model.parameters(),lr=config.get("lr",.001))


def train_epoch(model,optimizer,rows,values,device,rng,limit):
    counts=Counter(r["family_id"] for r in rows)
    order=rows[:];rng.shuffle(order)
    model.train(); total=0
    for row in order:
        limit.check()
        x=torch.from_numpy(values[row["case_id"]]).to(device)
        y=torch.tensor(float(row["historical_robust"]=="True"),device=device)
        optimizer.zero_grad(set_to_none=True)
        loss=nn.functional.binary_cross_entropy_with_logits(model(x),y)
        weight=len(rows)/(len(counts)*counts[row["family_id"]])
        weighted=loss*weight
        if not torch.isfinite(weighted):
            raise ValueError("NaN/Inf loss: stop")
        weighted.backward()
        norm=nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("Nonfinite parameter: stop")
        total+=float(weighted.detach().cpu())
    return total/len(rows)


def predict(model,rows,values,device,limit):
    model.eval(); p=[]
    with torch.no_grad():
        for row in rows:
            limit.check()
            x=torch.from_numpy(values[row["case_id"]]).to(device)
            p.append(float(torch.sigmoid(model(x)).cpu()))
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite prediction: stop")
    return np.array(p)


def serial_state(state):
    return {k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in state.items()}


@lru_cache(maxsize=1300)
def case_summary(case_id,stream):
    m,c=case_moments(dict(case_id=case_id),stream)
    return m,np.sqrt(np.maximum(np.diag(c)-m*m,0))


def family_tabular(rows,stream="generated",channels=None,include_length=True):
    cols = coordinates(channels if channels is not None else list(range(13)))
    values=[]
    for row in rows:
        m,sd=case_summary(row["case_id"],stream)
        x=np.concatenate([m[cols],sd[cols]])
        if include_length:
            from research.geometry_gru_support import case_path,read
            meta=read(case_path(row["case_id"],"meta.json"))
            x=np.r_[x,np.log1p([meta["generated_tokens"],meta["prompt_tokens"]])]
        values.append(x)
    ids=sorted({r["family_id"] for r in rows})
    x=np.stack([np.mean([v for r,v in zip(rows,values) if r["family_id"]==f],axis=0) for f in ids])
    y=np.array([int(next(r for r in rows if r["family_id"]==f)["historical_robust"]=="True") for f in ids])
    return ids,x,y


def fit_tabular(train,test,kind="geometry",channels=None):
    # Family-level logistic regression; output broadcast to cases for identical aggregation.
    ids,a,y=family_tabular(train,channels=channels)
    test_ids,b,_=family_tabular(test,channels=channels)
    if kind=="length":
        a,b=a[:,-2:],b[:,-2:]
    mean=a.mean(0);scale=np.maximum(a.std(0),1e-3)
    a,b=np.clip((a-mean)/scale,-20,20),np.clip((b-mean)/scale,-20,20)
    model=LogisticRegression(C=1,solver="liblinear",random_state=42,max_iter=5000).fit(a,y)
    score=dict(zip(test_ids,model.predict_proba(b)[:,1]))
    return np.array([score[r["family_id"]] for r in test])


def synthetic_checks():
    state=dict(indices=np.array([0,1]),mean=np.array([1.,2.]),scale=np.array([2.,4.]),projection=None,clip=20.)
    z,n=apply_transform(np.array([[3.,6.],[1.,2.]]),state)
    assert np.allclose(z,[[1,1],[0,0]]) and n==0
    original={k:v.copy() for k,v in state.items() if isinstance(v,np.ndarray)}
    apply_transform(np.array([[1e30,-1e30]]),state)
    assert all(np.array_equal(original[k],state[k]) for k in original)
    model=GeometryGRU(2,3,1)
    x=torch.tensor([[1.,2.],[3.,4.]],requires_grad=True)
    model(x).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    assert torch.isfinite(x.grad).all() and bool((x.grad[0]!=0).any())
    rows=[dict(family_id="a",historical_robust="True"),dict(family_id="a",historical_robust="True"),dict(family_id="b",historical_robust="False")]
    ids,y,p=family_points(rows,[.2,.8,.4])
    assert ids==["a","b"] and np.allclose(p,[.5,.4])
    return dict(train_transform_immutable_to_test=True,scaling_arithmetic=True,full_gradient=True,family_probability_aggregation=True)
