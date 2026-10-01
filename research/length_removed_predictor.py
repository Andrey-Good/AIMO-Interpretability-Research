"""Small heads, train-only scaling, nested selection and deterministic matching."""
from __future__ import annotations
from collections import Counter
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch import nn

def labels(rows):
    return np.array([int(r['historical_robust']=='True') for r in rows])

def family_points(rows,p):
    ids=sorted({r['family_id'] for r in rows})
    return ids,np.array([labels([next(r for r in rows if r['family_id']==f)])[0] for f in ids]),np.array([np.mean([v for r,v in zip(rows,p) if r['family_id']==f]) for f in ids])

def metrics(y,p):
    if not np.isfinite(p).all(): raise ValueError('Nonfinite probability')
    return dict(AUROC=float(roc_auc_score(y,p)),logloss=float(log_loss(y,p,labels=[0,1])),
        AP=float(average_precision_score(y,p)),Brier=float(brier_score_loss(y,p)),
        balanced_accuracy=float(balanced_accuracy_score(y,np.asarray(p)>=.5)))

def family_loss(rows,p):
    _,y,p=family_points(rows,p)
    return float(log_loss(y,p,labels=[0,1]))

def family_lengths(rows):
    ids=sorted({r['family_id'] for r in rows})
    lengths={f:float(np.mean([np.log1p(int(r['generated_tokens'])) for r in rows if r['family_id']==f])) for f in ids}
    return ids,lengths

def matched_families(rows,caliper=.35):
    ids,lengths=family_lengths(rows)
    ys={f:labels([next(r for r in rows if r['family_id']==f)])[0] for f in ids}
    neg=[f for f in ids if ys[f]==0]; pos=[f for f in ids if ys[f]==1]
    if not neg or not pos: return [],[]
    distance=np.array([[abs(lengths[a]-lengths[b]) for b in pos] for a in neg])
    cost=np.where(distance<=caliper,distance,1000+distance)
    a,b=linear_sum_assignment(cost)
    pairs=[dict(negative=neg[i],positive=pos[j],log_length_distance=float(distance[i,j])) for i,j in zip(a,b) if distance[i,j]<=caliper]
    return sorted([f for p in pairs for f in (p['negative'],p['positive'])]),pairs

def inner_splits(rows):
    ids=sorted({r['family_id'] for r in rows}); y=np.array([labels([next(r for r in rows if r['family_id']==f)])[0] for f in ids])
    out=[]
    for a,b in StratifiedKFold(3,shuffle=True,random_state=1042).split(ids,y):
        out.append(([i for i,r in enumerate(rows) if r['family_id'] in {ids[j] for j in a}],
                    [i for i,r in enumerate(rows) if r['family_id'] in {ids[j] for j in b}]))
    return out

def weights(rows):
    count=Counter(r['family_id'] for r in rows)
    return np.array([len(rows)/(len(count)*count[r['family_id']]) for r in rows])

def scale_fit(x,rows):
    w=weights(rows); w=w/w.sum()
    # For sequences, average each case's fixed-size token moments, then cases/families.
    if hasattr(x,'moments'):
        m,s=x.moments()
    else:
        m=x.mean(1,dtype=np.float64) if x.ndim==3 else x.astype(np.float64)
        s=(x.astype(np.float64)**2).mean(1) if x.ndim==3 else x.astype(np.float64)**2
    mean=np.sum(w[:,None]*m,0); var=np.maximum(np.sum(w[:,None]*s,0)-mean**2,0)
    return mean,np.maximum(np.sqrt(var),1e-3)

def scaled(x,state):
    z=np.clip((x-state[0])/state[1],-20,20).astype(np.float32)
    if not np.isfinite(z).all(): raise ValueError('Nonfinite standardized features')
    return z

class SmallGRU(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.compress=nn.Linear(width,32) if width>32 else nn.Identity()
        self.gru=nn.GRU(min(width,32),8,batch_first=True)
        self.head=nn.Linear(8,1)
    def forward(self,x):
        _,h=self.gru(self.compress(x)); return self.head(h[-1]).squeeze(-1)

def fit_predict(xtrain,train,xeval,candidate,device,limit,seed=42,checkpoints=None):
    if hasattr(xtrain,'moments'):
        return fit_full(xtrain,train,xeval,candidate,device,limit,seed,checkpoints)
    state=scale_fit(xtrain,train); a=scaled(xtrain,state); b=scaled(xeval,state)
    if a.ndim==2:
        limit.check()
        model=LogisticRegression(C=candidate['C'],solver='liblinear',max_iter=5000,random_state=seed)
        model.fit(a,labels(train),sample_weight=weights(train))
        return {0:model.predict_proba(b)[:,1]}, {'fitted_families':sorted({r['family_id'] for r in train}),'scale':state}
    torch.manual_seed(seed)
    if device=='cuda': torch.cuda.manual_seed_all(seed)
    model=SmallGRU(a.shape[-1]).to(device); optimizer=torch.optim.Adam(model.parameters(),lr=candidate['lr'])
    # Memory is independent of original lengths. Only batches of equal-size cases are sent to GPU.
    tx=torch.from_numpy(a); ty=torch.tensor(labels(train),dtype=torch.float32)
    tw=torch.tensor(weights(train),dtype=torch.float32); rng=np.random.default_rng(seed)
    checkpoints=checkpoints or [candidate['epochs']]; predictions={}
    for epoch in range(1,max(checkpoints)+1):
        model.train(); order=rng.permutation(len(a))
        for start in range(0,len(order),16):
            limit.check(); idx=order[start:start+16]
            optimizer.zero_grad(set_to_none=True)
            loss=(nn.functional.binary_cross_entropy_with_logits(model(tx[idx].to(device)),ty[idx].to(device),reduction='none')*tw[idx].to(device)).mean()
            if not torch.isfinite(loss): raise ValueError('NaN/Inf loss; stop')
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True); optimizer.step()
            if any(not torch.isfinite(p).all() for p in model.parameters()): raise ValueError('NaN/Inf parameters; stop')
        if epoch in checkpoints:
            model.eval(); p=[]
            with torch.no_grad():
                for start in range(0,len(b),16):
                    limit.check(); p.extend(torch.sigmoid(model(torch.from_numpy(b[start:start+16]).to(device))).cpu().tolist())
            predictions[epoch]=np.array(p)
    return predictions,{'fitted_families':sorted({r['family_id'] for r in train}),'scale':state}

def fit_full(xtrain,train,xeval,candidate,device,limit,seed,checkpoints):
    from collections import OrderedDict
    state=scale_fit(xtrain,train)
    torch.manual_seed(seed)
    if device=='cuda': torch.cuda.manual_seed_all(seed)
    model=SmallGRU(xtrain[0].shape[-1]).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=candidate['lr']); rng=np.random.default_rng(seed)
    cache=OrderedDict(); cache_bytes=0
    def case(index):
        nonlocal cache_bytes
        if index in cache:
            cache.move_to_end(index); return cache[index]
        z=scaled(xtrain[index],state)
        while cache and cache_bytes+z.nbytes>256*1024**2:
            _,old=cache.popitem(last=False);cache_bytes-=old.nbytes
        if z.nbytes<=256*1024**2: cache[index]=z;cache_bytes+=z.nbytes
        return z
    w=weights(train); y=labels(train); checkpoints=checkpoints or [candidate['epochs']];predictions={}
    for epoch in range(1,max(checkpoints)+1):
        model.train()
        for i in rng.permutation(len(train)):
            limit.check();optimizer.zero_grad(set_to_none=True)
            x=torch.from_numpy(case(int(i))).unsqueeze(0).to(device)
            loss=nn.functional.binary_cross_entropy_with_logits(model(x)[0],torch.tensor(float(y[i]),device=device))*w[i]
            if not torch.isfinite(loss): raise ValueError('NaN/Inf full-sequence loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);optimizer.step()
            if any(not torch.isfinite(p).all() for p in model.parameters()): raise ValueError('Nonfinite full-sequence parameter')
        if epoch in checkpoints:
            model.eval();p=[]
            with torch.no_grad():
                for i in range(len(xeval)):
                    limit.check();x=torch.from_numpy(scaled(xeval[i],state)).unsqueeze(0).to(device)
                    p.append(float(torch.sigmoid(model(x)[0]).cpu()))
            predictions[epoch]=np.array(p)
    return predictions,{'fitted_families':sorted({r['family_id'] for r in train}),'scale':state}

def select_and_predict(x,rows,train_indices,test_indices,method,device,limit,group='unspecified',outer_fold=0):
    tr=[rows[i] for i in train_indices]; evalrows=[rows[i] for i in test_indices]
    sequential=x.ndim==3
    full=hasattr(x,'moments'); epochs=(1,3) if full else (10,30); rates=(.001,) if full else (.001,.003)
    candidates=([dict(lr=lr,epochs=e) for lr in rates for e in epochs] if sequential else [dict(C=c) for c in (.1,1,10)])
    losses={str(c):[] for c in candidates}; inner_records=[]
    for inner,(a,b) in enumerate(inner_splits(tr),1):
        atr=[tr[i] for i in a]; btr=[tr[i] for i in b]
        validation_matched,vpairs=matched_families(btr)
        if not vpairs: raise ValueError('No prespecified inner matched evaluation pair; stop')
        matched_indices=[j for j,r in enumerate(btr) if r['family_id'] in validation_matched]
        if method=='matched':
            families,pairs=matched_families(atr); a=[j for j in a if tr[j]['family_id'] in families]
            atr=[tr[i] for i in a]; btr=[tr[i] for i in b]
            if len(pairs)<2: raise ValueError('Insufficient matched inner training families; no silent relaxation')
        if sequential:
            bases=[dict(lr=lr) for lr in rates]
        else: bases=candidates
        for base in bases:
            pred,state=cached_fit(x[np.array(train_indices)[a]],atr,x[np.array(train_indices)[b]],btr,base,device,limit,seed=42+inner,checkpoints=epochs if sequential else None,
                context=dict(group=group,method=method,outer_fold=outer_fold,inner_fold=inner,phase='inner'))
            for epoch,p in pred.items():
                c=dict(base,epochs=epoch) if sequential else base
                full_value=family_loss(btr,p)
                matched_value=family_loss([btr[j] for j in matched_indices],p[matched_indices])
                value=matched_value if method=='matched' else full_value
                losses[str(c)].append(value)
                inner_records.append({'inner_fold':inner,'candidate':c,'train_families':state['fitted_families'],
                    'validation_families':sorted({r['family_id'] for r in btr}),'family_logloss':value,
                    'validation_case_ids':[r['case_id'] for r in btr],'probabilities':p.tolist(),
                    'full_validation_family_logloss':full_value,'matched_validation_pairs':vpairs,
                    'matched_validation_families':validation_matched,'matched_validation_case_ids':[btr[j]['case_id'] for j in matched_indices],
                    'matched_validation_family_logloss':matched_value,
                    'selection_population':'matched_inner_families' if method=='matched' else 'all_inner_families'})
    # Equal inner-fold mean logloss; deterministic grid-order tie break. No outer selection.
    winner=min(candidates,key=lambda c:np.mean(losses[str(c)]))
    selected=train_indices; pairing=[]
    if method=='matched':
        families,pairing=matched_families(tr); selected=[i for i in train_indices if rows[i]['family_id'] in families]
        if len(pairing)<2: raise ValueError('Insufficient matched outer train families')
    pred,state=cached_fit(x[selected],[rows[i] for i in selected],x[test_indices],evalrows,winner,device,limit,seed=42,
        context=dict(group=group,method=method,outer_fold=outer_fold,inner_fold=0,phase='outer_refit'))
    return pred[max(pred)],dict(winner=winner,inner_records=inner_records,train_pairing=pairing,
                               refit_train_families=state['fitted_families'])

def cached_fit(xtrain,train,xeval,evalrows,candidate,device,limit,seed=42,checkpoints=None,context=None):
    """Each actual fit has immutable identity, start/terminal evidence and reusable predictions."""
    import hashlib,json,time,traceback
    from research.length_removed_support import CACHE,FREEZE,code_hashes,digest,read,save
    identity=dict(context=context,candidate=candidate,seed=seed,device=device,checkpoints=list(checkpoints) if checkpoints else None,
        train_case_ids=[r['case_id'] for r in train],evaluation_case_ids=[r['case_id'] for r in evalrows],
        code_hashes=code_hashes(),input_freeze_sha256=digest(FREEZE),prepared_sha256=read(CACHE/'preparation-receipt.json')['prepared_sha256'])
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    path=CACHE/'fit-attempts'/(key+'.json')
    if path.exists():
        old=read(path)
        if old['identity']!=identity or old['status']!='completed': raise RuntimeError('Noncompleted/changed fit identity; do not retry silently')
        return {int(k):np.array(v) for k,v in old['predictions'].items()},dict(fitted_families=old['fitted_families'],reused=True,attempt_id=key)
    started=time.time();receipt=dict(attempt_id=key,status='started',started_unix=started,identity=identity)
    save(path,receipt)
    try:
        if device=='cuda': torch.cuda.reset_peak_memory_stats()
        predictions,state=fit_predict(xtrain,train,xeval,candidate,device,limit,seed,checkpoints)
        receipt.update(status='completed',seconds=time.time()-started,finished_unix=time.time(),
            predictions={str(k):v.tolist() for k,v in predictions.items()},fitted_families=state['fitted_families'],
            train_tokens=sum(int(r['generated_tokens']) for r in train),evaluation_tokens=sum(int(r['generated_tokens']) for r in evalrows),
            gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else 0,
            gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved() if device=='cuda' else 0)
        save(path,receipt);state['attempt_id']=key
        return predictions,state
    except BaseException as error:
        receipt.update(status='failed',finished_unix=time.time(),seconds=time.time()-started,
            error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc())
        save(path,receipt);raise

def length_decoder(x,rows,train_indices,test_indices,limit):
    # A cheap linear probe of channel mean/std, not proof that no other decoder exists.
    z=np.concatenate([x.mean(1),x.std(1)],axis=1) if x.ndim==3 else x
    def aggregate(indices):
        selected=[rows[i] for i in indices]; ids,lengths=family_lengths(selected)
        xx=np.stack([np.mean([z[i] for i in indices if rows[i]['family_id']==f],0) for f in ids])
        return ids,xx,np.array([lengths[f] for f in ids])
    _,a,y=aggregate(train_indices); ids,b,target=aggregate(test_indices)
    mean=a.mean(0); sd=np.maximum(a.std(0),1e-3)
    limit.check(); model=Ridge(alpha=10).fit(np.clip((a-mean)/sd,-20,20),y)
    return ids,target,model.predict(np.clip((b-mean)/sd,-20,20)),np.full(len(ids),y.mean())

def synthetic_checks():
    x=np.ones((4,256,3),dtype=np.float32); model=SmallGRU(3)
    assert model(torch.from_numpy(x)).shape==(4,)
    rows=[dict(family_id=str(i//2),historical_robust='True',generated_tokens='20') for i in range(4)]
    state=scale_fit(x,rows); assert np.all(state[0]==1) and np.all(scaled(x,state)==0)
    rows=[dict(family_id=str(i),historical_robust=str(i%2==1),generated_tokens=str(20+i)) for i in range(6)]
    ids,pairs=matched_families(rows); assert len(ids)==6 and len(pairs)==3
    assert all(p['log_length_distance']<=.35 for p in pairs)
    return {'batched_fixed_shape_forward':True,'constant_scaling':True,'deterministic_matching':True,'scientific_fits':0}
