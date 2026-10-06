"""Train-only scaling, learned shared compression, layer/token GRUs.

Each snapshot retains its 4096 coordinates. A shared learned Linear+GELU
compresses every layer vector. Layer GRU uses actual ordered layer numbers;
second GRU uses sparse token order or anchor identity/order. Missing frames
are packed out, never interpreted as measurements. Both branches concatenate.
"""
from __future__ import annotations
import copy,hashlib,time,traceback
from collections import Counter
import numpy as np,torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from research.length_removed_predictor import labels,family_points,family_loss,metrics
from research.phase_summary_predictor import inner_splits,refit_epoch_count,derive_refit_schedule
from research.saved_vectors_support import CACHE,PRIOR,canonical,code_hashes,digest,save,atomic_replace,require_fit,gpu_gate
from research.saved_vectors_features import decode
def weights(rows):
    count=Counter(r['family_id'] for r in rows)
    return np.array([len(rows)/(len(count)*count[r['family_id']]) for r in rows],np.float32)
def atomic_checkpoint(path,value):
    # A failed replacement keeps the previous checkpoint and the completed temp
    # payload; caller preserves the failed attempt and never repeats optimization.
    path=__import__('pathlib').Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    torch.save(value,tmp);atomic_replace(tmp,path)
def fit_scale(view,indices):
    w=weights([view.rows[i] for i in indices]);w=w/w.sum();s=np.zeros(4096);ss=np.zeros(4096);den=0
    # Per-case average valid vector moments; family-balanced case weights.
    for i,weight in zip(indices,w):
        if view.config.get('metadata_only'):continue
        parts=[view.vectors(i,k)[view.mask(i,k)].reshape(-1,4096) for k in ('anchors','sparse') if view.config['vectors'] in (k,'both')]
        x=np.concatenate(parts)
        if not len(x):continue
        s+=weight*x.mean(0,dtype=np.float64);ss+=weight*np.square(x,dtype=np.float64).mean(0);den+=weight
    mean=s/max(den,1e-12);scale=np.maximum(np.sqrt(np.maximum(ss/max(den,1e-12)-mean**2,0)),1e-3)
    c=np.array([view.covariates(i) for i in indices]);cm=(c*w[:,None]).sum(0);cs=np.maximum(np.sqrt(((c-cm)**2*w[:,None]).sum(0)),1e-3)
    return dict(mean=mean,scale=scale,cov_mean=cm,cov_scale=cs,fitted_families=sorted({view.rows[i]['family_id'] for i in indices}))
def batch(view,indices,state,device,phase_features=None):
    if getattr(view,'_resident',None) is not None:
        return resident_batch(view._resident,indices,state,view.config)
    out={}
    for kind in ('anchors','sparse'):
        if view.config['vectors'] not in (kind,'both'):continue
        x=np.stack([view.vectors(i,kind) for i in indices]);mask=np.stack([view.mask(i,kind) for i in indices]);meta=np.stack([view.metadata(i,kind) for i in indices])
        x=np.clip((x-state['mean'].astype(np.float32))/state['scale'].astype(np.float32),-20,20).astype(np.float32);x[~mask]=0
        if view.config.get('metadata_only'):x[:]=0
        out[kind]=torch.from_numpy(x).to(device);out[kind+'_mask']=torch.from_numpy(mask).to(device);out[kind+'_meta']=torch.from_numpy(meta).to(device)
    c=np.array([view.covariates(i) for i in indices]);out['cov']=torch.from_numpy(np.clip((c-state['cov_mean'].astype(np.float32))/state['cov_scale'].astype(np.float32),-20,20).astype(np.float32)).to(device)
    if phase_features is not None:out['phase']=phase_features[indices].to(device)
    return out
def make_resident(view,state,device,phase_features):
    """Copy native FP16 once; identical train-fitted FP32 batch transforms."""
    tensors={};rawbytes=0
    for kind in ('anchors','sparse'):
        if view.config['vectors'] not in (kind,'both'):continue
        rawbytes+=view.a[kind].nbytes
    if device=='cuda':
        gpu=gpu_gate();allowance=rawbytes+1024*1024**2
        if allowance>gpu['free_bytes']-gpu['reserve_bytes']:raise RuntimeError('FP16 resident plus1GiB batch/optimizer/workspace estimate breaches reserve')
    for kind in ('anchors','sparse'):
        if view.config['vectors'] not in (kind,'both'):continue
        tensors[kind]=torch.from_numpy(decode(np.asarray(view.a[kind])).copy()).to(device)
        tensors[kind+'_mask']=torch.from_numpy(np.stack([view.mask(i,kind) for i in range(len(view.rows))])).to(device)
        tensors[kind+'_meta']=torch.from_numpy(np.stack([view.metadata(i,kind) for i in range(len(view.rows))])).to(device)
    tensors['cov']=torch.from_numpy(np.stack([view.covariates(i) for i in range(len(view.rows))])).to(device)
    if phase_features is not None:tensors['phase']=phase_features.to(device)
    for k in ('mean','scale','cov_mean','cov_scale'):tensors['_'+k]=torch.tensor(state[k],dtype=torch.float32,device=device)
    return tensors,dict(raw_fp16_bytes=rawbytes,working_allowance_bytes=1024**3,once_per_fit=True)
def resident_batch(tensors,indices,state,cfg):
    ii=torch.as_tensor(indices,dtype=torch.long,device=tensors['cov'].device);out={}
    for kind in ('anchors','sparse'):
        if kind not in tensors:continue
        mask=tensors[kind+'_mask'].index_select(0,ii);x=tensors[kind].index_select(0,ii).float()
        x=((x-tensors['_mean'])/tensors['_scale']).clamp(-20,20);x[~mask]=0
        if cfg.get('metadata_only'):x.zero_()
        out[kind]=x;out[kind+'_mask']=mask;out[kind+'_meta']=tensors[kind+'_meta'].index_select(0,ii)
    out['cov']=((tensors['cov'].index_select(0,ii)-tensors['_cov_mean'])/tensors['_cov_scale']).clamp(-20,20)
    if 'phase' in tensors:out['phase']=tensors['phase'].index_select(0,ii)
    return out
class Head(nn.Module):
    def __init__(self,cfg,covwidth,phasewidth=0):
        super().__init__();self.cfg=cfg;c=cfg['compression'];h=cfg['hidden']
        self.project=nn.Sequential(nn.Linear(4096,c),nn.GELU())
        self.layer_gru=nn.GRU(c+1,h,batch_first=True)
        self.anchor_gru=nn.GRU(h+6,h,batch_first=True);self.sparse_gru=nn.GRU(h+5,h,batch_first=True)
        branches=2 if cfg['vectors']=='both' else 1
        self.head=nn.Sequential(nn.Linear(h*branches+covwidth+phasewidth,h),nn.GELU(),nn.Dropout(cfg['dropout']),nn.Linear(h,1))
    def encode(self,x,mask,meta,kind):
        b,t,l,_=x.shape;z=self.project(x)
        layer=np.arange(36) if kind=='anchors' else np.arange(2,36,3)
        layer=torch.tensor(layer/35,dtype=z.dtype,device=z.device).view(1,1,l,1).expand(b,t,-1,-1)
        _,h=self.layer_gru(torch.cat((z,layer),-1).reshape(b*t,l,-1));z=h[-1].reshape(b,t,-1)
        z=torch.cat((z,meta),-1)
        lengths=mask.sum(1);packed=[]
        # Compact only absent frames; all valid original stored positions remain.
        for row,m in zip(z,mask):packed.append(row[m] if m.any() else torch.zeros(1,z.shape[-1],device=z.device))
        padded=nn.utils.rnn.pad_sequence(packed,batch_first=True)
        seq=pack_padded_sequence(padded,lengths.clamp_min(1).cpu(),batch_first=True,enforce_sorted=False)
        _,h=(self.anchor_gru if kind=='anchors' else self.sparse_gru)(seq)
        return h[-1]*(lengths>0).unsqueeze(1)
    def forward(self,data):
        parts=[self.encode(data[k],data[k+'_mask'],data[k+'_meta'],k) for k in ('anchors','sparse') if k in data]
        parts.append(data['cov'])
        if 'phase' in data:parts.append(data['phase'])
        residual=self.head(torch.cat(parts,1)).squeeze(1)
        return residual+(data['phase'][:,-1] if 'phase' in data else 0)

def frozen_phase_features(view,train,fold,inner=None):
    """Reuse only an exact old checkpoint trained on these current train cases.

    Last field is its original logit, used as an additive offset. First fields
    are its frozen penultimate hidden features. Old weights/scaler never update.
    Inner checkpoint must match inner train; outer checkpoint matches outer train.
    """
    import research.phase_summary_features as pf
    from research.phase_summary_predictor import Head as PhaseHead,transform
    pf.CACHE=PRIOR
    record=__import__('json').loads((PRIOR/'folds'/str(fold)/'endpoint-inner/raw_h_mlp.json').read_text())
    if inner is not None:key=record['attempt_ids'][inner-1]
    else:
        index=__import__('json').loads((CACHE/'prior-checkpoint-index.json').read_text());key=index[str(fold)]
    folder=PRIOR/'fits'/key;receipt=__import__('json').loads((folder/'receipt.json').read_text())
    if receipt['status']!='completed' or receipt['identity']['train_case_ids']!=[view.rows[i]['case_id'] for i in train]:raise ValueError('Frozen phase checkpoint train membership mismatch')
    audited=__import__('json').loads((CACHE/'prior-checkpoint-audit.json').read_text())['checkpoints'][key]
    for name,field in (('receipt.json','receipt_sha256'),('best.pt','weights_sha256'),('transform.npz','transform_sha256')):
        if digest(folder/name)!=audited[field]:raise ValueError('Frozen prior checkpoint/scaler changed')
    config=record['config'];pv=pf.View(view.rows,config)
    with np.load(folder/'transform.npz') as f:state={k:f[k] for k in f.files}
    model=None;outputs=[]
    for start in range(0,len(view.rows),16):
        x,c=transform(pv,list(range(start,min(start+16,len(view.rows)))),state)
        if model is None:
            model=PhaseHead(x.shape[-1],c.shape[-1],config);model.load_state_dict(torch.load(folder/'best.pt',map_location='cpu',weights_only=False)['model']);model.eval()
            for p in model.parameters():p.requires_grad_(False)
        with torch.no_grad():
            z=model.project(x).mean(1);penultimate=model.head[:3](torch.cat((z,c),1));logit=model.head[3](penultimate)
            outputs.append(torch.cat((penultimate,logit),1))
    out=torch.cat(outputs)
    if not torch.isfinite(out).all():raise ValueError('Frozen phase nonfinite')
    return out,dict(attempt_id=key,receipt_sha256=digest(folder/'receipt.json'),weights_sha256=digest(folder/'best.pt'),transform_sha256=digest(folder/'transform.npz'),config=config,train_membership_exact=True,weights_frozen=True)
def probability(model,view,indices,state,device,phase_features=None):
    model.eval();p=[]
    with torch.no_grad():
        for start in range(0,len(indices),16):p.extend(torch.sigmoid(model(batch(view,indices[start:start+16],state,device,phase_features))).cpu().tolist())
    p=np.array(p)
    if not np.isfinite(p).all():raise ValueError('Nonfinite predictions')
    return p
def fit(view,train,validation,cfg,device,limit,context,phase_features=None,target_epochs=None,lr_trace=None):
    identity=dict(config=cfg,train_case_ids=[view.rows[i]['case_id'] for i in train],validation_case_ids=[view.rows[i]['case_id'] for i in validation],context=context,target_epochs=target_epochs,lr_trace=lr_trace,code_hashes=code_hashes(),inputs=digest(CACHE/'preparation-receipt.json'))
    key=hashlib.sha256(canonical(identity).encode()).hexdigest();folder=CACHE/'fits'/key
    if folder.exists():
        old=__import__('json').loads((folder/'receipt.json').read_text())
        if old['status']!='completed' or old['identity']!=identity:raise RuntimeError('Incomplete exact attempt; investigate, no silent retry')
        return old['diagnostics'],key
    require_fit(context,cfg);limit.check();folder.mkdir(parents=True);started=time.time();receipt=dict(status='started',identity=identity,started_unix=started);save(folder/'receipt.json',receipt)
    try:
        torch.manual_seed(42);state=fit_scale(view,train);np.savez(folder/'transform.npz',**{k:v for k,v in state.items() if isinstance(v,np.ndarray)})
        model=Head(cfg,len(state['cov_mean']),0 if phase_features is None else phase_features.shape[1])
        if device=='cuda':torch.cuda.empty_cache();gpu_gate();torch.cuda.reset_peak_memory_stats()
        placement=time.perf_counter();view._resident,memory=make_resident(view,state,device,phase_features)
        if device=='cuda':torch.cuda.synchronize()
        placement_seconds=time.perf_counter()-placement
        model.to(device);opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay']);scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=.5,patience=20,threshold=1e-4)
        rows=[view.rows[i] for i in train];w=weights(rows);y=labels(rows);rng=np.random.default_rng(42);history=[];best=float('inf');bestepoch=0;beststate=None
        epochs=target_epochs or cfg['max_epochs'];stop='refit_inner_derived_epochs' if target_epochs else 'not_converged_epoch_budget'
        if target_epochs and (validation or lr_trace is None or len(lr_trace)!=epochs):raise ValueError('Exact inner-derived refit schedule required')
        for epoch in range(1,epochs+1):
            tick=time.perf_counter();limit.check();model.train();order=rng.permutation(len(train));running=0
            if lr_trace is not None:lr=lr_trace[epoch-1]
            elif epoch<=10:lr=cfg['lr']*epoch/10
            else:lr=opt.param_groups[0]['lr']
            for g in opt.param_groups:g['lr']=lr
            for start in range(0,len(train),16):
                limit.check();ii=order[start:start+16];opt.zero_grad(set_to_none=True)
                data=batch(view,[train[j] for j in ii],state,device,phase_features);logits=model(data)
                loss=(nn.functional.binary_cross_entropy_with_logits(logits,torch.tensor(y[ii],dtype=torch.float32,device=device),reduction='none')*torch.tensor(w[ii],device=device)).mean()
                if not torch.isfinite(loss):raise ValueError('Nonfinite loss: stop series')
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step();running+=float(loss.detach().cpu())*len(ii)/len(train)
            trainp=probability(model,view,train,state,device,phase_features);valp=probability(model,view,validation,state,device,phase_features) if validation else None
            val=family_loss([view.rows[i] for i in validation],valp) if validation else None
            rec=dict(epoch=epoch,train_weighted_bce=running,train_family_logloss=family_loss(rows,trainp),inner_validation_family_logloss=val,lr=lr)
            if validation:
                _,yy,pp=family_points([view.rows[i] for i in validation],valp);rec['inner_validation_metrics']=metrics(yy,pp)
                if val<best-1e-4:best=val;bestepoch=epoch;beststate=copy.deepcopy(model.state_dict())
                if epoch>10:scheduler.step(val)
            if device=='cuda':
                free,total=torch.cuda.mem_get_info();rec['gpu_memory']=dict(free_bytes=free,total_bytes=total,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
                if free<2500*1024**2:raise RuntimeError('Actual VRAM reserve breached')
            history.append(rec);save(folder/'history.json',history)
            atomic_checkpoint(folder/'last.pt',dict(epoch=epoch,model=model.state_dict(),best_model=beststate,best_epoch=bestepoch,optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device=='cuda' else None))
            rec['epoch_seconds_including_io']=time.perf_counter()-tick;save(folder/'history.json',history)
            if validation and epoch>=cfg['min_epochs'] and epoch-bestepoch>=cfg['patience']:stop='validation_plateau';break
        if validation:model.load_state_dict(beststate)
        atomic_checkpoint(folder/'best.pt',dict(model=model.state_dict(),config=cfg))
        p=probability(model,view,validation,state,device,phase_features) if validation else None
        diag=dict(best_epoch=bestepoch if validation else epochs,epochs=len(history),stop_reason=stop,history=history,parameters=sum(p.numel() for p in model.parameters()),fitted_families=state['fitted_families'],resident_cache_plan=memory,placement_seconds=placement_seconds)
        receipt.update(status='completed',seconds=time.time()-started,diagnostics=diag,probabilities=p.tolist() if p is not None else None);save(folder/'receipt.json',receipt)
        del model,opt,scheduler,beststate;view._resident=None
        if device=='cuda':torch.cuda.empty_cache()
        return diag,key
    except BaseException as error:
        view._resident=None
        receipt.update(status='failed',seconds=time.time()-started,error=str(error),traceback=traceback.format_exc());save(folder/'receipt.json',receipt);raise
def predict(view,indices,cfg,key,device,phase_features=None):
    folder=CACHE/'fits'/key
    with np.load(folder/'transform.npz') as f:state={k:f[k] for k in f.files}
    model=Head(cfg,len(state['cov_mean']),0 if phase_features is None else phase_features.shape[1]).to(device)
    model.load_state_dict(torch.load(folder/'best.pt',map_location=device,weights_only=False)['model'])
    p=probability(model,view,indices,state,device,phase_features);del model
    if device=='cuda':torch.cuda.empty_cache()
    return p
