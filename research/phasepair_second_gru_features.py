"""Exact frozen Q/R/A block summaries and FC24 producer/consumer contract."""
from collections import Counter
from pathlib import Path
import math
import h5py
import numpy as np

CONFIG = dict(name='phase_pair01_remainder_p32', source='phase', projection=32,
              grid='small16', hidden=16, lr=.001, wd=.1, partitions=[[0, 1], [2]])


def family_weights(rows):
    counts=Counter(r['family_id'] for r in rows)
    return np.asarray([1/len(counts)/counts[r['family_id']] for r in rows], dtype=np.float64)


def ordered_sequence(views):
    return np.asarray([v['fc_input24'] for v in sorted(views,key=lambda v:min(v['selected_ranks']))],dtype=np.float32)


def source_path(row, corpus):
    corpus=Path(corpus).resolve(); path=(corpus/row['h5_path']).resolve()
    if not path.is_relative_to(corpus): raise ValueError('Source escaped corpus')
    return path


def signed_log(x):
    return (np.sign(x)*np.log1p(np.abs(np.asarray(x,dtype=np.float64)))).astype(np.float32)


def phase_arrays(n, mean, m2):
    """Original phase loader: absent summaries skipped; invalid variance NaN until scale."""
    n=np.asarray(n)
    if n.shape!=(4,) or np.any(n<0): raise ValueError('Phase counts')
    mean=np.asarray(mean).reshape(4,36,4096); m2=np.asarray(m2).reshape(4,36,4096)
    if not np.isfinite(mean).all() or not np.isfinite(m2).all() or np.any(m2 < -1e-5):
        raise ValueError('Invalid original phase moments')
    # G is excluded by original coverage contract, rather than silently discarding it.
    active=[p for p in range(4) if n[p]>0]
    if not active or 3 in active: raise ValueError('No valid Q/R/A or unexpected G summary')
    chunks=[]; metadata=[]
    for j,p in enumerate(active):
        variance=(m2[p].astype(np.float64)/max(int(n[p])-1,1)).astype(np.float32)
        if n[p]<=1: variance[:]=np.nan
        chunks.append(signed_log(np.concatenate((mean[p],variance),axis=1)))
        metadata.extend(dict(selected_rank=j*36+b,original_position=b,role=p,
            position_axis='saved_decoder_block',mask=True,phase_mean_valid=True,
            phase_variance_valid=bool(n[p]>1)) for b in range(36))
    mapping={p:np.arange(i*36,(i+1)*36) for i,p in enumerate(active)}
    indices=[np.concatenate([mapping[p] for p in group if p in mapping])
             for group in CONFIG['partitions'] if any(p in mapping for p in group)]
    if not np.array_equal(np.sort(np.concatenate(indices)),np.arange(sum(len(c) for c in chunks))):
        raise ValueError('Original complete phase coverage')
    return np.concatenate(chunks),indices,np.r_[n==0,n<=1].astype(np.float32),metadata


def arrays(row, corpus):
    with h5py.File(source_path(row,corpus),'r') as h:
        return phase_arrays(h['phase_h_n'][:],h['phase_h_mean'][:],h['phase_h_m2'][:])


class SavedScale:
    """Load original scaler only; no fit method and no refit permitted."""
    def __init__(self,saved):
        for name in ('mean','std','coordinate_mass','cmean','cstd','fitted_families'):
            setattr(self,name,saved[name])
    def transform(self,x):
        z=(np.asarray(x,dtype=np.float64)-self.mean)/self.std
        return np.clip(np.where(np.isfinite(z),z,0),-20,20).astype(np.float32)
    def covariates(self,c):
        return np.clip((np.asarray(c,dtype=np.float64)-self.cmean)/self.cstd,-20,20).astype(np.float32)


def validate_rows(rows,bindings):
    fitted=set(bindings['first_fitted_families']); outer=set(bindings['outer_test_families_excluded'])
    seen=set(); families={}
    for role,n,nf in [('train',249,42),('validation',129,22)]:
        if len(rows[role])!=n or len({r['family_id'] for r in rows[role]})!=nf: raise ValueError('Frozen population')
        for r in rows[role]:
            if r['case_id'] in seen or r['historical_robust'] not in ('True','False'): raise ValueError('Case/label')
            seen.add(r['case_id'])
            if r['family_id'] in outer or ((r['family_id'] in fitted)!=(role=='train')): raise ValueError('Split leakage')
            old=families.setdefault(r['family_id'],r['historical_robust'])
            if old!=r['historical_robust']: raise ValueError('Family label conflict')
    if bindings['config']!=CONFIG or len(outer)!=8: raise ValueError('Changed first method/outer scope')


def validate_baseline(rows,value):
    if value['case_ids']!=[r['case_id'] for r in rows]: raise ValueError('Original baseline case order')
    p=value['case_probabilities']; f=value['family_result']
    if len(p)!=len(rows) or any(not math.isfinite(x) or not 0<=x<=1 for x in p): raise ValueError('Original probabilities')
    order=sorted({r['family_id'] for r in rows})
    if f['family_ids']!=order or f['config']!=CONFIG or f['receipt']['best_epoch']!=2: raise ValueError('Original family/method/checkpoint')
    for family,label,prob in zip(order,f['labels'],f['probabilities']):
        ix=[i for i,r in enumerate(rows) if r['family_id']==family]
        if label!=int(rows[ix[0]]['historical_robust']=='True') or abs(prob-np.mean(np.asarray(p)[ix]))>1e-12:
            raise ValueError('Original saved family aggregation')
    return value


def validate_hidden_cache(hidden,rows,bindings):
    expected=dict(first_checkpoint_sha256=bindings['first_checkpoint']['sha256'],
                  scaler_sha256=bindings['scaler_identity_sha256'],first_seed=1143,best_epoch=2)
    if hidden['fc_width']!=24 or hidden['provenance']!=expected: raise ValueError('Hidden provenance/width')
    for role in rows:
        records=hidden['records'][role]
        if len(records)!=len(rows[role]): raise ValueError('Case coverage')
        for r,c in zip(rows[role],records):
            if (c['case_id'],c['family_id'],c['label'],c['source_sha256'],c['split_role'])!=(
                r['case_id'],r['family_id'],int(r['historical_robust']=='True'),r['sha256'],role): raise ValueError('Case identity')
            views=c['views']; ranks=[i for v in views for i in v['selected_ranks']]
            if not 1<=len(views)<=2 or sorted(ranks)!=list(range(len(ranks))) or len(ranks) not in (36,72,108): raise ValueError('Phase coverage')
            if [min(v['selected_ranks']) for v in views]!=sorted(min(v['selected_ranks']) for v in views): raise ValueError('View order')
            for v in views:
                n=len(v['selected_ranks']); vector=np.asarray(v['fc_input24'],dtype=np.float32)
                if v['length']!=n or v['mask']!=[True]*n or len(v['metadata'])!=n or vector.shape!=(24,) or not np.isfinite(vector).all(): raise ValueError('Mask/FC24')
                if abs(v['weight']-n/len(ranks))>1e-12: raise ValueError('Original view mass')
                for rank,meta in zip(v['selected_ranks'],v['metadata']):
                    if rank!=meta['selected_rank'] or not meta['mask'] or meta['role'] not in (0,1,2): raise ValueError('Phase source metadata')
                if not math.isfinite(v['logit']) or not 0<=v['probability']<=1: raise ValueError('View finite')
            if abs(c['probability']-sum(v['weight']*v['probability'] for v in views))>1e-12: raise ValueError('Saved pool')
    return hidden['records']


def extract_fc24(rows,unused,packet,guard):
    """One protected frozen pass; exact final Linear hook, no first fitting/scoring."""
    import ast
    import torch
    from torch import nn
    from torch.nn.utils.rnn import pack_sequence
    from research import phasepair_second_gru__support as io
    guard.require_protected(); guard.cuda_allocation()
    bindings=io.read(packet['input_bindings_path'])
    source=Path(bindings['original_head_source']['path']).read_text(encoding='utf-8')
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='Head')
    scope=dict(nn=nn,pack_sequence=pack_sequence,torch=torch)
    exec(compile(ast.Module(body=[node],type_ignores=[]),bindings['original_head_source']['path'],'exec'),scope)
    saved=torch.load(bindings['first_checkpoint']['path'],map_location='cpu',weights_only=False)
    if saved['fitted_families']!=bindings['first_fitted_families'] or saved['receipt']['best_epoch']!=2: raise ValueError('Checkpoint split/epoch')
    model=scope['Head'](len(saved['mean']),CONFIG); model.load_state_dict(saved['state'],strict=True); model.eval()
    for p in model.parameters(): p.requires_grad_(False); p.grad=None
    if not isinstance(model.linear,nn.Linear) or model.linear.in_features!=24: raise ValueError('Exact FC24')
    guard.cuda_allocation(sum(p.numel()*p.element_size() for p in model.parameters())+128*1024**2); model.to('cuda')
    scale=SavedScale(saved); capture=[]
    handle=model.linear.register_forward_pre_hook(lambda _m,args:capture.append(args[0].detach().clone()))
    hidden=dict(fc_width=24,transform='none_exact_first_final_FC_input',
        provenance=dict(first_checkpoint_sha256=bindings['first_checkpoint']['sha256'],scaler_sha256=bindings['scaler_identity_sha256'],first_seed=1143,best_epoch=2),records={})
    baseline=validate_baseline(rows['validation'],io.read(bindings['baseline']['path']))
    raw={e['path']:e for e in bindings['raw_sources']}; maximum_reconstruction=maximum_pool=0.
    try:
        with torch.no_grad():
            for role,rr in rows.items():
                hidden['records'][role]=[]
                for i,row in enumerate(rr):
                    guard.check(); path=source_path(row,packet['corpus_path'])
                    if io.stamp(path)!=raw[str(path)]['stamp']: raise ValueError('Audited source mutated')
                    x,indices,cov,meta=arrays(row,packet['corpus_path']); capture.clear()
                    guard.cuda_allocation(sum(len(a) for a in indices)*(x.shape[1]+32+16)*4*24+128*1024**2)
                    seq=[torch.from_numpy(scale.transform(x[a])).to('cuda') for a in indices]
                    c=torch.from_numpy(np.stack([scale.covariates(cov)]*len(indices))).to('cuda')
                    logits=model(seq,c)
                    if len(capture)!=1 or capture[0].shape!=(len(indices),24): raise ValueError('Exact hook')
                    vector=capture[0]; rebuilt=nn.functional.linear(vector,model.linear.weight,model.linear.bias).flatten()
                    diff=float((logits-rebuilt).abs().max()); maximum_reconstruction=max(maximum_reconstruction,diff)
                    if diff>1e-6 or not torch.isfinite(vector).all() or not torch.isfinite(logits).all(): raise ValueError('FC reconstruction/finite')
                    p=torch.sigmoid(logits); rebuilt_p=torch.sigmoid(rebuilt)
                    if float((p-rebuilt_p).abs().max())>1e-6: raise ValueError('View probability reconstruction')
                    views=[]
                    for a,logit,prob,vec in zip(indices,logits.cpu().tolist(),p.cpu().tolist(),vector.cpu().tolist()):
                        views.append(dict(selected_ranks=a.tolist(),original_positions=[meta[int(j)]['original_position'] for j in a],
                            length=len(a),mask=[True]*len(a),metadata=[meta[int(j)] for j in a],weight=len(a)/len(x),
                            logit=logit,probability=prob,fc_input24=vec))
                    pooled=sum(v['weight']*v['probability'] for v in views)
                    if role=='validation':
                        delta=abs(pooled-baseline['case_probabilities'][i]); maximum_pool=max(maximum_pool,delta)
                        if delta>1e-6: raise ValueError('Original saved validation pooling differs')
                    hidden['records'][role].append(dict(case_id=row['case_id'],family_id=row['family_id'],label=int(row['historical_robust']=='True'),
                        source_sha256=row['sha256'],split_role=role,fold_id='original42_to_examined22',views=views,probability=pooled))
    finally: handle.remove()
    validate_hidden_cache(hidden,rows,bindings)
    path=io.HERE/'cache24/hidden-views.json'; io.save(path,hidden)
    receipt=dict(status='complete_pending_independent_POST',scientific_fit=False,passes_per_case=1,
        all24_channels_preserved=True,standardization='none',max_FC_reconstruction_difference=maximum_reconstruction,
        max_original_validation_case_pool_difference=maximum_pool,old_per_view_comparison_available=False,
        hidden_file_sha256=io.digest(path),hidden_file_stamp=io.stamp(path))
    io.save(io.HERE/'cache24/receipt.json',receipt); return receipt
