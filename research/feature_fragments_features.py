"""Complete position coverage; raw saved h and phase averages remain distinct."""
from __future__ import annotations
from collections import Counter
import hashlib
import json
import time
import h5py
import numpy as np
from research.feature_fragments__support import CACHE,SOURCE,FREEZE,FREEZE_SHA,PRIOR,case_dir,digest,read,save,snapshot,stamp

PHASES=('Q','R','A','G_unsegmented')
LAYERS=(2,5,8,11,14,17,20,23,26,29,32,35)
FIELDS=('generated_ids','output_metrics','generated_geometry','sparse_positions','sparse_selection_roles',
    'sparse_h_fp16','anchor_positions','anchor_present','anchors_h_fp16','phase_h_n','phase_h_mean',
    'phase_h_m2','phase_geometry_n','phase_geometry_mean','phase_geometry_m2','q_mask','service_mask','generated_roles')

def view_indices(n,k,mode):
    if n<1 or (k is not None and k<1): raise ValueError('Invalid position count/max length')
    if mode=='whole': return [np.arange(n)]
    m=(n+k-1)//k
    if mode=='contiguous': return [np.arange(j*k,min(n,(j+1)*k)) for j in range(m)]
    if mode=='interleaved': return [np.arange(j,n,m) for j in range(m)]
    raise ValueError(mode)

def grouped_indices(n,groups,mode):
    # A number of views, useful for only32 sparse frames. No duplicate/remainder loss.
    if groups<1 or groups>n: raise ValueError('Group count outside valid positions')
    if mode=='contiguous': return [x for x in np.array_split(np.arange(n),groups) if len(x)]
    if mode=='interleaved': return [np.arange(j,n,groups) for j in range(groups)]
    raise ValueError(mode)

def fp16_bits(x):
    if x.dtype!=np.dtype('<u2'): raise ValueError('Native little-endian uint16 FP16 bits required')
    y=np.ascontiguousarray(x).view('<f2').astype(np.float32)
    if not np.isfinite(y).all(): raise ValueError('Nonfinite decoded h')
    return y

def signed_log(x): return (np.sign(x)*np.log1p(np.abs(np.asarray(x,dtype=np.float64)))).astype(np.float32)
def paths_for(row,config):
    if config['source'] in ('output','geometry'):
        return [case_dir(row)/('output.npy' if config['source']=='output' else 'generated.npy')]
    return [SOURCE/row['h5_path']]

def arrays(row,config):
    """Return complete valid positions, optional explicit phase partitions and masks."""
    source=config['source']
    if source in ('output','geometry'):
        x=np.load(paths_for(row,config)[0],mmap_mode='r')
        if x.shape!=(int(row['generated_tokens']),3 if source=='output' else 468): raise ValueError('Token cache axes changed')
        return x,None,np.zeros(8,dtype=np.float32)
    with h5py.File(SOURCE/row['h5_path'],'r') as h:
        n=h['phase_h_n'][:];cov=np.r_[n==0,n<=1].astype(np.float32)
        if source=='sparse':
            x=fp16_bits(h['sparse_h_fp16'][:]).reshape(len(h['sparse_positions']),-1)
            return signed_log(x),None,np.zeros(8,dtype=np.float32)
        if source=='anchors':
            present=h['anchor_present'][:].astype(bool)
            ids=np.flatnonzero(present)
            if not len(ids): raise ValueError('Case without any valid saved anchor')
            x=signed_log(fp16_bits(h['anchors_h_fp16'][:])[ids].reshape(len(ids),-1))
            partitions=[[int(np.flatnonzero(ids==a)[0]) for a in group if a in ids] for group in config['partitions']]
            return x,[np.array(g,dtype=int) for g in partitions if g],np.zeros(8,dtype=np.float32)
        if source in ('phase','phase_q_historical'):
            mean=h['phase_h_mean'][:].reshape(4,36,4096)
            m2=h['phase_h_m2'][:].reshape(4,36,4096)
            selected=[0] if source=='phase_q_historical' else [p for p in range(4) if n[p]>0]
            chunks=[]
            for p in selected:
                variance=(m2[p].astype(np.float64)/max(int(n[p])-1,1)).astype(np.float32)
                if n[p]<=1: variance[:]=np.nan
                raw=np.concatenate((mean[p],variance),axis=1)
                chunks.append(signed_log(raw))
            x=np.concatenate(chunks)
            # Each saved block summary has unit mass; no pretend token replication.
            mapping={p:np.arange(i*36,(i+1)*36) for i,p in enumerate(selected)}
            partitions=[[a for p in group if p in mapping for a in mapping[p]] for group in config['partitions']]
            return x,[np.array(g,dtype=int) for g in partitions if g],cov
    raise ValueError(source)

def views(row,config):
    x,partitions,cov=arrays(row,config)
    if partitions is None:
        partitions=(grouped_indices(len(x),config['groups'],config['mode']) if config.get('groups')
            else view_indices(len(x),config.get('k'),config['mode']))
    flat=np.concatenate(partitions)
    if not np.array_equal(np.sort(flat),np.arange(len(x))): raise ValueError('Coverage/overlap contract violated')
    return x,partitions,cov

class Scale:
    """Train-only equal family -> case -> all valid source positions moments.

    Missing summary coordinates are excluded from moments and imputed to zero
    after scaling. Eight explicit phase validity masks have a separate scaler.
    """
    def fit(self,rows,config,guard=None):
        counts=Counter(r['family_id'] for r in rows); total=len(counts)
        width=arrays(rows[0],config)[0].shape[1]
        mean=np.zeros(width,dtype=np.float64);m2=np.zeros(width,dtype=np.float64);mass=np.zeros(width)
        cmean=np.zeros(8,dtype=np.float64);cm2=np.zeros(8,dtype=np.float64);cmass=0.
        for r in rows:
            if guard: guard.check(paths_for(r,config))
            x,_,c=arrays(r,config); w=1/total/counts[r['family_id']]
            x=np.asarray(x,dtype=np.float64);valid=np.isfinite(x);denom=valid.sum(0)
            good=denom>0
            # Shift before summing and form central moments, never E[x²]-E[x]².
            anchor=x[np.argmax(valid,axis=0),np.arange(width)]
            anchor=np.where(good,anchor,0.)
            local_mean=anchor+np.divide(np.where(valid,x-anchor,0.).sum(0),denom,out=np.zeros(width),where=good)
            local_var=np.divide((np.where(valid,x-local_mean,0.)**2).sum(0),denom,out=np.zeros(width),where=good)
            delta=local_mean[good]-mean[good];combined=mass[good]+w
            m2[good]+=w*local_var[good]+delta**2*mass[good]*w/combined
            mean[good]+=delta*w/combined;mass[good]=combined
            c=np.asarray(c,dtype=np.float64);cdelta=c-cmean;combined_c=cmass+w
            cmean+=cdelta*w/combined_c;cm2+=w*cdelta*(c-cmean);cmass=combined_c
        self.mean=mean
        variance=np.divide(m2,mass,out=np.zeros(width),where=mass>0)
        self.std=np.maximum(np.sqrt(np.maximum(variance,0)),1e-6)
        self.cmean=cmean;self.cstd=np.maximum(np.sqrt(np.maximum(cm2/cmass,0)),1e-6)
        self.fitted_families=sorted(counts);return self
    def transform(self,x):
        y=(np.asarray(x,dtype=np.float64)-self.mean)/self.std
        y=np.where(np.isfinite(y),y,0)
        # Historical phase-Q comparator uses this clipping too; common to all heads.
        return np.clip(y,-20,20).astype(np.float32)
    def covariates(self,c): return np.clip((np.asarray(c,dtype=np.float64)-self.cmean)/self.cstd,-20,20).astype(np.float32)

def audit():
    if (CACHE/'budget.json').exists(): raise RuntimeError('Preparation after budget anchor forbidden')
    d=snapshot();began=time.monotonic();files=[];cases=[];presence=Counter();schemas=Counter()
    for i,r in enumerate(d['rows']):
        path=(SOURCE/r['h5_path']).resolve()
        if not path.is_relative_to(SOURCE.resolve()) or digest(path)!=r['sha256']: raise ValueError('Whole source SHA mismatch')
        files.append(dict(path=str(path),sha256=r['sha256'],stamp=stamp(path)))
        with h5py.File(path,'r') as h:
            text=str(h.attrs['manifest']);m=json.loads(text);payload=json.loads(h.attrs['payload'])
            if hashlib.sha256(text.encode()).hexdigest()!=h.attrs['manifest_sha256']: raise ValueError('Manifest SHA')
            if (m['case_id']!=r['case_id'] or m['family_id']!=r['family_id'] or m['stop_reason']!='eos'
                or m['generated_tokens']!=int(r['generated_tokens']) or m['phase_status']!='confirmed'
                or m['model']['model']!='deepseek-ai/DeepSeek-R1-0528-Qwen3-8B'): raise ValueError('Identity/EOS/model/phase status')
            if tuple(m['layers'])!=LAYERS or m['state_encoding']!='little-endian uint16 native fp16 bits': raise ValueError('Saved h encoding/layers')
            hashes={}
            for field in FIELDS:
                ds=h[field]; expected=payload[field]
                if list(ds.shape)!=expected['shape'] or str(ds.dtype)!=expected['dtype']: raise ValueError('Payload schema '+field)
                sha=hashlib.sha256()
                for start in range(0,len(ds),256):
                    x=ds[start:start+256];sha.update(x.tobytes())
                    if not np.isfinite(x).all(): raise ValueError('Nonfinite '+field)
                    if field.endswith('_fp16'): fp16_bits(x)
                if sha.hexdigest()!=expected['sha256']: raise ValueError('Payload SHA '+field)
                hashes[field]=sha.hexdigest()
            n=h['phase_h_n'][:]
            if not np.array_equal(n,h['phase_geometry_n'][:]) or np.any(n<0): raise ValueError('Phase count axes')
            if n[0]!=h['q_mask'][:].sum(): raise ValueError('Q count mismatch')
            if any(h[f].shape!=(4,147456) for f in ('phase_h_mean','phase_h_m2')): raise ValueError('Phase block axes')
            if np.any(h['phase_h_m2'][:]<-1e-5): raise ValueError('Invalid Welford M2')
            sp=h['sparse_positions'][:]; ap=h['anchor_positions'][:]; present=h['anchor_present'][:]
            qpos=np.flatnonzero(h['q_mask'][:])
            if (not len(qpos) or ap[0]!=qpos[-1] or ap[1]!=len(h['prompt_ids'])-1
                or not np.array_equal(present[:2],[1,1])
                or bool(present[2])!=bool(len(sp))
                or (len(sp) and ap[2]!=sp[-1]) or (not len(sp) and ap[2]!=-1)):
                raise ValueError('Anchor identity/presence/position semantics')
            if not 1<=len(sp)<=32 or not np.all(np.diff(sp)>0) or np.any(sp<0) or np.any(sp>=int(r['generated_tokens'])): raise ValueError('Sparse order/coverage')
            if h['sparse_h_fp16'].shape!=(len(sp),12,4096) or h['anchors_h_fp16'].shape!=(3,36,4096): raise ValueError('Saved h axes')
            for p in np.flatnonzero(n>0): presence[PHASES[p]]+=1
            for filename,field,width in [('output.npy','output_metrics',3),('generated.npy','generated_geometry',468)]:
                cp=case_dir(r)/filename;cache=np.load(cp,mmap_mode='r')
                if cache.shape!=(int(r['generated_tokens']),width): raise ValueError('Cache shape')
                for start in range(0,len(cache),256):
                    raw=h[field][start:start+256]
                    expected=raw[:,:3] if field=='output_metrics' else signed_log(raw).reshape(len(raw),468)
                    if not np.array_equal(cache[start:start+len(raw)],expected): raise ValueError('Cache/source values differ')
                files.append(dict(path=str(cp.resolve()),sha256=digest(cp),stamp=stamp(cp)))
            schemas[str(tuple(n>0))]+=1
            cases.append(dict(case_id=r['case_id'],phase_counts=n.tolist(),phase_mean_valid=(n>0).tolist(),
                phase_variance_valid=(n>1).tolist(),sparse_positions=sp.tolist(),sparse_frames=len(sp),
                sparse_roles=h['sparse_selection_roles'][:].tolist(),anchor_positions=ap.tolist(),anchor_present=present.tolist(),
                payload_sha256=hashes,manifest_sha256=str(h.attrs['manifest_sha256']),source_sha256=r['sha256']))
        if (i+1)%40==0: print('Source audit',i+1,'/426',flush=True)
    files.append(dict(path=str(FREEZE.resolve()),sha256=FREEZE_SHA,stamp=stamp(FREEZE)))
    receipt=dict(status='CPU_prepared_zero_fits',cases=426,families=72,source_checks=cases,files=files,
        phase_names=list(PHASES),phase_presence_cases=dict(presence),phase_validity_patterns=dict(schemas),
        full_answer_h_available=False,phase_h_axes='phase4, block36, hidden4096; mean and sample variance',
        sparse_layers=list(LAYERS),sparse_encoding='native uint16 little-endian FP16 bits',
        phase_summary_units='one saved block summary per valid phase, not a token activation',
        anchor_identities=['last question token in prompt','last token of rendered prompt','last content token in generation'],
        anchor_index_axes=['prompt','prompt','generated'],
        phase_identities=['prompt Q fully contained question tokens','R content before confirmed think end',
            'A content after confirmed think end','fallback generated content when phase boundary unconfirmed'],
        source_averaging='Saved phase means/M2 already summarize collector content positions; no new token filters applied',
        generated_tokens=d['generated_tokens'],seconds=time.monotonic()-began,scientific_fits=0)
    save(CACHE/'preparation-receipt.json',receipt);return receipt

def audit_additional_semantics(receipt):
    """Incremental metadata/mask audit; reuse immutable whole/source byte hashes.

    Adds source identities and small mask payload checks without re-reading the
    previously verified multi-GB h/geometry arrays or copying any arrays.
    """
    for entry in receipt['files']:
        if stamp(entry['path'])!=entry['stamp']: raise RuntimeError('Mutation since whole source audit')
    d=snapshot();byid={r['case_id']:r for r in receipt['source_checks']}
    for row in d['rows']:
        with h5py.File(SOURCE/row['h5_path'],'r') as h:
            m=json.loads(h.attrs['manifest']);payload=json.loads(h.attrs['payload'])
            if (m['generated_tokens']!=int(row['generated_tokens']) or m['phase_status']!='confirmed'
                or m['model']['model']!='deepseek-ai/DeepSeek-R1-0528-Qwen3-8B'):
                raise ValueError('Source model/generation/phase identity')
            qpos=np.flatnonzero(h['q_mask'][:]);ap=h['anchor_positions'][:];sp=h['sparse_positions'][:]
            if not len(qpos) or ap[0]!=qpos[-1] or ap[1]!=len(h['prompt_ids'])-1 or ap[2]!=sp[-1]: raise ValueError('Source anchor identity')
            if not np.array_equal(h['anchor_present'][:],[1,1,1]): raise ValueError('Anchor presence decision needed')
            for field in ('service_mask','generated_roles'):
                x=h[field][:];expected=payload[field]
                if x.shape!=(int(row['generated_tokens']),) or list(x.shape)!=expected['shape'] or str(x.dtype)!=expected['dtype']:
                    raise ValueError('Token mask axis')
                sha=hashlib.sha256(x.tobytes()).hexdigest()
                if sha!=expected['sha256']: raise ValueError('Mask payload SHA')
                byid[row['case_id']]['payload_sha256'][field]=sha
    receipt.update(anchor_identities=['last question token in prompt','last token of rendered prompt','last selected content token in generation'],
        anchor_index_axes=['prompt','prompt','generated'],anchor_presence_cases=[426,426,426],
        phase_identities=['prompt Q fully contained question tokens','R content before confirmed think end',
            'A content after confirmed think end','fallback generated content when phase boundary unconfirmed'],
        source_averaging='Saved phase means/M2 already summarize collector content positions; no new token filters applied',
        incremental_semantics_verified=True,incremental_semantics_no_large_payload_rehash=True)
    save(CACHE/'preparation-receipt.json',receipt);return receipt
