"""Exact stored FP16 vectors; no invented positions, averaging or resampling.

Anchors: condition-last, prompt-last, generated-content-last, 36 layers.
Sparse: sorted stored content positions, 12 layers 2,5,...,35; selection bits
1/2/4 mean first8/hash16/last8 and may overlap. Padding has a separate mask.
"""
from __future__ import annotations
import csv,hashlib,io,json,time
from collections import Counter
import h5py,numpy as np
from research.saved_vectors_support import CACHE,CORPUS,PRIOR,digest,save,snapshot
FIELDS=('anchor_positions','anchor_present','anchors_h_fp16','sparse_positions','sparse_selection_roles','sparse_h_fp16')
def scalar(x):return x.decode() if isinstance(x,bytes) else str(x)
def checked(h,name,payload):
    x=np.asarray(h[name]);p=payload[name]
    if list(x.shape)!=p['shape'] or str(x.dtype)!=p['dtype'] or hashlib.sha256(x.tobytes()).hexdigest()!=p['sha256']:raise ValueError('Invalid payload '+name)
    return x
def decode(bits):
    if bits.dtype!=np.dtype('<u2'):raise ValueError('Expected little-endian uint16 native FP16 bits')
    return bits.view('<f2')
def prepare():
    if (CACHE/'budget.json').exists():raise RuntimeError('Inputs cannot be overwritten after pilot')
    started=time.time();d=snapshot();rows=d['rows'];CACHE.mkdir(parents=True,exist_ok=True)
    current=list(csv.DictReader(io.StringIO((CORPUS/'ready.csv').read_text(encoding='utf-8-sig'))));byid={r['case_id']:r for r in current}
    arrays={name:np.lib.format.open_memmap(CACHE/(name+'.npy'),mode='w+',dtype=dtype,shape=shape) for name,dtype,shape in (
        ('anchors','<u2',(426,3,36,4096)),('sparse','<u2',(426,32,12,4096)),
        ('anchor_positions','<i4',(426,3)),('anchor_present','u1',(426,3)),
        ('sparse_positions','<i4',(426,32)),('selection_roles','u1',(426,32)),('sparse_count','<i4',(426,)),('prompt_count','<i4',(426,)))}
    arrays['sparse_positions'][:]=-1;arrays['sparse'][:]=0;arrays['selection_roles'][:]=0
    sources=[];counts=Counter();encodings=Counter();selection=Counter()
    for i,r in enumerate(rows):
        for key in ('family_id','historical_robust','sha256','h5_path','generated_tokens'):
            if byid.get(r['case_id'],{}).get(key)!=r[key]:raise ValueError('Frozen cohort mismatch '+key)
        path=(CORPUS/r['h5_path']).resolve()
        if not path.is_relative_to(CORPUS.resolve()) or digest(path)!=r['sha256']:raise ValueError('Whole H5 source SHA changed')
        with h5py.File(path,'r') as h:
            mt=scalar(h.attrs['manifest']);m=json.loads(mt);payload=json.loads(scalar(h.attrs['payload']))
            if hashlib.sha256(mt.encode()).hexdigest()!=scalar(h.attrs['manifest_sha256']):raise ValueError('Manifest hash')
            if m['case_id']!=r['case_id'] or m['family_id']!=r['family_id'] or m['stop_reason']!='eos' or m['layers']!=list(range(2,36,3)):raise ValueError('Source identity/layers')
            if m['state_encoding']!='little-endian uint16 native fp16 bits' or m['state_dtype']!='torch.float16':raise ValueError('Unreviewed encoding')
            v={n:checked(h,n,payload) for n in FIELDS};ap=v['anchor_positions'];present=v['anchor_present'];sp=v['sparse_positions'];roles=v['sparse_selection_roles'];n=len(sp)
            if v['anchors_h_fp16'].shape!=(3,36,4096) or v['sparse_h_fp16'].shape!=(n,12,4096) or not 0<=n<=32:raise ValueError('Vector shapes')
            if ap.shape!=(3,) or present.shape!=(3,) or roles.shape!=(n,) or not np.isin(present,[0,1]).all():raise ValueError('Mask shapes')
            q=checked(h,'q_mask',payload);service=checked(h,'service_mask',payload)
            if len(q)!=m['prompt_tokens'] or len(service)!=int(r['generated_tokens']):raise ValueError('Token axis lengths')
            qpos=np.flatnonzero(q);content_count=int(checked(h,'phase_h_n',payload)[1:].sum())
            if not len(qpos) or present[:2].tolist()!=[1,1] or ap[0]!=qpos[-1] or ap[1]!=len(q)-1:raise ValueError('Prompt anchors')
            if present[2]!=bool(content_count) or ap[2]!=(sp[-1] if n else -1):raise ValueError('Generated anchor')
            if (n and (np.any(np.diff(sp)<=0) or np.any(sp<0) or np.any(sp>=len(service)) or np.any(service[sp]!=0))) or not np.isin(roles,range(1,8)).all():raise ValueError('Sparse stored positions/selection bits')
            # Whitespace-only pieces are excluded by the collector but are not
            # service tokens. Check stored selection counts/order, without
            # pretending service_mask reconstructs the full content universe.
            if ({int(p) for p,b in zip(sp,roles) if b&1}!=set(sp[:min(8,content_count)]) or
                {int(p) for p,b in zip(sp,roles) if b&4}!=set(sp[-min(8,content_count):]) or
                sum(bool(b&2) for b in roles)!=min(16,content_count)):raise ValueError('Stored selection provenance')
            for field in ('anchors_h_fp16','sparse_h_fp16'):
                floats=decode(v[field])
                if not np.isfinite(floats).all():raise ValueError('Nonfinite decoded FP16')
            if np.any(v['anchors_h_fp16'][present==0]!=0):raise ValueError('Missing anchor placeholder is not zero')
            arrays['anchors'][i]=v['anchors_h_fp16'];arrays['sparse'][i,:n]=v['sparse_h_fp16'];arrays['anchor_positions'][i]=ap;arrays['anchor_present'][i]=present
            arrays['sparse_positions'][i,:n]=sp;arrays['selection_roles'][i,:n]=roles;arrays['sparse_count'][i]=n;arrays['prompt_count'][i]=len(q)
            counts[n]+=1;encodings[m['state_encoding']]+=1;selection[m['selection_algorithm']]+=1
            sources.append(dict(case_id=r['case_id'],whole_h5_sha256=r['sha256'],manifest_sha256=scalar(h.attrs['manifest_sha256']),payload_sha256={k:payload[k]['sha256'] for k in FIELDS}))
        if (i+1)%40==0:print('audited stored vectors',i+1,flush=True)
    for a in arrays.values():a.flush()
    paths=[CACHE/(n+'.npy') for n in arrays]
    receipt=dict(status='prepared_zero_scientific_fits',cases=426,families=72,current_ready_cases=len(current),extra_cases_excluded=sorted(set(byid)-{r['case_id'] for r in rows}),
        source_checks=sources,sparse_count_distribution=dict(counts),encodings=dict(encodings),selection_algorithms=dict(selection),
        anchor_coverage=np.asarray(arrays['anchor_present']).sum(0).tolist(),array_sha256={p.name:digest(p) for p in paths},cache_bytes=sum(p.stat().st_size for p in paths),seconds=time.time()-started,
        readonly_phase_cache=str(PRIOR),semantics='uint16.view(<f2), no numeric cast; original stored sparse positions, masks and all layers retained',scientific_fits=0)
    save(CACHE/'preparation-receipt.json',receipt);return receipt
class View:
    def __init__(self,rows,cfg):
        self.rows=rows;self.config=cfg
        self.a={n:np.load(CACHE/(n+'.npy'),mmap_mode='r') for n in ('anchors','sparse','anchor_positions','anchor_present','sparse_positions','selection_roles','sparse_count','prompt_count')}
        self.counts=np.load(PRIOR/'phase_h_n.npy',mmap_mode='r')
    def vectors(self,i,kind):return decode(self.a[kind][i]).astype(np.float32)
    def mask(self,i,kind):return self.a['anchor_present'][i].astype(bool) if kind=='anchors' else np.arange(32)<self.a['sparse_count'][i]
    def metadata(self,i,kind):
        if kind=='anchors':
            p=self.a['anchor_positions'][i].astype(float);valid=self.mask(i,kind)
            lengths=np.array([self.a['prompt_count'][i],self.a['prompt_count'][i],int(self.rows[i]['generated_tokens'])])
            return np.c_[np.eye(3),np.log1p(np.maximum(p,0)),np.maximum(p,0)/np.maximum(lengths-1,1),valid].astype(np.float32)
        p=self.a['sparse_positions'][i].astype(float);bits=self.a['selection_roles'][i]
        return np.c_[np.log1p(np.maximum(p,0)),np.maximum(p,0)/max(int(self.rows[i]['generated_tokens'])-1,1),(bits&1)>0,(bits&2)>0,(bits&4)>0].astype(np.float32)
    def covariates(self,i):
        n=self.counts[i].astype(float)
        return np.r_[np.log1p([self.a['prompt_count'][i],int(self.rows[i]['generated_tokens']),self.a['sparse_count'][i]]),np.log1p(n),n==0,n<=1,self.a['anchor_present'][i]].astype(np.float32)
