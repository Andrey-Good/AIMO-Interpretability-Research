"""Read stored Q/R/A/G summaries without labels or token resampling.

Geometry coordinates are 36 blocks x 13 channels. h coordinates are the block
output after attention and MLP, before global final norm: 36 x 4096. Means and
raw Welford M2 are distinct fields. Sample variance=M2/(n-1), only n>1.
An empty phase is missing, not a real zero. Both count arrays are audited, then
the identical phase counts enter a head only once. Transform state is fitted
only on the current training families, in phase_summary_predictor.py.
"""
from __future__ import annotations
import csv
import hashlib
import io
import time
from collections import Counter
import h5py
import numpy as np
from research.phase_summary_support import CACHE,CORPUS,FREEZE,STUDY,digest,read,save,snapshot

PHASES=('Q','R','A','G')
CHANNELS=('r2','a2','m2','ra','rm','am','a_plus_m2','h2','u2','ru','uh','rh','h_minus_r2')
FIELDS=('phase_geometry_n','phase_geometry_mean','phase_geometry_m2','phase_h_n','phase_h_mean','phase_h_m2')
def json_scalar(x):
    if isinstance(x,np.ndarray):
        if x.ndim!=0:raise ValueError('JSON metadata must be scalar')
        x=x.item()
    if isinstance(x,bytes):x=x.decode('utf-8')
    return str(x)
def checked(h,name,payload):
    x=np.asarray(h[name]);p=payload[name]
    if list(x.shape)!=p['shape'] or str(x.dtype)!=p['dtype']:
        raise ValueError('Phase payload schema mismatch: '+name)
    if not np.isfinite(x).all() or hashlib.sha256(x.tobytes()).hexdigest()!=p['sha256']:
        raise ValueError('Nonfinite/corrupt phase payload: '+name)
    return x
def prepare():
    import json
    if (CACHE/'budget.json').exists():raise RuntimeError('Preparation cannot overwrite reviewed inputs after first pilot')
    started=time.time();frozen=snapshot();rows=frozen['rows'];CACHE.mkdir(parents=True,exist_ok=True)
    current=list(csv.DictReader(io.StringIO((CORPUS/'ready.csv').read_text(encoding='utf-8-sig'))))
    byid={r['case_id']:r for r in current}
    for r in rows:
        for key in ('family_id','historical_robust','sha256','h5_path','generated_tokens'):
            if byid.get(r['case_id'],{}).get(key)!=r[key]:raise ValueError('Current corpus changed frozen row: '+key)
    arrays={}
    for field in FIELDS:
        width=13 if 'geometry' in field else 4096
        shape=(426,4) if field.endswith('_n') else (426,4,36,width)
        arrays[field]=np.lib.format.open_memmap(CACHE/(field+'.npy'),mode='w+',dtype=np.int64 if field.endswith('_n') else np.float32,shape=shape)
    provenance=[];manifest_hashes=[];prompt_counts=[];phase_status=Counter()
    for i,row in enumerate(rows):
        path=(CORPUS/row['h5_path']).resolve()
        if not path.is_relative_to(CORPUS.resolve()) or not path.exists():raise ValueError('Frozen H5 unavailable')
        if digest(path)!=row['sha256']:raise ValueError('Current whole-H5 SHA differs from frozen source')
        with h5py.File(path,'r') as h:
            manifest_text=json_scalar(h.attrs['manifest']);manifest=json.loads(manifest_text)
            msha=hashlib.sha256(manifest_text.encode()).hexdigest()
            if msha!=json_scalar(h.attrs['manifest_sha256']):raise ValueError('Manifest checksum mismatch')
            if (manifest['case_id']!=row['case_id'] or manifest['family_id']!=row['family_id']
                or manifest['stop_reason']!='eos' or manifest['generated_tokens']!=int(row['generated_tokens'])
                or manifest['geometry_channels']!=13 or manifest['layers']!=list(range(2,36,3))):
                raise ValueError('Frozen case/phase geometry identity mismatch')
            payload=json.loads(json_scalar(h.attrs['payload']));vals={n:checked(h,n,payload) for n in FIELDS}
            n=vals['phase_h_n']
            if n.shape!=(4,) or not np.array_equal(n,vals['phase_geometry_n']) or np.any(n<0):
                raise ValueError('Count disagreement / invalid phase counts')
            for name,x in vals.items():
                expected=(4,) if name.endswith('_n') else (4,468 if 'geometry' in name else 147456)
                if x.shape!=expected:raise ValueError('Invalid 36-block phase summary schema')
                if name.endswith('_m2') and np.min(x)<-1e-5:raise ValueError('Negative Welford M2')
                arrays[name][i]=x.reshape(arrays[name].shape[1:])
            # Counts are audited against stored token masks without recomputing method.
            q=checked(h,'q_mask',payload);roles=checked(h,'generated_roles',payload)
            # Collector removes whitespace-only decoded pieces from R/A/G moments.
            # Sparse manifest layers describe snapshot storage, not summary depth.
            if n[0]!=int(q.sum()) or n[1]>int((roles==1).sum()) or n[2]>int((roles==2).sum()):
                raise ValueError('Phase count / stored masks mismatch')
            if manifest['phase_status']=='confirmed' and n[3]!=0:raise ValueError('Unexpected G for confirmed segmentation')
            prompt_counts.append(int(manifest['prompt_tokens']))
            phase_status[str(manifest.get('phase_status'))]+=1
            provenance.append({k:manifest.get(k) for k in ('collector_sha256','model','do_sample','max_prompt_tokens','max_new_tokens','state_encoding')})
            manifest_hashes.append(dict(case_id=row['case_id'],manifest_sha256=msha,
                frozen_whole_h5_sha256=row['sha256'],six_payload_sha256={n:payload[n]['sha256'] for n in FIELDS}))
        if (i+1)%40==0:print('checked phase summaries',i+1,flush=True)
    for a in arrays.values():a.flush()
    np.save(CACHE/'prompt_counts.npy',np.array(prompt_counts,dtype=np.int64))
    paths=[CACHE/(n+'.npy') for n in FIELDS]+[CACHE/'prompt_counts.npy']
    receipt=dict(status='prepared_no_scientific_fit',cases=426,families=72,current_ready_cases=len(current),
        current_extra_cases=sorted(set(byid)-{r['case_id'] for r in rows}),input_freeze_sha256=digest(FREEZE),
        outer_folds_unchanged=True,family_balance=Counter(frozen['family_labels'].values()),
        phase_counts_equal=True,phase_status=dict(phase_status),provenance=provenance,
        source_checks=manifest_hashes,array_sha256={p.name:digest(p) for p in paths},
        check_scope='Current complete H5 SHA equals original frozen source for all426; current manifest plus six summary payloads and Q/roles also separately checksummed',
        missing_per_phase={p:int((arrays['phase_h_n'][:,i]==0).sum()) for i,p in enumerate(PHASES)},
        variance_undefined_per_phase={p:int((arrays['phase_h_n'][:,i]<=1).sum()) for i,p in enumerate(PHASES)},
        seconds=time.time()-started,cache_bytes=sum(p.stat().st_size for p in paths))
    save(CACHE/'preparation-receipt.json',receipt);return receipt

class View:
    """Lazy case tensor [retained blocks, phases x requested statistics x channels]."""
    def __init__(self,rows,config):
        self.rows=rows;self.config=config
        self.phases=np.array(config.get('phases',[0,1,2,3]),dtype=int)
        self.blocks=np.array(config.get('blocks',list(range(36))),dtype=int)
        self.arrays={n:np.load(CACHE/(n+'.npy'),mmap_mode='r') for n in FIELDS}
        self.prompt=np.load(CACHE/'prompt_counts.npy',mmap_mode='r')
        self.log_arrays={}
        if (CACHE/'fixed-log-cache-receipt.json').exists():
            for group in ('geometry','h'):
                for stat in ('mean','m2','variance'):
                    self.log_arrays[group,stat]=np.load(CACHE/'fixed-log-cache'/(group+'_'+stat+'.npy'),mmap_mode='r')
    def tensor(self,index):
        n=self.arrays['phase_h_n'][index][self.phases];parts=[]
        if self.config['group']=='counts':return np.zeros((len(self.blocks),1),np.float32)
        for group in ('geometry','h'):
            if self.config['group'] not in (group,'joint'):continue
            mean=self.arrays['phase_'+group+'_mean'][index][self.phases][:,self.blocks,:].copy()
            m2=self.arrays['phase_'+group+'_m2'][index][self.phases][:,self.blocks,:].copy()
            stats=self.config['stats']
            if stats in ('raw','meanvar','mean'):
                mean[n==0]=np.nan;parts.append(mean)
            if stats in ('raw','m2'):
                m2[n==0]=np.nan;parts.append(m2)
            if stats in ('meanvar','variance'):
                variance=m2.astype(np.float64)/np.maximum(n-1,1)[:,None,None]
                variance[n<=1]=np.nan;parts.append(variance.astype(np.float32))
        # Fixed signed log is applied to every valid coordinate before train-only scaling.
        return np.concatenate([np.moveaxis(p,0,1).reshape(len(self.blocks),-1) for p in parts],axis=1)
    def logged_tensor(self,index):
        if not self.log_arrays or self.config['group']=='counts':
            raw=self.tensor(index);return np.sign(raw)*np.log1p(np.abs(raw.astype(np.float64)))
        stats={'raw':['mean','m2'],'meanvar':['mean','variance'],'mean':['mean'],'variance':['variance'],'m2':['m2']}[self.config['stats']]
        parts=[]
        for group in ('geometry','h'):
            if self.config['group'] not in (group,'joint'):continue
            for stat in stats:
                p=self.log_arrays[group,stat][index][self.phases][:,self.blocks,:]
                parts.append(np.moveaxis(p,0,1).reshape(len(self.blocks),-1))
        return np.concatenate(parts,axis=1)
    def covariates(self,index):
        n=self.arrays['phase_h_n'][index].astype(np.float64)
        length=np.array([self.prompt[index],int(self.rows[index]['generated_tokens'])],np.float64)
        basic=np.log1p(length)
        if self.config['covariates']=='length':return basic
        mask=np.r_[n==0,n<=1].astype(float)
        if self.config['covariates']=='counts':return np.r_[basic,np.log1p(n),mask]
        if self.config['covariates']=='missing':return mask
        if self.config['covariates']=='none':return np.empty(0,np.float64)
        raise ValueError('Unknown covariates')
    def __len__(self):return len(self.rows)
def prepare_fixed_logs():
    """Fixed arithmetic only, no labels: identical FP64 signed log cached once."""
    import shutil
    directory=CACHE/'fixed-log-cache';directory.mkdir(exist_ok=True)
    # Six GB of derived caches; keep at least8GiB free and no unrelated cleanup.
    needed=426*4*36*(4096+13)*3*8
    if shutil.disk_usage(CACHE).free<needed+8*1024**3:raise RuntimeError('Insufficient disk for exact fixed-log cache plus8GiB reserve')
    receipt=read(CACHE/'preparation-receipt.json')
    for name,sha in receipt['array_sha256'].items():
        if digest(CACHE/name)!=sha:raise ValueError('Prepared phase source changed before fixed log cache')
    n=np.load(CACHE/'phase_h_n.npy',mmap_mode='r');outputs=[];started=time.time()
    for group,width in (('geometry',13),('h',4096)):
        mean=np.load(CACHE/('phase_'+group+'_mean.npy'),mmap_mode='r')
        m2=np.load(CACHE/('phase_'+group+'_m2.npy'),mmap_mode='r')
        for stat in ('mean','m2','variance'):
            path=directory/(group+'_'+stat+'.npy');out=np.lib.format.open_memmap(path,mode='w+',dtype=np.float64,shape=(426,4,36,width))
            for i in range(426):
                raw=(mean[i].copy() if stat=='mean' else m2[i].copy())
                if stat=='variance':raw=(raw.astype(np.float64)/np.maximum(n[i]-1,1)[:,None,None]).astype(np.float32)
                raw[n[i]<=(1 if stat=='variance' else 0)]=np.nan
                out[i]=np.sign(raw)*np.log1p(np.abs(raw.astype(np.float64)))
            out.flush();outputs.append(path)
    result=dict(status='fixed_label_blind_arithmetic_cache',scientific_fits=0,preparation_receipt_sha256=digest(CACHE/'preparation-receipt.json'),
        arrays_sha256={p.name:digest(p) for p in outputs},bytes=sum(p.stat().st_size for p in outputs),
        seconds=time.time()-started,definition='FP64 signed log of the exact original FP32 means/M2/sample-variance after missing masks; no scaler, labels, projection or feature selection')
    save(CACHE/'fixed-log-cache-receipt.json',result);return result
def synthetic_checks():
    import json
    assert json.loads(json_scalar(np.array('{"x":1}')))['x']==1
    m2=np.array([0,0,6],float);n=np.array([0,1,3])
    v=m2/np.maximum(n-1,1);v[n<=1]=np.nan
    assert np.isnan(v[:2]).all() and v[2]==3
    return dict(metadata_numpy_scalar=True,sample_variance_manual_example=True,missing_not_zero=True,scientific_fits=0)
