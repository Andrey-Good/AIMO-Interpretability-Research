"""Label-blind equal-size representations; geometry source is already signed-log."""
from __future__ import annotations
import time
import numpy as np
from research.length_removed_support import CACHE, DATA, FREEZE, SOURCE, digest, read, save, snapshot

POSITIONS = 256
BINS = 16
QUANTILES = (.1,.5,.9)

def response_minmax(x):
    low=x.min(0); high=x.max(0); span=high-low
    return np.where(span>1e-8,2*(x-low)/np.maximum(span,1e-8)-1,0).astype(np.float32)

def represent(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or len(x) < 1 or not np.isfinite(x).all():
        raise ValueError('Invalid/nonfinite source sequence')
    # No padding or mask; nearest relative position, deterministic half-up rounding.
    positions = np.floor(np.linspace(0,len(x)-1,POSITIONS)+.5).astype(int)
    fixed = x[positions]
    # Integral token-bin boundaries; for hypothetical T<B repeat nearest token explicitly.
    edges = np.floor(np.linspace(0,len(x),BINS+1)).astype(int)
    bins = []
    for i in range(BINS):
        chunk = x[edges[i]:edges[i+1]]
        if not len(chunk):
            chunk = x[[min(len(x)-1,int((i+.5)*len(x)/BINS))]]
        bins.append(np.r_[chunk.mean(0,dtype=np.float64),chunk.std(0,dtype=np.float64)])
    summary = np.r_[x.mean(0,dtype=np.float64),x.std(0,dtype=np.float64),
                    np.quantile(x,QUANTILES,axis=0).reshape(-1)]
    return fixed, np.asarray(bins,dtype=np.float32), summary.astype(np.float32)

def synthetic_checks():
    x=np.arange(32,dtype=np.float32).reshape(16,2)
    a,b,c=represent(x)
    assert a.shape==(256,2) and b.shape==(16,4) and c.shape==(10,)
    assert np.array_equal(a[0],x[0]) and np.array_equal(a[-1],x[-1])
    assert np.array_equal(b[:,:2],x) and np.all(b[:,2:]==0)
    assert np.allclose(c[:2],x.mean(0)) and np.allclose(c[4:6],np.quantile(x,.1,axis=0))
    for length in (1,4,256,1024):
        a,b,c=represent(np.ones((length,2),np.float32))
        assert a.shape==(256,2) and b.shape==(16,4)
        assert np.all(a==1) and np.all(b[:,:2]==1) and np.all(b[:,2:]==0)
    # A constant sequence gives identical features for every original length.
    assert all(np.array_equal(l,r) for l,r in zip(represent(np.ones((7,2))),represent(np.ones((91,2)))))
    return {'relative_endpoints':True,'bin_mean_std_axes':True,'summary_axes':True,
            'short_sequence_rule':True,'constant_input_independent_of_length':True}

def prepare():
    started=time.monotonic(); frozen=snapshot(); arrays={}; hashes=[]
    buffers={g:{k:[] for k in ('fixed','bins','summary')} for g in ('geometry','output','norm_geometry','norm_output')}
    full_moments={}
    for n,row in enumerate(frozen['rows'],1):
        directory=DATA/row['case_id'].replace(':','__'); meta=read(directory/'meta.json')
        if meta['source_sha256'] != row['sha256'] or meta['generated_tokens'] != int(row['generated_tokens']):
            raise ValueError('Cache source identity mismatch')
        if meta['provenance'].get('do_sample') is not False:
            raise ValueError('Greedy invariant is not established in source metadata')
        for group,name,width in (('geometry','generated.npy',468),('output','output.npy',3)):
            path=directory/name; x=np.load(path,mmap_mode='r')
            if x.shape != (int(row['generated_tokens']),width):
                raise ValueError('Cache width/token schema mismatch')
            hashes.append({'case_id':row['case_id'],'array':name,'sha256':digest(path)})
            values=represent(x)
            for key,value in zip(('fixed','bins','summary'),values):
                buffers[group][key].append(value)
            norm=response_minmax(x)
            for key,value in zip(('fixed','bins','summary'),represent(norm)):
                buffers['norm_'+group][key].append(value)
            for prefix,xx in (('',x),('norm_',norm)):
                full_moments.setdefault(prefix+group+'_mean',[]).append(xx.mean(0,dtype=np.float64))
                full_moments.setdefault(prefix+group+'_second',[]).append(np.mean(xx.astype(np.float64)**2,axis=0))
        if n%40==0:
            print(json_line({'prepared_cases':n,'elapsed_seconds':round(time.monotonic()-started,1)}),flush=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    for group,parts in buffers.items():
        for key,values in parts.items(): arrays[group+'_'+key]=np.stack(values)
    arrays.update({k:np.stack(v) for k,v in full_moments.items()})
    np.savez(CACHE/'prepared.npz',**arrays)
    receipt={'cases':426,'families':72,'input_freeze_sha256':digest(FREEZE),
        'source_extraction_receipt':read(SOURCE/'.runtime/geometry-gru-study-v2/extraction-complete.json'),
        'cache_arrays':hashes,'prepared_sha256':digest(CACHE/'prepared.npz'),
        'prepared_bytes':(CACHE/'prepared.npz').stat().st_size,
        'shapes':{k:list(v.shape) for k,v in arrays.items()},'seconds':time.monotonic()-started,
        'checks':synthetic_checks(),'predictor_fits':0,'predictor_evaluations':0}
    save(CACHE/'preparation-receipt.json',receipt)
    return receipt

def json_line(value):
    import json
    return json.dumps(value)

def load():
    with np.load(CACHE/'prepared.npz') as data:
        return {k:data[k] for k in data.files}

def features(arrays,group,method):
    if method in ('full','normonly'):
        return FullSequences(arrays,group,method=='normonly')
    key={'fixed':'fixed','bins':'bins','summary':'summary','matched':'summary'}[method]
    if group=='combined':
        return np.concatenate([arrays['geometry_'+key],arrays['output_'+key]],axis=-1)
    return arrays[group+'_'+key]

class FullSequences:
    """Read-only source sequences; no truncation/padding or dense corpus duplication."""
    ndim=3
    def __init__(self,arrays,group,normalized=False,indices=None):
        self.arrays=arrays;self.group=group;self.normalized=normalized
        self.rows=snapshot()['rows'];self.indices=list(range(len(self.rows))) if indices is None else list(indices)
    def __len__(self): return len(self.indices)
    def __getitem__(self,index):
        if isinstance(index,(list,np.ndarray)):
            return FullSequences(self.arrays,self.group,self.normalized,[self.indices[int(i)] for i in index])
        row=self.rows[self.indices[int(index)]]
        name='generated.npy' if self.group=='geometry' else 'output.npy'
        x=np.load(DATA/row['case_id'].replace(':','__')/name,mmap_mode='r')
        return response_minmax(x) if self.normalized else x
    def moments(self):
        prefix=('norm_' if self.normalized else '')+self.group
        return self.arrays[prefix+'_mean'][self.indices],self.arrays[prefix+'_second'][self.indices]
