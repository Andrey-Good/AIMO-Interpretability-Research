"""Read-only reuse of accepted phase arrays; no extraction or cache writer."""
from __future__ import annotations
import numpy as np
from research.phase_adaptive_support import DATA_CACHE as CACHE
PHASES=('Q','R','A','G')
CHANNELS=('r2','a2','m2','ra','rm','am','a_plus_m2','h2','u2','ru','uh','rh','h_minus_r2')
FIELDS=('phase_geometry_n','phase_geometry_mean','phase_geometry_m2','phase_h_n','phase_h_mean','phase_h_m2')
def json_scalar(x):
    if isinstance(x,np.ndarray):
        if x.ndim!=0:raise ValueError('JSON metadata must be scalar')
        x=x.item()
    if isinstance(x,bytes):x=x.decode('utf-8')
    return str(x)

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

def synthetic_checks():
    import json
    assert json.loads(json_scalar(np.array('{"x":1}')))['x']==1
    m2=np.array([0,0,6],float);n=np.array([0,1,3])
    v=m2/np.maximum(n-1,1);v[n<=1]=np.nan
    assert np.isnan(v[:2]).all() and v[2]==3
    return dict(metadata_numpy_scalar=True,sample_variance_manual_example=True,missing_not_zero=True,scientific_fits=0)
