"""All saved positions; phase block summaries never become token trajectories.

The accepted ancestor's loader and stable float64 train-only scaler are reused
by explicit source lineage. No raw cache is copied or silently re-filtered.
"""
from collections import Counter
import numpy as np
from research.feature_fragments_features import (
    arrays,Scale as AncestorScale,paths_for,view_indices,grouped_indices,PHASES,fp16_bits)

class Scale(AncestorScale):
    """Stable float64 central moments with explicit valid-coordinate position mass."""
    def fit(self,rows,config,guard=None):
        counts=Counter(r['family_id'] for r in rows);total=len(counts)
        width=arrays(rows[0],config)[0].shape[1]
        mean=np.zeros(width,dtype=np.float64);m2=np.zeros(width);mass=np.zeros(width)
        cmean=np.zeros(8,dtype=np.float64);cm2=np.zeros(8);cmass=0.
        for row in rows:
            if guard:guard.check(paths_for(row,config))
            x,_,c=arrays(row,config);x=np.asarray(x,dtype=np.float64)
            w=1/total/counts[row['family_id']];valid=np.isfinite(x);denom=valid.sum(0);good=denom>0
            anchor=np.where(good,x[np.argmax(valid,axis=0),np.arange(width)],0.)
            local_mean=anchor+np.divide(np.where(valid,x-anchor,0.).sum(0),denom,out=np.zeros(width),where=good)
            local_var=np.divide((np.where(valid,x-local_mean,0.)**2).sum(0),denom,out=np.zeros(width),where=good)
            coordinate_mass=w*denom[good]/len(x);combined=mass[good]+coordinate_mass
            delta=local_mean[good]-mean[good]
            m2[good]+=coordinate_mass*local_var[good]+delta**2*mass[good]*coordinate_mass/combined
            mean[good]+=delta*coordinate_mass/combined;mass[good]=combined
            c=np.asarray(c,dtype=np.float64);cdelta=c-cmean;combined_c=cmass+w
            cmean+=cdelta*w/combined_c;cm2+=w*cdelta*(c-cmean);cmass=combined_c
        self.mean=mean;variance=np.divide(m2,mass,out=np.zeros(width),where=mass>0)
        self.std=np.maximum(np.sqrt(np.maximum(variance,0)),1e-6)
        self.coordinate_mass=mass;self.cmean=cmean;self.cstd=np.maximum(np.sqrt(np.maximum(cm2/cmass,0)),1e-6)
        self.fitted_families=sorted(counts);return self

def views(row,config):
    x,partitions,cov=arrays(row,config)
    if config.get('k') is not None:
        # For phase this indexes the saved Q/R/A block-summary sequence,
        # never underlying prompt/generated token positions.
        partitions=view_indices(len(x),config['k'],config['mode'])
    elif partitions is None:
        partitions=(grouped_indices(len(x),min(config['groups'],len(x)),config['mode'])
            if config.get('groups',1)>1 else [np.arange(len(x))])
    flat=np.concatenate(partitions)
    if not np.array_equal(np.sort(flat),np.arange(len(x))):
        raise ValueError('Every available saved position must occur exactly once')
    return x,partitions,cov

def index_views(config,source_record):
    """CPU count/coverage counterpart uses existing audited valid positions."""
    source=config['source']
    if source=='sparse':
        n=source_record['sparse_frames']
        return view_indices(n,config.get('k'),config['mode'])
    present=source_record['phase_mean_valid'] if source=='phase' else source_record['anchor_present']
    active=np.flatnonzero(present);width=36 if source=='phase' else 1
    mapping={int(p):np.arange(i*width,(i+1)*width) for i,p in enumerate(active)}
    if config.get('k') is not None:return view_indices(len(active)*width,config['k'],config['mode'])
    return [np.concatenate([mapping[p] for p in group if p in mapping])
        for group in config['partitions'] if any(p in mapping for p in group)]
