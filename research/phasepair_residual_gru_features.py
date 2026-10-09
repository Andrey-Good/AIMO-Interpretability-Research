"""Read only the exact completed FC24 cache and original saved baseline."""
import numpy as np
from research.phasepair_second_gru_features import (
    CONFIG, family_weights, ordered_sequence, validate_rows, validate_baseline, validate_hidden_cache)

def load_cached_inputs(packet):
    from research import phasepair_residual_gru__support as io
    bindings=io.read(packet['input_bindings_path'])
    rows={k:bindings[k] for k in ('train','validation')}
    validate_rows(rows,bindings)
    baseline=validate_baseline(rows['validation'],io.read(bindings['baseline']['path']))
    cache=packet['saved_hidden_cache']
    if io.digest(cache['path'])!=cache['sha256'] or io.stamp(cache['path'])!=cache['stamp']:
        raise RuntimeError('Frozen completed FC24 cache changed')
    records=validate_hidden_cache(io.read(cache['path']),rows,bindings)
    # Exact original validation predictions take precedence over reconstructed pooling.
    # Train pooling is the previously saved frozen pass, no first-model computation.
    output={k:[dict(r) for r in records[k]] for k in rows}
    for role in rows:
        values=baseline['case_probabilities'] if role=='validation' else [r['probability'] for r in records[role]]
        for record,value in zip(output[role],values):
            if not np.isfinite(value) or not 0<value<1:
                raise ValueError('Exact residual logit requires strict (0,1); prospective clipping not authorized')
            if abs(value-record['probability'])>1e-6:
                raise ValueError('Saved original/cache pooling mismatch')
            record['p0']=value
    return rows,output,baseline

def baseline_logits(records):
    p0=np.asarray([r['p0'] for r in records],dtype=np.float64)
    if not np.isfinite(p0).all() or np.any((p0<=0)|(p0>=1)):
        raise ValueError('No silent baseline probability clipping')
    return np.log(p0)-np.log1p(-p0)
