"""Only token counts: label-blind fixed transforms, then train-only scaling."""
import numpy as np


def features(rows, subset, transform):
    x = np.asarray([[r['response_tokens'], r['prompt_tokens']] for r in rows], dtype=float)
    x = x[:, {'response': [0], 'prompt': [1], 'both': [0, 1]}[subset]]
    if transform != 'raw':
        x = np.log1p(x)
    if transform == 'log_quadratic':
        x = np.concatenate([x, x*x], axis=1)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite feature')
    return x


def family_arrays(rows, x):
    ids = sorted({r['family_id'] for r in rows})
    indices = [[i for i,r in enumerate(rows) if r['family_id']==f] for f in ids]
    return ids, np.stack([x[ix].mean(0) for ix in indices]), np.array([rows[ix[0]]['label'] for ix in indices])


def training_arrays(rows, config):
    x = features(rows, config['subset'], config['transform'])
    y = np.array([r['label'] for r in rows])
    if config['unit'] == 'family':
        _, x, y = family_arrays(rows, x)
        w = np.ones(len(y))
    elif config['unit'] == 'case_equal_family':
        counts = {f:sum(r['family_id']==f for r in rows) for f in {r['family_id'] for r in rows}}
        w = np.array([1/counts[r['family_id']] for r in rows])
        # Total family weight one: C has the same total mass as family training.
    else:
        w = np.ones(len(y))
    mean = np.average(x, axis=0, weights=w)
    scale = np.maximum(np.sqrt(np.average((x-mean)**2, axis=0, weights=w)), 1e-3)
    return x, y, w, mean, scale


def standardize(x, mean, scale, scaled=True):
    return np.clip((x-mean)/scale, -20, 20) if scaled else x
