"""Saved phase block rows and sparse generated positions, never invented tokens."""
from __future__ import annotations
from collections import Counter
import h5py
import numpy as np
from research.matched_sequence__support import SOURCE


def partitions(n, k=None, mode='whole'):
    if n < 1 or (k is not None and k < 1):
        raise ValueError('Positive available positions and maximum view length required')
    if mode == 'whole':
        return [np.arange(n)]
    m = (n + k - 1) // k
    if mode == 'interleaved':
        return [np.arange(j, n, m) for j in range(m)]
    if mode == 'contiguous':
        return [np.arange(j*k, min(n, (j+1)*k)) for j in range(m)]
    raise ValueError(mode)


def check_coverage(indices, n):
    if not np.array_equal(np.sort(np.concatenate(indices)), np.arange(n)):
        raise ValueError('Every available source position must occur exactly once')


def source_path(row):
    path = (SOURCE / row['h5_path']).resolve()
    if not path.is_relative_to(SOURCE.resolve()):
        raise ValueError('Source escaped frozen corpus')
    return path


def signed_log(x):
    return (np.sign(x) * np.log1p(np.abs(np.asarray(x, dtype=np.float64)))).astype(np.float32)


def arrays(row, config):
    """x, complete view indices, eight masks, and original source identities."""
    with h5py.File(source_path(row), 'r') as h:
        n = h['phase_h_n'][:]
        cov = np.r_[n == 0, n <= 1].astype(np.float32)
        if config['source'] == 'sparse':
            bits = h['sparse_h_fp16'][:]
            if bits.dtype != np.dtype('<u2'):
                raise ValueError('Expected native little-endian FP16 bits')
            x = np.ascontiguousarray(bits).view('<f2').astype(np.float32)
            if not np.isfinite(x).all():
                raise ValueError('Nonfinite sparse activations')
            x = signed_log(x.reshape(len(x), -1))
            position = h['sparse_positions'][:].astype(int)
            roles = h['sparse_selection_roles'][:].astype(int)
            if not np.all(np.diff(position) > 0):
                raise ValueError('Sparse original generated order changed')
            indices = partitions(len(x), config['k'], config['mode'])
            meta = [dict(original_position=int(p), selected_rank=i, role=int(roles[i]),
                         position_axis='generated', mask=True,
                         relative_position=float(p/max(1, int(row['generated_tokens'])-1)))
                    for i, p in enumerate(position)]
            cov = np.zeros(8, dtype=np.float32)
        elif config['source'] == 'phase':
            mean = h['phase_h_mean'][:].reshape(4, 36, 4096)
            m2 = h['phase_h_m2'][:].reshape(4, 36, 4096)
            active = [p for p in config['phases'] if n[p] > 0]
            if not active:
                raise ValueError('No selected valid phase')
            chunks = []
            meta = []
            for p in active:
                variance = (m2[p].astype(np.float64)/max(1, int(n[p])-1)).astype(np.float32)
                if n[p] <= 1:
                    variance[:] = np.nan
                chunks.append(signed_log(np.concatenate((mean[p], variance), axis=1)))
                meta.extend(dict(original_position=b, selected_rank=j*36+b, role=p,
                                 position_axis='saved_decoder_block', mask=True,
                                 phase_mean_valid=True, phase_variance_valid=bool(n[p] > 1),
                                 relative_position=b/35) for j in [active.index(p)] for b in range(36))
            x = np.concatenate(chunks)
            mapping = {p: np.arange(i*36, (i+1)*36) for i, p in enumerate(active)}
            indices = [np.concatenate([mapping[p] for p in group if p in mapping])
                       for group in config['phase_groups'] if any(p in mapping for p in group)]
        else:
            raise ValueError('No new source expansion authorized')
    check_coverage(indices, len(x))
    return x, indices, cov, meta


class Scale:
    """Float64 central moments: equal family/case, valid-coordinate position mass."""
    def fit(self, rows, config, guard, loader=arrays):
        counts = Counter(r['family_id'] for r in rows)
        width = loader(rows[0], config)[0].shape[1]
        self.mean = np.zeros(width); m2 = np.zeros(width); mass = np.zeros(width)
        self.cmean = np.zeros(8); cm2 = np.zeros(8); cmass = 0.
        for row in rows:
            guard.check([source_path(row)] if loader is arrays else [])
            x, _, c, _ = loader(row, config)
            x = np.asarray(x, dtype=np.float64); valid = np.isfinite(x)
            denominator = valid.sum(0); good = denominator > 0
            anchor = np.where(good, x[np.argmax(valid, axis=0), np.arange(width)], 0.)
            local_mean = anchor + np.divide(np.where(valid, x-anchor, 0.).sum(0), denominator,
                                            out=np.zeros(width), where=good)
            local_var = np.divide((np.where(valid, x-local_mean, 0.)**2).sum(0), denominator,
                                  out=np.zeros(width), where=good)
            weight = 1/len(counts)/counts[row['family_id']]
            local_mass = weight*denominator[good]/len(x)
            combined = mass[good]+local_mass; delta = local_mean[good]-self.mean[good]
            m2[good] += local_mass*local_var[good] + delta**2*mass[good]*local_mass/combined
            self.mean[good] += delta*local_mass/combined; mass[good] = combined
            c = np.asarray(c, dtype=np.float64); delta = c-self.cmean; combined_c = cmass+weight
            self.cmean += delta*weight/combined_c; cm2 += weight*delta*(c-self.cmean); cmass = combined_c
        self.std = np.maximum(np.sqrt(np.maximum(np.divide(m2, mass, out=np.zeros(width), where=mass > 0), 0)), 1e-6)
        self.coordinate_mass = mass
        self.cstd = np.maximum(np.sqrt(np.maximum(cm2/cmass, 0)), 1e-6)
        self.fitted_families = sorted(counts)
        return self

    def transform(self, x):
        z = (np.asarray(x, dtype=np.float64)-self.mean)/self.std
        return np.clip(np.where(np.isfinite(z), z, 0), -20, 20).astype(np.float32)

    def covariates(self, c):
        return np.clip((np.asarray(c, dtype=np.float64)-self.cmean)/self.cstd, -20, 20).astype(np.float32)


def ordered_sequence(records):
    """Order whole views by earliest selected rank; K1 gives exact generated order."""
    records = sorted(records, key=lambda r: min(r['selected_ranks']))
    p = np.asarray([[r['probability']] for r in records], dtype=np.float32)
    if not len(p) or not np.isfinite(p).all():
        raise ValueError('Empty/nonfinite probability sequence')
    return p


def pooled_statistics(sequence):
    p = np.asarray(sequence, dtype=np.float64).flatten()
    return np.array([p.mean(), p.std(), p.min(), p.max(), p[0], p[-1]], dtype=np.float32)


def position_bin(relative):
    return min(3, int(float(relative)*4))
