"""Frozen scalar view sequences, exact case identity, and family weights."""
from collections import Counter
from pathlib import Path
import math
import numpy as np


def ordered_sequence(views):
    views = sorted(views, key=lambda v: min(v['selected_ranks']))
    return np.asarray([[v['probability']] for v in views], dtype=np.float32)


def family_weights(rows):
    counts = Counter(r['family_id'] for r in rows)
    return np.asarray([1 / len(counts) / counts[r['family_id']] for r in rows], dtype=np.float64)


def validate_cache(rows, cache, role, fitted_families):
    records = cache['records']
    if len(rows) != len(records) or len({r['case_id'] for r in rows}) != len(rows):
        raise ValueError('Nonunique/misaligned cases')
    family_labels = {}
    for row, record in zip(rows, records):
        label = int(row['historical_robust'] == 'True')
        if row['historical_robust'] not in ('True', 'False'):
            raise ValueError('Unknown frozen label')
        if (row['case_id'], row['family_id'], label, row['sha256'], role) != (
                record['case_id'], record['family_id'], record['label'], record['source_sha256'], record['split_role']):
            raise ValueError('Frozen cache identity/label/order/source/split mismatch')
        if set(record['first_fitted_families']) != set(fitted_families):
            raise ValueError('Changed first fitted families')
        if (role == 'train') != (row['family_id'] in fitted_families):
            raise ValueError('First train/validation leakage')
        if record['fold_id'] != 'original42_to_examined22':
            raise ValueError('Changed fold')
        if row['family_id'] in family_labels and family_labels[row['family_id']] != label:
            raise ValueError('Conflicting family labels')
        family_labels[row['family_id']] = label
        views = record['views']
        ranks = [i for v in views for i in v['selected_ranks']]
        if len(views) != 8 or sorted(ranks) != list(range(len(ranks))) or len(ranks) not in (30, 31, 32):
            raise ValueError('K4 complete sparse coverage changed')
        positions = {}
        for view in views:
            n = len(view['selected_ranks'])
            if not 1 <= n <= 4 or n != view['length'] or view['mask'] != [True] * n:
                raise ValueError('View length/mask')
            if len(view['original_positions']) != n or len(view['roles']) != n or len(view['metadata']) != n:
                raise ValueError('View position metadata')
            if abs(view['weight'] - n / len(ranks)) > 1e-12:
                raise ValueError('View pooling weight')
            for rank, pos, meta in zip(view['selected_ranks'], view['original_positions'], view['metadata']):
                if meta['selected_rank'] != rank or meta['original_position'] != pos or not meta['mask']:
                    raise ValueError('Position metadata alignment')
                positions[rank] = pos
            if not math.isfinite(view['probability']) or not 0 <= view['probability'] <= 1:
                raise ValueError('Invalid cached probability')
        if any(positions[i] >= positions[i + 1] for i in range(len(ranks) - 1)):
            raise ValueError('Changed generated order')
        pooled = sum(v['probability'] * v['weight'] for v in views)
        if abs(pooled - record['probability']) > 1e-12:
            raise ValueError('Cached pooled probability mismatch')
    return records


def validate_saved_predictions(rows, value, kind):
    if value['case_ids'] != [r['case_id'] for r in rows] or value['family_ids'] != [r['family_id'] for r in rows]:
        raise ValueError('Baseline case/family order')
    if value['labels'] != [int(r['historical_robust'] == 'True') for r in rows]:
        raise ValueError('Baseline labels')
    if value['fold_id'] != 'original42_to_examined22' or value['kind'] != kind or value['seed'] != 7143:
        raise ValueError('Baseline provenance')
    if len(value['probabilities']) != len(rows) or any(not math.isfinite(p) or not 0 <= p <= 1 for p in value['probabilities']):
        raise ValueError('Baseline probabilities')
    order = sorted({r['family_id'] for r in rows})
    if value['family_order'] != order:
        raise ValueError('Baseline family order')
    for family, label, p in zip(order, value['family_labels'], value['family_probabilities']):
        ix = [i for i, r in enumerate(rows) if r['family_id'] == family]
        if label != value['labels'][ix[0]] or abs(p - np.mean([value['probabilities'][i] for i in ix])) > 1e-12:
            raise ValueError('Baseline family aggregation')
    return value


def validate_hidden_cache(hidden, scalar):
    import copy
    if hidden['fc_width'] != 24 or hidden['transform'] != 'none_exact_first_final_FC_input':
        raise ValueError('Changed hidden feature definition')
    result = copy.deepcopy(scalar)
    for role, records in result.items():
        additions = hidden['records'][role]
        if len(records) != len(additions):
            raise ValueError('Hidden case coverage')
        for row, extra in zip(records, additions):
            if row['case_id'] != extra['case_id'] or len(extra['views']) != len(row['views']):
                raise ValueError('Hidden case/view alignment')
            for view, addition in zip(row['views'], extra['views']):
                if view['selected_ranks'] != addition['selected_ranks'] or view['original_positions'] != addition['original_positions']:
                    raise ValueError('Hidden view order/positions')
                vector = np.asarray(addition['fc_input24'], dtype=np.float32)
                if vector.shape != (24,) or not np.isfinite(vector).all():
                    raise ValueError('Hidden shape/finite')
                view['fc_input24'] = addition['fc_input24']
    return result


def extract_fc24(rows, scalar, packet, guard):
    """One new frozen pass; hook exact final Linear input, retain all24 channels."""
    import ast
    import torch
    from torch import nn
    from torch.nn.utils.rnn import pack_sequence
    from research import second_gru_comparison_features as first
    from research import second_gru_convergence__support as io
    guard.require_protected(); guard.cuda_allocation()
    bindings = io.read(packet['input_bindings_path'])
    first.SOURCE = Path(packet['corpus_path'])
    config = bindings['config']
    if (config['source'], config['projection'], config['hidden'], config['k'], config['mode']) != ('sparse', 32, 16, 4, 'interleaved'):
        raise ValueError('First method changed')
    source = Path(bindings['original_head_source']['path']).read_text(encoding='utf-8')
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == 'Head')
    scope = dict(nn=nn, pack_sequence=pack_sequence, torch=torch)
    exec(compile(ast.Module(body=[node], type_ignores=[]), bindings['original_head_source']['path'], 'exec'), scope)
    saved = torch.load(bindings['first_checkpoint']['path'], map_location='cpu', weights_only=False)
    model = scope['Head'](len(saved['mean']), config); model.load_state_dict(saved['state'], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False); p.grad = None
    if not isinstance(model.linear, nn.Linear) or model.linear.in_features != 24:
        raise ValueError('Exact single final FC24 required')
    guard.cuda_allocation(sum(p.numel() * p.element_size() for p in model.parameters()) + 128 * 1024**2)
    model.to('cuda')
    scale = first.Scale()
    for name in ('mean', 'std', 'coordinate_mass', 'cmean', 'cstd', 'fitted_families'):
        setattr(scale, name, saved[name])
    capture = []
    def hook(_module, args):
        capture.append(args[0].detach().clone())
    handle = model.linear.register_forward_pre_hook(hook)
    hidden = dict(fc_width=24, transform='none_exact_first_final_FC_input',
        provenance=dict(first_checkpoint_sha256=bindings['first_checkpoint']['sha256'],
            scaler_sha256=bindings['scaler_identity_sha256'], first_seed=1143,
            scalar_cache_sha256={role: io.digest(packet['cache_paths'][role]) for role in rows}), records={})
    max_logits = max_probability = max_reconstruction = max_pool = 0.
    raw = {e['path']: e for e in bindings['raw_sources']}
    try:
        with torch.no_grad():
            for role, role_rows in rows.items():
                hidden['records'][role] = []
                for row, cached in zip(role_rows, scalar[role]):
                    guard.check(); path = first.source_path(row); entry = raw[str(path)]
                    if io.stamp(path) != entry['stamp']:
                        raise ValueError('Previously audited raw source changed')
                    x, indices, cov, metadata = first.arrays(row, config)
                    if [list(map(int, ix)) for ix in indices] != [v['selected_ranks'] for v in cached['views']]:
                        raise ValueError('Actual view coverage/order differs')
                    added = []; probabilities = []
                    for start in range(0, len(indices), 4):
                        ix = indices[start:start + 4]; capture.clear()
                        guard.cuda_allocation(sum(len(a) for a in ix) * (x.shape[1] + 32 + 16) * 4 * 24 + 128 * 1024**2)
                        seq = [torch.from_numpy(scale.transform(x[a])).to('cuda') for a in ix]
                        c = torch.from_numpy(np.stack([scale.covariates(cov)] * len(ix))).to('cuda')
                        logits = model(seq, c)
                        if len(capture) != 1 or capture[0].shape != (len(ix), 24):
                            raise ValueError('Exact final FC hook shape')
                        vector = capture[0]; rebuilt = nn.functional.linear(vector, model.linear.weight, model.linear.bias).flatten()
                        diff = float((logits - rebuilt).abs().max()); max_reconstruction = max(max_reconstruction, diff)
                        if diff > 1e-7 or not torch.isfinite(vector).all() or not torch.isfinite(logits).all():
                            raise ValueError('Final FC reconstruction/finite failure')
                        p = torch.sigmoid(logits).cpu().numpy(); logits = logits.cpu().numpy(); vector = vector.cpu().numpy()
                        for j, (a, prob, logit, vec) in enumerate(zip(ix, p, logits, vector)):
                            old = cached['views'][start + j]
                            dl, dp = abs(float(logit) - old['logit']), abs(float(prob) - old['probability'])
                            max_logits = max(max_logits, dl); max_probability = max(max_probability, dp)
                            if dl > 1e-5 or dp > 1e-6:
                                raise ValueError('Frozen logits/probabilities differ from accepted shared cache')
                            if [metadata[int(i)]['original_position'] for i in a] != old['original_positions']:
                                raise ValueError('Source position metadata differs')
                            added.append(dict(selected_ranks=old['selected_ranks'], original_positions=old['original_positions'], fc_input24=vec.tolist()))
                            probabilities.append(float(prob))
                    pooled = sum(p * v['weight'] for p, v in zip(probabilities, cached['views']))
                    dp = abs(pooled - cached['probability']); max_pool = max(max_pool, dp)
                    if dp > 1e-6:
                        raise ValueError('Frozen pooled case probability differs')
                    hidden['records'][role].append(dict(case_id=row['case_id'], views=added))
    finally:
        handle.remove()
    validate_hidden_cache(hidden, scalar)
    io.save(io.HERE / 'cache24/hidden-views.json', hidden)
    path = io.HERE / 'cache24/hidden-views.json'
    receipt = dict(status='complete_pending_independent_POST', scientific_fit=False, passes_per_case=1,
        all24_channels_preserved=True, standardization='none', max_logit_difference=max_logits,
        max_probability_difference=max_probability, max_FC_reconstruction_difference=max_reconstruction,
        max_case_pool_difference=max_pool, hidden_file_sha256=io.digest(path), hidden_file_stamp=io.stamp(path))
    io.save(io.HERE / 'cache24/receipt.json', receipt)
    return receipt
