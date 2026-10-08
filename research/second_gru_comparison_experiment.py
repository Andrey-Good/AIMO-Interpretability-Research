"""Callable method snapshot. Import/CLI does not authorize or start an experiment.

Private rows/checkpoint/scaler/cache and a freshly approved protected guard are
explicit caller inputs. No training lifecycle, automatic restart or budget reset.
"""
from pathlib import Path
import math
import numpy as np
import torch
from research import second_gru_comparison_features as features
from research import second_gru_comparison_predictor as predictor
from research import second_gru_comparison__support as io
_SECOND_HEAD_BASE = predictor.SecondHead

def validate_accepted_predictions(previous, rows, records):
    """The actual archived schema only; identity validation before allclose."""
    if not isinstance(previous, dict) or 'case_ids' not in previous or 'case_probabilities' not in previous:
        raise RuntimeError('Accepted prediction schema requires case_ids and case_probabilities')
    ids = previous['case_ids']
    probabilities = previous['case_probabilities']
    if not isinstance(ids, list) or not isinstance(probabilities, list) or (not isinstance(rows, list)) or (not isinstance(records, list)):
        raise RuntimeError('Accepted prediction schema requires ordered lists')
    if len(ids) != 129 or len(probabilities) != 129 or len(rows) != 129 or (len(records) != 129):
        raise RuntimeError('Accepted prediction validation requires exactly129 cases')
    if any((not isinstance(value, str) for value in ids)) or len(set(ids)) != 129:
        raise RuntimeError('Accepted prediction case IDs must be unique strings')
    if any((not isinstance(row, dict) or 'case_id' not in row for row in rows)):
        raise RuntimeError('Validation rows require case IDs')
    if [row['case_id'] for row in rows] != ids:
        raise RuntimeError('Accepted prediction case order differs from validation rows')
    if any((not isinstance(record, dict) or 'case_id' not in record or 'probability' not in record for record in records)):
        raise RuntimeError('Generated cache records require case ID and probability')
    if [record['case_id'] for record in records] != ids:
        raise RuntimeError('Generated cache case order differs from accepted predictions')
    values = probabilities + [record['probability'] for record in records]
    if any((isinstance(value, bool) or not isinstance(value, (int, float)) or (not math.isfinite(value)) or (not 0 <= value <= 1) for value in values)):
        raise RuntimeError('Accepted/generated probabilities must be finite values in[0,1]')

def configure_private_io(output, corpus=None):
    io.configure_output(output)
    predictor.CACHE = Path(output).resolve()
    if corpus is not None:
        features.SOURCE = Path(corpus).resolve()

def frozen_cache(saved, train, validation, config, device, guard, model_name, provenance, accepted_predictions, output, corpus):
    """One frozen shared cache; saved is the original private checkpoint dictionary."""
    guard.require_protected()
    configure_private_io(output, corpus)
    guard.allocation(device)
    model = predictor.Head(len(saved['mean']), config)
    model.load_state_dict(saved['state'], strict=True)
    predictor.frozen(model)
    guard.allocation(device, sum((x.numel() * x.element_size() for x in model.parameters())) + 128 * 1024 ** 2)
    model = model.to(device)
    scale = features.Scale()
    for key in ['mean', 'std', 'coordinate_mass', 'cmean', 'cstd', 'fitted_families']:
        setattr(scale, key, saved[key])
    caches = {}
    for role, rows in [('train', train), ('validation', validation)]:
        records = predictor.predict_views(model, scale, rows, config, device, guard, model_name, role, provenance)
        if role == 'validation':
            validate_accepted_predictions(accepted_predictions, rows, records)
            if not np.allclose([r['probability'] for r in records], accepted_predictions['case_probabilities'], rtol=0, atol=1e-06):
                raise RuntimeError('Frozen pooled validation probabilities differ')
        for record in records:
            record['first_fitted_families'] = saved['fitted_families']
            record['fold_id'] = 'original42_to_examined22'
        caches[role] = records
        io.save(Path(output) / 'cache' / (role + '-views.json'), dict(schema=1, provenance=provenance, records=records))
    return caches

def compare_cached(stage, train, train_records, validation, validation_records, guard, output, input_bindings):
    """Recorded fixed primary/seed schedule. Caller supplies approved protection."""
    if stage not in ['primary', 'seed8143', 'seed9143']:
        raise ValueError('Fixed stage only')
    guard.require_protected()
    configure_private_io(output)
    HERE = Path(output).resolve()
    folder = HERE / stage
    folder.mkdir(exist_ok=False)
    inp = input_bindings
    tr, va, val = (train_records, validation_records, validation)
    save, digest = (io.save, io.digest)
    predictor.validate_meta_inputs(train, tr, val, va, 'in_sample')
    predictor.SecondHead = _SECOND_HEAD_BASE

    class CheckedSecondHead(predictor.SecondHead):

        def __init__(self, hidden):
            super().__init__(hidden)

            def finite_gradient(gradient):
                guard.check()
                if not torch.isfinite(gradient).all():
                    raise RuntimeError('Nonfinite second-head gradient: STOP before optimizer step')
                return gradient
            for parameter in self.parameters():
                parameter.register_hook(finite_gradient)
    predictor.SecondHead = CheckedSecondHead
    for rows, records in [(train, tr), (val, va)]:
        for row, record in zip(rows, records):
            if row['family_id'] != record['family_id'] or record['label'] != int(row['historical_robust'] == 'True') or record['source_sha256'] != row['sha256']:
                raise RuntimeError('Frozen case/schema label mismatch')
            if record['provenance']['checkpoint_sha256'] != inp['first_checkpoint']['sha256'] or record['provenance']['scaler_sha256'] != inp['scaler_identity_sha256']:
                raise RuntimeError('Frozen first provenance mismatch')
            views = record['views']
            ranks = [i for v in views for i in v['selected_ranks']]
            if sorted(ranks) != list(range(len(ranks))) or any((len(v['mask']) != v['length'] or not all(v['mask']) or v['length'] > 4 for v in views)):
                raise RuntimeError('Full selected position coverage/mask mismatch')
            if not np.isclose(sum((v['weight'] for v in views)), 1, rtol=0, atol=1e-12):
                raise RuntimeError('View weights sum')
            if not np.isclose(sum((v['weight'] * v['probability'] for v in views)), record['probability'], rtol=0, atol=1e-12):
                raise RuntimeError('Exact weighted mean mismatch')
            if any((not np.isfinite(v['probability']) or not 0 <= v['probability'] <= 1 for v in views)):
                raise RuntimeError('Invalid view probability')
            if [min(v['original_positions']) for v in views] != sorted((min(v['original_positions']) for v in views)):
                raise RuntimeError('Original generated-position ordering')
    seeds = [7143] if stage == 'primary' else [int(stage.replace('seed', ''))]
    kinds = ['weighted_mean', 'pooled_logistic', 'gru4'] if stage == 'primary' else ['gru4']
    results = {}
    torch.set_num_threads(4)
    for seed in seeds:
        for kind in kinds:
            guard.check()
            name = f'{stage}-{kind}-{seed}'
            model, receipt = predictor.fit_second(train, tr, val, va, kind, 'in_sample', 'cpu', guard, name, seed)
            entry = dict(kind=kind, seed=seed, receipt=receipt, train={}, validation={}, private_cache_hashes={role: digest(HERE / 'cache' / (role + '-views.json')) for role in ['train', 'validation']})
            for role, rows, records in [('train', train, tr), ('validation', val, va)]:
                probabilities = predictor.predict_second(model, records, kind, 'cpu', guard)
                metrics, fids, y, pf = predictor.scores(rows, probabilities)
                baseline = np.array([r['probability'] for r in records])
                _, bid, by, bp = predictor.scores(rows, baseline)
                assert fids == bid and np.array_equal(y, by)
                save(folder / (kind + '-' + role + '-private-predictions.json'), dict(case_ids=[r['case_id'] for r in rows], family_ids=[r['family_id'] for r in rows], labels=[int(r['historical_robust'] == 'True') for r in rows], probabilities=probabilities.tolist(), family_order=fids, family_labels=y.tolist(), family_probabilities=pf.tolist(), fold_id='original42_to_examined22', kind=kind, seed=seed))
                entry[role]['family_metrics'] = metrics
                if role == 'validation':
                    entry[role]['paired_family_CI_vs_mean'] = predictor.paired_family_ci(y, pf, bp, seed=1042, repeats=5000)
            results[kind] = entry
    save(folder / 'receipt.json', dict(status='complete', results=results, exploratory_examined22=True, scientific_post_review_accepted=False, limitation='Train accuracy is in-sample; validation previously used for first and second checkpoint selection; fixed prediction CI omits checkpoint/seed/selection/retraining uncertainty. No outer test evaluated.'))
if __name__ == '__main__':
    print('Method snapshot only. A separately authorized protected caller must supply private inputs.')
