"""Explicit new experiment. Import/help never fit, infer, score, or start a clock."""
import argparse
import os
import time
from pathlib import Path
from research import second_gru_convergence__support as io


def load_inputs(packet):
    from research.second_gru_convergence_features import validate_cache, validate_saved_predictions
    bindings = io.read(packet['input_bindings_path']); rows = {k: bindings[k] for k in ('train', 'validation')}
    caches = {}
    for role in rows:
        cache = io.read(packet['cache_paths'][role])
        if cache['provenance']['checkpoint_sha256'] != bindings['first_checkpoint']['sha256']:
            raise ValueError('First checkpoint provenance')
        if cache['provenance']['scaler_sha256'] != bindings['scaler_identity_sha256'] or cache['provenance']['first_seed'] != 1143:
            raise ValueError('First scaler/seed provenance')
        caches[role] = validate_cache(rows[role], cache, role, bindings['first_fitted_families'])
    train_f = {r['family_id'] for r in rows['train']}; val_f = {r['family_id'] for r in rows['validation']}
    if len(rows['train']) != 249 or len(rows['validation']) != 129 or len(train_f) != 42 or len(val_f) != 22:
        raise ValueError('Changed frozen population')
    if train_f & val_f or (train_f | val_f) & set(bindings['outer_test_families_excluded']):
        raise ValueError('Split leakage')
    baseline = {kind: {role: validate_saved_predictions(rows[role], io.read(paths[role]), kind)
                      for role in rows} for kind, paths in packet['baseline_paths'].items()}
    for role in rows:
        p = baseline['weighted_mean'][role]['probabilities']
        if max(abs(a - b['probability']) for a, b in zip(p, caches[role])) > 1e-12:
            raise ValueError('Baseline/cache pooled identity')
    return rows, caches, baseline


def worker(stage, seed, representation):
    if stage != 'cache24' and (seed not in (7143, 8143, 9143) or representation not in ('scalar1', 'fc24', 'fc24_linear4')
        or stage != f'{representation}-seed{seed}'):
        raise RuntimeError('Fixed seed/stage only')
    packet, ps = io.gate(); folder = io.HERE / stage
    if os.environ.get('SECOND_GRU_CONVERGENCE_PACKET') != ps:
        raise RuntimeError('Supervisor packet missing')
    io.save(folder / 'worker-identity-request.json', dict(actual_worker_pid=os.getpid(), packet_sha256=ps,
        self_OS_birth=io.birth(os.getpid())), exclusive=True)
    deadline = time.monotonic() + 60
    while not (folder / 'worker-ownership.json').exists():
        if (io.HERE / 'STOP').exists() or time.monotonic() >= deadline:
            raise RuntimeError('Native ownership unavailable')
        time.sleep(.02)
    guard = io.Guard(folder, ps, io.read(io.HERE / 'budget.json')); guard.check()
    # Scientific imports only after native membership and direct-parent/birth checks.
    import torch
    from research import second_gru_convergence_predictor as predictor
    rows, caches, baseline = load_inputs(packet)
    if stage == 'cache24':
        from research.second_gru_convergence_features import extract_fc24
        return extract_fc24(rows, caches, packet, guard)
    if representation != 'scalar1':
        from research.second_gru_convergence_features import validate_hidden_cache
        hidden_path = io.HERE / 'cache24/hidden-views.json'; hidden_receipt = io.read(io.HERE / 'cache24/receipt.json')
        if io.digest(hidden_path) != hidden_receipt['hidden_file_sha256'] or io.stamp(hidden_path) != hidden_receipt['hidden_file_stamp']:
            raise RuntimeError('Completed hidden cache mutated')
        hidden = io.read(hidden_path)
        bindings = io.read(packet['input_bindings_path'])
        if hidden['provenance'] != dict(first_checkpoint_sha256=bindings['first_checkpoint']['sha256'],
                scaler_sha256=bindings['scaler_identity_sha256'], first_seed=1143,
                scalar_cache_sha256={role: io.digest(packet['cache_paths'][role]) for role in rows}):
            raise RuntimeError('Hidden provenance mismatch')
        caches = validate_hidden_cache(hidden, caches)
    def save_checkpoint(name, value):
        path = folder / name; tmp = path.with_suffix('.pt.tmp'); torch.save(value, tmp); tmp.replace(path)
    result = predictor.fit(rows['train'], caches['train'], rows['validation'], caches['validation'], seed,
                          guard, lambda name, value: io.save(folder / name, value), save_checkpoint, representation)
    # Exact saved baseline values; no first-head inference or duplicate logistic fit.
    if stage == 'scalar1-seed7143':
        io.save(folder / 'reused-baselines.json', baseline)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', '_worker'))
    parser.add_argument('stage', nargs='?'); parser.add_argument('seed', nargs='?', type=int)
    parser.add_argument('representation', nargs='?')
    args = parser.parse_args()
    if args.action == 'run':
        io.supervise(None)
    else:
        worker(args.stage, args.seed, args.representation)


if __name__ == '__main__':
    main()
