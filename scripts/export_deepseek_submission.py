"""CPU-only export/contract verification. Never loads a language model."""
from pathlib import Path
import hashlib
import importlib
import json
import sys
import zipfile
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('C:/Dev/AIMO-phase-summary-study')
CACHE = SOURCE / '.runtime/phase-summary-study-v1'
SOLUTION = ROOT / 'solutions/deepseek-phase-raw-h'
RECEIPT = ROOT / '.runtime/deepseek-submission'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def main():
    torch.set_num_threads(4)
    sys.path.insert(0, str(SOLUTION))
    from phase_predictor import Head, raw_features, transformed, Ensemble
    predictions = json.loads((CACHE / 'sealed-outer/raw_h_mlp/private-predictions.json').read_text())
    selections = json.loads((CACHE / 'sealed-outer/raw_h_mlp/selection-freeze.json').read_text())
    frozen = json.loads(Path('C:/Dev/AIMO-geometry-gru-study/.runtime/geometry-gru-study-v2/input-freeze.json').read_text())
    rows = frozen['rows']
    artifacts = SOLUTION / 'artifacts'
    artifacts.mkdir(exist_ok=True)
    records, parity = [], []
    arrays = {name: np.load(CACHE / (name + '.npy'), mmap_mode='r')
              for name in ('phase_h_n', 'phase_h_mean', 'phase_h_m2', 'prompt_counts')}
    for fold in range(1, 11):
        current = [p for p in predictions if p['outer_fold'] == fold]
        ids = {p['attempt_id'] for p in current}
        assert len(ids) == 1
        attempt = ids.pop()
        folder = CACHE / 'fits' / attempt
        receipt = json.loads((folder / 'receipt.json').read_text())
        assert receipt['status'] == 'completed'
        cfg = selections[fold - 1]['record']['config']
        assert cfg['name'] == 'raw_h_mlp' and cfg['architecture'] == 'mlp' and cfg['group'] == 'h'
        assert cfg['stats'] == 'raw' and cfg['covariates'] == 'counts'
        assert cfg['compression'] == 32 and cfg['hidden'] == 16
        checkpoint = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True)
        assert checkpoint['config'] == cfg
        with np.load(folder / 'transform.npz', allow_pickle=False) as data:
            state = {k: data[k].copy() for k in ('mean', 'scale', 'cov_mean', 'cov_scale')}
        assert state['mean'].shape == (32768,) and state['cov_mean'].shape == (14,)
        assert all(np.isfinite(v).all() for v in state.values())
        payload = dict(state)
        payload.update({'weight:' + key: value.cpu().numpy() for key, value in checkpoint['model'].items()})
        dest = artifacts / f'fold-{fold:02d}.npz'
        np.savez_compressed(dest, **payload)
        model = Head()
        model.load_state_dict(checkpoint['model'])
        model.eval()
        # At most two existing OOF rows per fold, for serialization/CPU arithmetic parity.
        for reference in current[:2]:
            index = next(i for i, row in enumerate(rows) if row['case_id'] == reference['case_id'])
            inputs = (arrays['phase_h_n'][index], arrays['phase_h_mean'][index], arrays['phase_h_m2'][index],
                      int(arrays['prompt_counts'][index]), int(rows[index]['generated_tokens']))
            logged, cov = raw_features(*inputs)
            x, c = transformed(logged, cov, state)
            with torch.no_grad():
                actual = float(torch.sigmoid(model(x, c)).item())
            error = abs(actual - reference['probability'])
            assert error < 2e-6, (fold, error)
            parity.append({'fold': fold, 'abs_error_against_saved_oof_probability': error})
        records.append(dict(fold=fold, source_attempt_id=attempt, best_sha256=sha(folder / 'best.pt'),
                            transform_sha256=sha(folder / 'transform.npz'), exported_sha256=sha(dest),
                            selected_epoch=checkpoint['selected_epoch'], config=cfg,
                            fitted_cases=len(receipt['identity']['train_case_ids'])))
    # Verify exported NPZ reconstructs every model tensor exactly and numerically.
    ensemble = Ensemble(artifacts)
    for (model, state), record in zip(ensemble.members, records):
        original = torch.load(CACHE / 'fits' / record['source_attempt_id'] / 'best.pt', map_location='cpu', weights_only=True)
        assert all(torch.equal(v, original['model'][k]) for k, v in model.state_dict().items())
    metadata = dict(method='raw_h_mlp_ten_existing_outer_refits', trained_model_id='deepseek-ai/DeepSeek-R1-0528-Qwen3-8B',
                    revision='6e8885a6ff5c1dc5201574c8fd700323f23c25fa',
                    threshold=.5, ensemble='unweighted arithmetic mean of ten case probabilities',
                    unsupported_models='fixed False; no transferred learned heads',
                    non_eos='fixed False; censored summaries never scored',
                    reasoning_effort='accepted but prompt/decoding unchanged; not effort-calibrated',
                    full_data_refit=False, new_training=False, training_cases=426, training_families=72,
                    score_claim='Historic .696759 is family OOF AUROC, not accuracy or the score of this ensemble.',
                    privacy='Only inference source, aggregate scalers and learned head tensors; no examples, labels, family IDs or raw activations',
                    members=[{k: v for k, v in r.items() if k != 'source_attempt_id'} for r in records])
    save(artifacts / 'metadata.json', metadata)
    save(RECEIPT / 'cpu-export-receipt.json', dict(status='passed_cpu_only_no_llm_or_cuda',
         scientific_fits=0, oof_parity_rows=len(parity), max_abs_error=max(p['abs_error_against_saved_oof_probability'] for p in parity),
         parity=parity, sources=records, tensor_export_exact=True))
    # Allowlist keeps the archive isolated from private runtime files and outputs.
    allowed = ['solution.py', 'phase_features.py', 'phase_predictor.py', 'small.txt']
    allowed += ['artifacts/metadata.json'] + [f'artifacts/fold-{fold:02d}.npz' for fold in range(1, 11)]
    archive = RECEIPT / 'deepseek-raw-h-small.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for name in allowed:
            bundle.write(SOLUTION / name, name)
    with zipfile.ZipFile(archive) as bundle:
        assert sorted(bundle.namelist()) == sorted(allowed)
        assert bundle.testzip() is None
    save(RECEIPT / 'zip-receipt.json', dict(path=str(archive), sha256=sha(archive), bytes=archive.stat().st_size,
         members=allowed, sanitization='strict 15-file allowlist; no user data, outputs, pickle, secrets, base model or packages'))
    print(json.dumps(dict(status='exported_cpu_verified', path=str(archive), bytes=archive.stat().st_size,
                          max_oof_parity_error=max(p['abs_error_against_saved_oof_probability'] for p in parity))))


if __name__ == '__main__':
    main()
