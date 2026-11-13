"""Prepare/fit/export a fixed full-data phase_0_h submission; no outer tuning.

Historical cached arrays are opened read-only. Only two new H5 summaries are
kept in memory. The numerical fit implementation is the accepted historic
predictor, called directly after a matching fresh PRE/root gate.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time
import zipfile

os.environ.setdefault('PYTHONUTF8', '1')
ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('C:/Dev/AIMO-phase-summary-study')
HIST = SOURCE / '.runtime/phase-summary-study-v1'
FREEZE = Path('C:/Dev/AIMO-geometry-gru-study/.runtime/geometry-gru-study-v2/input-freeze.json')
CORPUS = ROOT / 'data/eos-corpus'
PRIVATE = ROOT / '.runtime/phase-q-submission-v1'
SOLUTION = ROOT / 'solutions/deepseek-phase-q'
CANON = Path('C:/Dev/AIMO-long-traces/experiments/long-retry-32768-20260920-q04/artifacts/context-retry-payload/research')

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False) + '\n', encoding='utf-8')

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()

def code_hashes():
    files = [Path(__file__)] + [SOLUTION / n for n in ('solution.py', 'phase_features.py', 'phase_predictor.py', 'small.txt')]
    files += [ROOT / 'scripts' / n for n in ('check_phase_q_submission_cpu.py', 'run_phase_q_submission.py')]
    files += [SOURCE / 'research' / n for n in ('phase_summary_features.py', 'phase_summary_predictor.py', 'phase_summary_support.py', 'length_removed_predictor.py', 'geometry_gru_support.py')]
    return {str(p): digest(p) for p in files}

def modules():
    # Run this file as a script to avoid importing this checkout's research
    # package before adding the historical package to the search path.
    sys.path.insert(0, str(SOURCE))
    sys.path.insert(0, str(SOLUTION))
    import numpy as np
    import torch
    import h5py
    from research import phase_summary_predictor as historic
    from phase_predictor import CONSTANT_MASK, logged_features
    return np, torch, h5py, historic, CONSTANT_MASK, logged_features

def inputs():
    frozen = read(FREEZE)
    current = list(csv.DictReader((CORPUS / 'ready.csv').open(encoding='utf-8-sig', newline='')))
    byid = {r['case_id']: r for r in current}
    assert len(current) == len(byid) == 428
    for old in frozen['rows']:
        for key in ('case_id', 'family_id', 'historical_robust', 'sha256', 'h5_path', 'generated_tokens'):
            assert byid[old['case_id']][key] == old[key], key
    oldids = {r['case_id'] for r in frozen['rows']}
    extra = sorted((r for r in current if r['case_id'] not in oldids), key=lambda r: r['case_id'])
    assert len(extra) == 2 and len({r['family_id'] for r in current}) == 72
    family_labels = {}
    for r in current:
        y = int(r['historical_robust'] == 'True')
        assert r['historical_robust'] in ('True', 'False')
        assert r['family_id'] not in family_labels or family_labels[r['family_id']] == y
        family_labels[r['family_id']] = y
    assert family_labels == frozen['family_labels']
    ordered = [dict(old, problem=byid[old['case_id']]['problem']) for old in frozen['rows']] + extra
    return ordered, extra, frozen

class View:
    def __init__(self, rows, config, np, h5py):
        self.rows, self.config, self.np = rows, config, np
        self.arrays = {n: np.load(HIST / (n + '.npy'), mmap_mode='r') for n in ('phase_h_n', 'phase_h_mean', 'phase_h_m2')}
        self.extra = {}
        for i, r in enumerate(rows[426:], 426):
            with h5py.File(CORPUS / r['h5_path'], 'r') as h:
                self.extra[i] = {n: h[n][:] for n in self.arrays}

    def moments(self, i):
        return {n: (self.extra[i][n] if i >= 426 else a[i]) for n, a in self.arrays.items()}

    def tensor(self, i):
        np = self.np; data = self.moments(i); n = data['phase_h_n'][0]
        mean = data['phase_h_mean'].reshape(4, 36, 4096)[0].copy()
        m2 = data['phase_h_m2'].reshape(4, 36, 4096)[0]
        var = (m2.astype(np.float64) / max(int(n)-1, 1)).astype(np.float32)
        if n == 0: mean[:] = np.nan
        if n <= 1: var[:] = np.nan
        return np.concatenate((mean, var), axis=1)

    def logged_tensor(self, i):
        np = self.np; raw = self.tensor(i)
        return np.sign(raw) * np.log1p(np.abs(raw.astype(np.float64)))

    def covariates(self, i):
        n = self.moments(i)['phase_h_n']
        return self.np.r_[n == 0, n <= 1].astype(float)

def frozen_protocol(np):
    path = HIST / 'sealed-outer/phase_0_h/selection-freeze.json'
    selected = read(path)
    cfg = selected[0]['record']['config']
    assert all(x['record']['config'] == cfg for x in selected)
    diagnostics = [d for x in selected for d in x['record']['diagnostics']]
    assert len(diagnostics) == 30
    epochs = max(1, int(np.median([d['best_epoch'] for d in diagnostics])))
    traces = [([float(e['lr']) for e in d['history']][:epochs] + [float(d['history'][-1]['lr'])] * max(0, epochs - len(d['history']))) for d in diagnostics]
    schedule = np.median(np.asarray(traces), axis=0).tolist()
    return dict(config=cfg, epochs=epochs, lr_schedule=schedule, seed=42, threshold=.5,
                rule='Median best_epoch of all30 existing phase_0_h inner fits; pointwise median of those30 LR traces, last-LR extension; fixed.5 threshold; no outer metric/probability input',
                source_path=str(path), source_sha256=digest(path), best_epochs=[d['best_epoch'] for d in diagnostics],
                inner_attempt_ids=[a for x in selected for a in x['record']['attempt_ids']])

def verify_extra_inputs(extra_rows, packet, corpus=CORPUS):
    """Fail closed against PRE-bound whole-file identities before opening View."""
    expected_rows = packet['data']['extra_cases']
    expected = {r['case_id']: r for r in expected_rows}
    actual = {r['case_id']: r for r in extra_rows}
    if len(expected_rows) != 2 or len(expected) != 2 or len(extra_rows) != 2 or set(actual) != set(expected):
        raise RuntimeError('Extra H5 case membership differs from reviewed packet')
    root = Path(corpus).resolve(); verified = []
    for case_id, row in actual.items():
        reference = expected[case_id]
        if any(row[key] != reference[key] for key in ('family_id', 'historical_robust')) or row['sha256'] != reference['whole_h5_sha256']:
            raise RuntimeError('Extra H5 identity differs from reviewed packet: ' + case_id)
        path = (root / row['h5_path']).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise RuntimeError('Extra H5 missing/outside corpus: ' + case_id)
        actual_sha = digest(path)
        if actual_sha != reference['whole_h5_sha256']:
            raise RuntimeError('Extra H5 whole-file SHA differs from reviewed packet: ' + case_id)
        verified.append(dict(case_id=case_id, path=str(path), whole_h5_sha256=actual_sha))
    return verified

def prepare():
    start = time.time(); np, torch, h5py, historic, mask, logged_features = modules()
    torch.set_num_threads(4)
    rows, extra, frozen = inputs(); protocol = frozen_protocol(np); view = View(rows, protocol['config'], np, h5py)
    previous = read(HIST / 'preparation-receipt.json')
    array_hashes = {n + '.npy': digest(HIST / (n + '.npy')) for n in view.arrays}
    assert all(previous['array_sha256'][k] == v for k, v in array_hashes.items())
    from phase_features import MODEL_ID, REVISION, TOKENIZER_SHA, render_prompt
    from transformers import PreTrainedTokenizerFast
    tokenizer = PreTrainedTokenizerFast.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    state = dict(vocab=tokenizer.get_vocab(), special=tokenizer.special_tokens_map, template=tokenizer.chat_template)
    assert hashlib.sha256(json.dumps(state, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest() == TOKENIZER_SHA
    schemas = Counter(); raw_available = Counter(); provenances = Counter(); q_parity = 0; extra_receipts = []; readiness_text_differences = 0
    for i, r in enumerate(rows):
        assert np.array_equal(view.covariates(i), mask)
        data = view.moments(i)
        assert int(data['phase_h_n'][0]) > 1
        expected = view.logged_tensor(i)
        serving = logged_features(int(data['phase_h_n'][0]), data['phase_h_mean'].reshape(4,36,4096)[0], data['phase_h_m2'].reshape(4,36,4096)[0])
        assert np.array_equal(expected, serving, equal_nan=True) and np.isfinite(serving).all()
        path = CORPUS / r['h5_path']
        with h5py.File(path, 'r') as h:
            manifest_text = h.attrs['manifest']; manifest = json.loads(manifest_text)
            assert hashlib.sha256(manifest_text.encode()).hexdigest() == h.attrs['manifest_sha256']
            assert manifest['case_id'] == r['case_id'] and manifest['family_id'] == r['family_id'] and manifest['stop_reason'] == 'eos'
            model = manifest['model']
            assert model['model'] == MODEL_ID and model['revision'] == REVISION and model['tokenizer_sha256'] == TOKENIZER_SHA and model['dtype'] == 'float16'
            assert model['rope_scaling']['effective']['attention_factor'] == 1.0
            readiness_text_differences += int(r['problem'] != manifest['input_text'])
            assert tokenizer.apply_chat_template([{'role':'user','content':manifest['input_text']}], tokenize=False, add_generation_prompt=True) == manifest['rendered_prompt']
            ids, positions = render_prompt(tokenizer, manifest['input_text'])
            q = np.zeros(len(ids), np.uint8); q[positions] = 1
            assert np.array_equal(ids.numpy(), h['prompt_ids'][:]) and np.array_equal(q, h['q_mask'][:]), ('prompt parity', i, r['case_id'], len(ids), len(h['prompt_ids']), len(positions), int(h['q_mask'][:].sum()))
            q_parity += 1
            assert np.array_equal(data['phase_h_n'], h['phase_h_n'][:])
            rawkeys = sorted(k for k in h if k.startswith('raw_q_'))
            raw_available['full_or_sampled_raw_q_present' if rawkeys else 'no_raw_q_states'] += 1
            schemas[str(h['phase_h_mean'].shape)] += 1; provenances[manifest['collector_sha256']] += 1
            if i >= 426:
                payload = json.loads(h.attrs['payload'])
                hashes = {}
                for n in ('phase_h_n', 'phase_h_mean', 'phase_h_m2', 'q_mask'):
                    a = h[n][:]; sha = hashlib.sha256(a.tobytes()).hexdigest(); p = payload[n]
                    assert list(a.shape) == p['shape'] and str(a.dtype) == p['dtype'] and sha == p['sha256'] and np.isfinite(a).all()
                    hashes[n] = sha
                assert digest(path) == r['sha256']
                extra_receipts.append(dict(case_id=r['case_id'], family_id=r['family_id'], historical_robust=r['historical_robust'], whole_h5_sha256=r['sha256'], payload_sha256=hashes, counts=data['phase_h_n'].tolist()))
        if (i+1) % 100 == 0: print('CPU audited cases', i+1, flush=True)
    receipt = dict(status='CPU_prepared_no_predictor_fit_or_evaluation', scientific_fits=0, scientific_evaluations=0,
                   cases=428, families=72, family_balance=dict(Counter(frozen['family_labels'].values())), row_balance=dict(Counter(r['historical_robust'] for r in rows)),
                   historic_cases=426, source_array_hashes=array_hashes, historical_preparation_sha256=digest(HIST / 'preparation-receipt.json'),
                   ready_csv_sha256=digest(CORPUS / 'ready.csv'), freeze_sha256=digest(FREEZE), extra_cases=extra_receipts,
                   unchanged_historic_rows_and_family_labels=True, full428_prompt_ids_qmask_parity=q_parity,
                   full428_feature_arithmetic_exact=True, covariate_constant=mask.tolist(), summary_schemas=dict(schemas), collector_versions=dict(provenances),
                   individual_Q_token_states_inventory=dict(raw_available), ready_problem_text_differs_from_actual_manifest_input=readiness_text_differences, seconds=time.time()-start,
                   claim_scope='Historical426 source cache bytes rechecked against accepted preparation receipt; all428 actual manifest.input_text+rendered_prompt+promptIDs+qmask+counts checked; readyCSVproblem can differ in Unicode and is not treated as actual collection text; new2 wholeH5+selectedpayloadSHA checked; no full426H5 rehash in this preparation')
    save(PRIVATE / 'preparation-receipt.json', receipt)
    save(PRIVATE / 'protocol.json', protocol)
    cpu_contract = read(PRIVATE / 'cpu-contract-receipt.json')
    packet = dict(status='actual_code_CPU_prepared_no_new_fit_or_eval_awaiting_fresh_PRE', objective='Fixed full428-data phase_0_h refit and new DeepSeek-only Codabench submission',
                  code_sha256=code_hashes(), canonical_collector_sha256={str(CANON / n):digest(CANON/n) for n in ('_collector.py','features.py','_activation_store.py')},
                  receipt_path=str(PRIVATE / 'preparation-receipt.json'), receipt_sha256=digest(PRIVATE / 'preparation-receipt.json'),
                  protocol_path=str(PRIVATE / 'protocol.json'), protocol_sha256=digest(PRIVATE / 'protocol.json'), protocol=protocol,
                  data=receipt, CPU_contract=cpu_contract, CPU_contract_sha256=digest(PRIVATE / 'cpu-contract-receipt.json'), method=dict(inputs='Q(question) fully-contained offset tokens only; all36 post-residual decoder-block h states before globalfinalnorm; nativeFP16 then sequentialCPUFP32Welford',
                    shape='36blocks x (4096means +4096samplevariance); variance=M2/(n-1) inFP64 then roundFP32 before FP64signedlog',
                    training_transform='Current all428 train only, equal totalfamily weights, weighted coordinate mean/SD acrossblocks, floorSD.001, missingtrainmean, clip+-20; no PCA/extra feature selection',
                    covariates='8 phase missingn0/n<=1 indicators checked constant on all428; normalize trainingconstant values at inference. Q<=1 falls backFalse. R/A/G unknown beforegeneration held at trainingconstant (explicit transfer assumption); no counts/length input.',
                    head='Shared8192→32GELU; GRU32→16 over36blocks; concat8cov;24→16GELU,dropout.1,16→1; sigmoid threshold.5',
                    loss='CaseBCE equal totalweightperfamily (72families); AdamW; batch16; gradclip1; seed42; fixed5epochs and inner-only frozenLR schedule',
                    inference='one exact fullchatprefill use_cacheTrue; no generatedtokens; noEOScondition at serving; training examples selectedEOS historically; oneprobability→boolean per suppliedproblem',
                    model_id=MODEL_ID, revision=REVISION, tokenizer_sha256=TOKENIZER_SHA, rope='LegacyYARN attentionfactor1.0; pinnedoffline nativeFP16',
                    unsupported_models='fixedFalse; no transferred probe'),
                  metrics=dict(training='Full428 refit has no held-out accuracy claim. Do not compare training predictions with historicalvalidation.',
                    historical='Only prior426cases/72families familyOOF diagnostics are historical. Pooled72 familyACC=BA if36/36labels; rowACC differs when unequalcaseclasscounts. Mean10foldACC need not equal foldBA.',
                    remote='Codabench eachsuppliedproblem boolean; overallscore and DeepSeekpermodelscore are distinct. OthermodelsFalse affects overall; remote hidden denominators must be read explicitly.'),
                  resources=dict(fits=1, device='nativeCUDA RTX3060Ti only after PRE/rootgate', training_wallclock_seconds=900, outer_process_timeout_seconds=1200,
                    GPU_reserve_MiB=2500, estimated_training_input_bytes=428*36*8192*4, estimated_head_parameters=cpu_contract['head_parameters'],
                    others='No other process termination, no downloads, no Kaggle, no paidcompute', remote='Prior competition3600sworker limit;3450s sharedinternaldeadline; single96GBGPU runtime access cannot be proven byCPUtoy'),
                  package=dict(allowlist=['solution.py','phase_features.py','phase_predictor.py','small.txt','artifacts/full-data.npz','artifacts/metadata.json'], excludes='tasks labels privateIDs folds rawactivations rawlogs keys backboneweights packages', archive='not built until training+POST'),
                  limitations=['NativeLLMnumerical equivalence on remote runtime unmeasured; pinnedcollector semantics andCPUinputarithmetic verified.', 'Localbackbone weights absent from previous verifiedsnapshot; no localLLMtest or download planned.', 'Maskconstant transfer forR/A/G is a servingassumption, cannot claim robustness tounseenmissingpatterns.', 'Existing963021 untouched; newsubmission only afterfreshPRE remarks and independentPOST review.'],
                  gate='Before fit: fresh one-shotGPT6Sol with only thisneutralpacket+actualfiles, root deliversremarks and resolvesmaterialerrors, then matchinggate. Aftertraining: anotherfresh independentPOST beforeacceptedresult/submit.')
    save(PRIVATE / 'neutral-pre-review-packet.json', packet)
    print(json.dumps(dict(packet=str(PRIVATE / 'neutral-pre-review-packet.json'), sha256=digest(PRIVATE / 'neutral-pre-review-packet.json'), status=packet['status'])))

class Limit:
    def __init__(self, deadline): self.deadline = deadline
    def check(self, reserve=0):
        if time.time() >= self.deadline: raise TimeoutError('Fixed900s fit time budget exhausted')

def train():
    packet_path = PRIVATE / 'neutral-pre-review-packet.json'; packet = read(packet_path); gate = read(PRIVATE / 'root-pre-gate.json')
    assert gate.get('approved') is True and gate.get('fresh_sol_review') and gate.get('remarks_delivered_to_user')
    assert gate['packet_sha256'] == digest(packet_path) and packet['code_sha256'] == code_hashes()
    assert digest(PRIVATE / 'protocol.json') == packet['protocol_sha256'] and digest(PRIVATE / 'preparation-receipt.json') == packet['receipt_sha256']
    np, torch, h5py, historic, mask, logged_features = modules(); torch.set_num_threads(4)
    rows, extra, _ = inputs(); protocol = read(PRIVATE / 'protocol.json')
    assert digest(CORPUS / 'ready.csv') == packet['data']['ready_csv_sha256'] and digest(FREEZE) == packet['data']['freeze_sha256']
    for name, sha in packet['data']['source_array_hashes'].items(): assert digest(HIST / name) == sha
    verified_extra_inputs = verify_extra_inputs(extra, packet)
    folder = PRIVATE / 'fit'
    if folder.exists(): raise RuntimeError('Existing fit directory: inspect retained attempt; no silent retry')
    folder.mkdir(parents=True); started = time.time(); receipt = dict(status='started', started_unix=started, packet_sha256=digest(packet_path), protocol=protocol, train_case_ids=[r['case_id'] for r in rows], training_cases=428, training_families=72, verified_extra_inputs=verified_extra_inputs)
    save(folder / 'receipt.json', receipt)
    try:
        _, diagnostics = historic._fit(View(rows, protocol['config'], np, h5py), list(range(428)), [], protocol['config'], 'cuda', Limit(started+900), folder, seed=protocol['seed'], target_epochs=protocol['epochs'], refit_schedule=protocol['lr_schedule'])
        receipt.update(status='completed', diagnostics=diagnostics, finished_unix=time.time(), seconds=time.time()-started, checkpoint_sha256=digest(folder/'best.pt'), transform_sha256=digest(folder/'transform.npz'))
        save(folder / 'receipt.json', receipt)
    except BaseException as error:
        receipt.update(status='failed', finished_unix=time.time(), error_type=type(error).__name__, error=str(error))
        save(folder / 'receipt.json', receipt); raise
    print(json.dumps(dict(status='completed_awaiting_POST', epochs=diagnostics['epochs'], seconds=receipt['seconds'])))

def export():
    np, torch, h5py, historic, mask, logged_features = modules()
    receipt = read(PRIVATE/'fit/receipt.json'); assert receipt['status']=='completed'
    checkpoint = torch.load(PRIVATE/'fit/best.pt', map_location='cpu', weights_only=True)
    with np.load(PRIVATE/'fit/transform.npz', allow_pickle=False) as data:
        payload = {k:data[k].copy() for k in ('mean','scale','cov_mean','cov_scale')}
    payload.update({'weight:'+k:v.cpu().numpy() for k,v in checkpoint['model'].items()})
    artifact = SOLUTION/'artifacts'; artifact.mkdir(exist_ok=True)
    np.savez_compressed(artifact/'full-data.npz', **payload)
    save(artifact/'metadata.json', dict(method='phase_0_h_full428_fixed_refit', model='deepseek-ai/DeepSeek-R1-0528-Qwen3-8B', cases=428,families=72,threshold=.5,epochs=receipt['protocol']['epochs'], unsupported_models='fixedFalse', constant_missing_masks=mask.tolist(), remote_unit='one supplied problem'))
    from phase_predictor import Predictor
    predictor=Predictor()
    assert all(torch.equal(v,checkpoint['model'][k]) for k,v in predictor.model.state_dict().items())
    allowed=['solution.py','phase_features.py','phase_predictor.py','small.txt','artifacts/full-data.npz','artifacts/metadata.json']
    archive=PRIVATE/'deepseek-phase-q-full428-small.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name in allowed: z.write(SOLUTION/name,name)
    with zipfile.ZipFile(archive) as z: assert sorted(z.namelist())==sorted(allowed) and z.testzip() is None
    save(PRIVATE/'zip-receipt.json',dict(path=str(archive),sha256=digest(archive),bytes=archive.stat().st_size,members=allowed,tensor_export_exact=True))
    print(json.dumps(dict(archive=str(archive),sha256=digest(archive),bytes=archive.stat().st_size)))

if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','train','export']);args=parser.parse_args()
    {'prepare':prepare,'train':train,'export':export}[args.action]()
