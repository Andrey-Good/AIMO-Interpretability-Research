"""First frozen view head, then separate tiny probability-sequence head."""
from __future__ import annotations
from collections import Counter
import copy
import random
import time
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_sequence
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss, roc_auc_score, brier_score_loss
from research.matched_sequence_features import arrays, Scale, source_path, ordered_sequence, pooled_statistics
from research.matched_sequence__support import CACHE, save, digest, object_sha

MAX_EPOCHS = 48
MICRO_VIEWS = 4
ACCUMULATE_CASES = 8


def mass_for(rows):
    counts = Counter(r['family_id'] for r in rows)
    return {r['case_id']: 1/len(counts)/counts[r['family_id']] for r in rows}


def scores(rows, probabilities):
    if len(rows) != len(probabilities) or len({r['case_id'] for r in rows}) != len(rows):
        raise ValueError('Case alignment/uniqueness')
    groups = {}; labels = {}
    for row, p in zip(rows, probabilities):
        if not np.isfinite(p) or p < 0 or p > 1:
            raise ValueError('Invalid probability')
        f = row['family_id']; y = int(row['historical_robust'] == 'True')
        if f in labels and labels[f] != y:
            raise ValueError('Inconsistent family labels')
        groups.setdefault(f, []).append(float(p)); labels[f] = y
    ids = sorted(groups); y = np.array([labels[f] for f in ids]); p = np.array([np.mean(groups[f]) for f in ids])
    return (dict(accuracy=float(accuracy_score(y, p >= .5)), balanced_accuracy=float(balanced_accuracy_score(y, p >= .5)),
                 logloss=float(log_loss(y, np.clip(p, 1e-7, 1-1e-7), labels=[0, 1])),
                 AUROC=float(roc_auc_score(y, p)) if len(set(y)) == 2 else None,
                 Brier=float(brier_score_loss(y, p)), families=len(ids), threshold=.5), ids, y, p)


class FirstHead(nn.Module):
    def __init__(self, width, config):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(width, config['projection']), nn.GELU())
        self.gru = nn.GRU(config['projection'], config['hidden'], batch_first=True)
        self.linear = nn.Linear(config['hidden']+8, 1)

    def forward(self, sequences, cov):
        packed = pack_sequence([self.project(x) for x in sequences], enforce_sorted=False)
        _, h = self.gru(packed)
        return self.linear(torch.cat((h[-1], cov), 1)).flatten()


class SecondHead(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        if hidden not in (2, 4):
            raise ValueError('Only predeclared micro GRU hidden2/4')
        self.gru = nn.GRU(1, hidden, batch_first=True)
        self.linear = nn.Linear(hidden, 1)

    def forward(self, sequences):
        # No padding enters the recurrent computation; one final linear output.
        _, h = self.gru(pack_sequence(sequences, enforce_sorted=False))
        return self.linear(h[-1]).flatten()


def frozen(model):
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False); parameter.grad = None
    return model


def checkpoint(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.pt.tmp')
    torch.save(value, tmp); tmp.replace(path)


@torch.no_grad()
def predict_views(model, scale, rows, config, device, guard, model_name, split_role, provenance=None):
    guard.require_protected(); model.eval(); result = []
    for row in rows:
        guard.check([source_path(row)]); x, indices, cov, metadata = arrays(row, config)
        records = []
        for start in range(0, len(indices), MICRO_VIEWS):
            ix = indices[start:start+MICRO_VIEWS]
            guard.allocation(device, sum(len(a) for a in ix)*(x.shape[1]+config['projection']+config['hidden'])*4*24+128*1024**2)
            seq = [torch.from_numpy(scale.transform(x[a])).to(device) for a in ix]
            c = torch.from_numpy(np.stack([scale.covariates(cov)]*len(ix))).to(device)
            logits = model(seq, c).cpu().numpy(); p = torch.sigmoid(torch.from_numpy(logits)).numpy()
            if not np.isfinite(logits).all():
                raise ValueError('Nonfinite frozen view inference')
            for a, logit, prob in zip(ix, logits, p):
                records.append(dict(probability=float(prob), logit=float(logit), length=len(a),
                                    weight=len(a)/len(x), selected_ranks=[int(i) for i in a],
                                    original_positions=[metadata[int(i)]['original_position'] for i in a],
                                    roles=[metadata[int(i)]['role'] for i in a],
                                    metadata=[metadata[int(i)] for i in a], mask=[True]*len(a)))
        case_probability = sum(r['probability']*r['weight'] for r in records)
        result.append(dict(case_id=row['case_id'], family_id=row['family_id'],
                           label=int(row['historical_robust'] == 'True'), probability=case_probability,
                           split_role=split_role, source_model_name=model_name, source=config['source'],
                           source_sha256=row['sha256'], provenance=provenance, views=records))
    return result


def derive_schedule(receipts):
    if len(receipts) != 3 or any(r['best_epoch'] < 1 for r in receipts):
        raise ValueError('Exactly three own-inner first-head receipts required')
    epochs = max(1, int(np.median([r['best_epoch'] for r in receipts])))
    traces = []
    for receipt in receipts:
        lr = [r['lr'] for r in receipt['history']]
        traces.append(lr[:epochs]+[lr[-1]]*max(0, epochs-len(lr)))
    return epochs, np.median(traces, axis=0).tolist()


def fit_first(train, validation, config, device, guard, name, context, seed,
              fixed_schedule=None, pilot=False, timing_validation=None):
    from research.matched_sequence_experiment import validate_fit
    guard.require_protected(); validate_fit(train, validation, config, context, guard, pilot)
    path = CACHE/'fits'/name/'receipt.json'
    if path.exists():
        raise RuntimeError('Exact fit already attempted; no silent replay')
    if {r['family_id'] for r in train} & {r['family_id'] for r in validation}:
        raise ValueError('Train/validation family leakage')
    if fixed_schedule is not None and validation:
        raise ValueError('Fixed refit cannot select on validation')
    epochs = 2 if pilot else fixed_schedule[0] if fixed_schedule else MAX_EPOCHS
    if fixed_schedule and (len(fixed_schedule[1]) != epochs or not 1 <= epochs <= MAX_EPOCHS):
        raise ValueError('Invalid own-inner fixed epoch/LR schedule')
    began = time.perf_counter()
    receipt = dict(status='started', name=name, config=config, context=context, seed=seed,
                   train_case_ids=[r['case_id'] for r in train], validation_case_ids=[r['case_id'] for r in validation],
                   pilot=pilot, max_epochs=epochs, max_policy_epochs=48, patience=config['patience'], history=[],
                   fitted_families=sorted({r['family_id'] for r in train}), post_review_accepted=False)
    save(path, receipt)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(4)
    guard.allocation(device)
    scale_start = time.perf_counter(); scale = Scale().fit(train, config, guard)
    receipt['scaler_seconds'] = time.perf_counter()-scale_start
    model = FirstHead(len(scale.mean), config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['wd'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=.5, patience=3, min_lr=1e-5)
    weights = mass_for(train); best = float('inf'); best_epoch = 0; best_state = None
    try:
        for epoch in range(1, epochs+1):
            guard.check(); start = time.perf_counter(); model.train(); loss_sum = 0.; seen = 0
            if fixed_schedule:
                for group in optimizer.param_groups:
                    group['lr'] = fixed_schedule[1][epoch-1]
            order = np.random.permutation(len(train)); optimizer.zero_grad(set_to_none=True)
            for ri, row_index in enumerate(order):
                row = train[int(row_index)]; guard.check([source_path(row)])
                x, indices, c, _ = arrays(row, config)
                for start_view in range(0, len(indices), MICRO_VIEWS):
                    ix = indices[start_view:start_view+MICRO_VIEWS]
                    guard.allocation(device, sum(len(a) for a in ix)*(x.shape[1]+config['projection']+config['hidden'])*4*24+128*1024**2)
                    sequences = [torch.from_numpy(scale.transform(x[a])).to(device) for a in ix]
                    cov = torch.from_numpy(np.stack([scale.covariates(c)]*len(ix))).to(device)
                    logits = model(sequences, cov); y = float(row['historical_robust'] == 'True')
                    bce = nn.functional.binary_cross_entropy_with_logits(logits, torch.full_like(logits, y), reduction='none')
                    mass = torch.tensor([weights[row['case_id']]*len(a)/len(x) for a in ix], device=device)
                    raw = (bce*mass).sum()
                    if not torch.isfinite(raw):
                        raise ValueError('Nonfinite loss; stop series')
                    (raw*len(train)/ACCUMULATE_CASES).backward(); loss_sum += float(raw.detach().cpu()); seen += len(ix)
                if (ri+1) % ACCUMULATE_CASES == 0 or ri+1 == len(order):
                    guard.allocation(device); nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                        raise ValueError('Nonfinite gradient; stop series')
                    optimizer.step(); optimizer.zero_grad(set_to_none=True)
            record = dict(epoch=epoch, lr=float(optimizer.param_groups[0]['lr']), views_seen=seen,
                          train_online_family_case_view_BCE=loss_sum, training_seconds=time.perf_counter()-start)
            eval_start = time.perf_counter()
            if validation and not pilot:
                predictions = predict_views(model, scale, validation, config, device, guard, name, 'inner_validation')
                metric = scores(validation, [r['probability'] for r in predictions])[0]
                record['inner_family_metrics'] = metric; value = metric['logloss']
                if value < best-1e-6:
                    best = value; best_epoch = epoch; best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
                scheduler.step(value)
            else:
                best_epoch = epoch; best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            if pilot and timing_validation:
                predict_views(model, scale, timing_validation, config, device, guard, name, 'timing_only_discarded')
            record['inference_seconds'] = time.perf_counter()-eval_start
            receipt['history'].append(record); receipt['best_epoch'] = best_epoch
            io_start = time.perf_counter(); save(path, receipt)
            checkpoint(CACHE/'fits'/name/('timing-only.pt' if pilot else 'best.pt'),
                       dict(state=best_state, scale=vars(scale), receipt=receipt, timing_only_no_scientific_reuse=pilot))
            record['checkpoint_receipt_IO_seconds'] = time.perf_counter()-io_start
            record['epoch_total_seconds'] = time.perf_counter()-start
            if validation and not fixed_schedule and epoch-best_epoch >= config['patience']:
                receipt['stop_reason'] = 'own_inner_LL_plateau'; break
        model.load_state_dict(best_state); frozen(model)
        receipt.update(status='complete', seconds=time.perf_counter()-began,
                       stop_reason=receipt.get('stop_reason', 'timing_exact2' if pilot else 'fixed_inner_derived_refit' if fixed_schedule else 'explicit_max48'))
        save(path, receipt)
        provenance = dict(fit_name=name, config_sha256=object_sha(config), scaler_sha256=object_sha({k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in vars(scale).items()}))
        if not pilot:
            checkpoint(CACHE/'fits'/name/'best.pt', dict(state=best_state, scale=vars(scale), receipt=receipt))
            provenance['checkpoint_sha256'] = digest(CACHE/'fits'/name/'best.pt')
        return model, scale, receipt, provenance
    except BaseException as error:
        receipt.update(status='failed', error=str(error), seconds=time.perf_counter()-began)
        save(path, receipt); raise


def sequences_from(records):
    return [torch.from_numpy(ordered_sequence(r['views'])).detach() for r in records]


def logistic_features(records, kind):
    if kind == 'pooled_logistic':
        return np.stack([pooled_statistics(ordered_sequence(r['views'])) for r in records])
    if kind == 'phase_concat':
        if any(len(r['views']) > 3 for r in records):
            raise ValueError('Only two/three phase-view probabilities for concat')
        x = np.zeros((len(records), 6), dtype=np.float64)
        for i, r in enumerate(records):
            p = ordered_sequence(r['views']).flatten(); x[i, :len(p)] = p; x[i, 3:3+len(p)] = 1
        return x
    raise ValueError(kind)


def validate_meta_inputs(train, train_records, validation, validation_records, protocol):
    if [r['case_id'] for r in train] != [r['case_id'] for r in train_records]:
        raise ValueError('Meta train alignment')
    batches = validation_records if protocol == 'crossfit' else [validation_records]
    for records in batches:
        if [r['case_id'] for r in validation] != [r['case_id'] for r in records]:
            raise ValueError('Meta validation alignment')
    if {r['family_id'] for r in train} & {r['family_id'] for r in validation}:
        raise ValueError('Meta train/evaluation family overlap')
    for record in train_records:
        fitted = set(record['first_fitted_families'])
        if protocol == 'crossfit' and record['family_id'] in fitted:
            raise ValueError('Crossfit head saw its held family')
        if protocol == 'in_sample' and record['family_id'] not in fitted:
            raise ValueError('Ordinary in-sample candidate changed protocol')
        if fitted & {r['family_id'] for r in validation}:
            raise ValueError('First head saw external validation families')


@torch.no_grad()
def predict_second(model, records, kind, device, guard):
    guard.require_protected(); guard.allocation(device)
    if kind == 'weighted_mean':
        return np.array([r['probability'] for r in records])
    if kind in ('pooled_logistic', 'phase_concat'):
        return model.predict_proba(logistic_features(records, kind))[:, 1]
    model.eval(); sequences = [x.to(device) for x in sequences_from(records)]
    return torch.sigmoid(model(sequences)).cpu().numpy()


def predict_second_protocol(model, records, kind, protocol, device, guard):
    if protocol == 'crossfit':
        if len(records) != 3:
            raise ValueError('Crossfit apply all three fold heads, average case predictions')
        return np.mean([predict_second(model, batch, kind, device, guard) for batch in records], axis=0)
    return predict_second(model, records, kind, device, guard)


def fit_second(train, train_records, validation, validation_records, kind, protocol,
               device, guard, name, seed, fixed_schedule=None):
    guard.require_protected(); validate_meta_inputs(train, train_records, validation, validation_records, protocol)
    path = CACHE/'meta'/name/'receipt.json'
    if path.exists():
        raise RuntimeError('Meta fit already attempted; preserve receipt')
    receipt = dict(status='started', kind=kind, protocol=protocol, seed=seed,
                   train_case_ids=[r['case_id'] for r in train], validation_case_ids=[r['case_id'] for r in validation],
                   input_hashes=[object_sha(r) for r in train_records], history=[], post_review_accepted=False)
    save(path, receipt); began = time.perf_counter()
    if kind == 'weighted_mean':
        receipt.update(status='complete', best_epoch=0, seconds=0.); save(path, receipt)
        return None, receipt
    mass = mass_for(train); weights = np.array([mass[r['case_id']] for r in train]); y = np.array([int(r['historical_robust'] == 'True') for r in train])
    if kind in ('pooled_logistic', 'phase_concat'):
        guard.check(); model = LogisticRegression(C=1., solver='liblinear', max_iter=1000, random_state=seed)
        model.fit(logistic_features(train_records, kind), y, sample_weight=weights*len(train))
        if np.any(model.n_iter_ >= model.max_iter):
            raise RuntimeError('Regularized logistic reached iteration cap')
        receipt.update(status='complete', best_epoch=0, seconds=time.perf_counter()-began); save(path, receipt)
        import pickle
        target = CACHE/'meta'/name/'model.pkl'; target.write_bytes(pickle.dumps(model))
        return model, receipt
    hidden = {'gru2': 2, 'gru4': 4}[kind]
    torch.manual_seed(seed); model = SecondHead(hidden).to(device)
    sequences = [x.to(device) for x in sequences_from(train_records)]
    y = torch.tensor(y, dtype=torch.float32, device=device); weight = torch.tensor(weights, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.1)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=.5, patience=3, min_lr=1e-5)
    best = float('inf'); best_epoch = 0; best_state = None
    epochs = fixed_schedule[0] if fixed_schedule else MAX_EPOCHS
    if not validation and fixed_schedule is None:
        raise ValueError('Outer second head needs frozen own-inner schedule')
    for epoch in range(1, epochs+1):
        guard.check(); guard.allocation(device); model.train()
        if fixed_schedule:
            for group in optimizer.param_groups:
                group['lr'] = fixed_schedule[1][epoch-1]
        optimizer.zero_grad(set_to_none=True); loss = (nn.functional.binary_cross_entropy_with_logits(model(sequences), y, reduction='none')*weight).sum()
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite meta loss')
        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
        record = dict(epoch=epoch, lr=optimizer.param_groups[0]['lr'], train_family_case_BCE=float(loss.detach().cpu()))
        if validation:
            p = predict_second_protocol(model, validation_records, kind, protocol, device, guard); value = scores(validation, p)[0]['logloss']
            record['inner_family_LL'] = value
            if value < best-1e-6:
                best = value; best_epoch = epoch; best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            scheduler.step(value)
        else:
            best_epoch = epoch; best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        receipt['history'].append(record); receipt['best_epoch'] = best_epoch; save(path, receipt)
        if validation and epoch-best_epoch >= 8:
            break
    model.load_state_dict(best_state); frozen(model)
    receipt.update(status='complete', seconds=time.perf_counter()-began); save(path, receipt)
    checkpoint(CACHE/'meta'/name/'best.pt', dict(state=best_state, receipt=receipt))
    return model, receipt


def paired_family_ci(y, candidate, reference, seed=1042, repeats=5000):
    rng = np.random.default_rng(seed); classes = [np.flatnonzero(y == k) for k in (0, 1)]
    def delta(ix):
        a = scores_from_family(y[ix], candidate[ix]); b = scores_from_family(y[ix], reference[ix])
        return [a[k]-b[k] for k in ('accuracy', 'balanced_accuracy', 'logloss', 'AUROC', 'Brier')]
    values = [delta(np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in classes])) for _ in range(repeats)]
    return dict(unit='family', seed=seed, repeats=repeats, metrics=['accuracy', 'balanced_accuracy', 'logloss', 'AUROC', 'Brier'],
                delta=delta(np.arange(len(y))), ci95=np.quantile(values, [.025, .975], axis=0).tolist(),
                limitation='Fixed predictions on previously examined cohort; excludes checkpoint/split/seed/retraining and multiplicity uncertainty')


def scores_from_family(y, p):
    return dict(accuracy=float(accuracy_score(y, p >= .5)), balanced_accuracy=float(balanced_accuracy_score(y, p >= .5)),
                logloss=float(log_loss(y, np.clip(p, 1e-7, 1-1e-7), labels=[0, 1])),
                AUROC=float(roc_auc_score(y, p)), Brier=float(brier_score_loss(y, p)))
