"""Archived frozen first Head and fixed mean/logistic/GRU4 comparison method."""
from __future__ import annotations
from collections import Counter
import copy
import time
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_sequence
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss, roc_auc_score, brier_score_loss
from research.second_gru_comparison_features import arrays, Scale, source_path, ordered_sequence, pooled_statistics
from research.second_gru_comparison__support import save, digest, object_sha
CACHE = None
MAX_EPOCHS = 48
MICRO_VIEWS = 4

class Head(nn.Module):

    def __init__(self, width, config):
        super().__init__()
        self.historical = config['source'] == 'phase_q_historical'
        projected = config['projection']
        self.project = nn.Sequential(nn.Linear(width, projected), nn.GELU()) if projected else nn.Identity()
        self.gru = nn.GRU(projected or width, config['hidden'], batch_first=True)
        self.linear = nn.Sequential(nn.Linear(config['hidden'] + 8, 16), nn.GELU(), nn.Dropout(0.1), nn.Linear(16, 1)) if self.historical else nn.Linear(config['hidden'] + 8, 1)

    def forward(self, arrays, covariates):
        packed = pack_sequence([self.project(x) for x in arrays], enforce_sorted=False)
        _, h = self.gru(packed)
        return self.linear(torch.cat((h[-1], covariates), dim=1)).flatten()

def mass_for(rows):
    counts = Counter((r['family_id'] for r in rows))
    return {r['case_id']: 1 / len(counts) / counts[r['family_id']] for r in rows}

def scores(rows, probabilities):
    if len(rows) != len(probabilities) or len({r['case_id'] for r in rows}) != len(rows):
        raise ValueError('Case alignment/uniqueness')
    groups = {}
    labels = {}
    for row, p in zip(rows, probabilities):
        if not np.isfinite(p) or p < 0 or p > 1:
            raise ValueError('Invalid probability')
        f = row['family_id']
        y = int(row['historical_robust'] == 'True')
        if f in labels and labels[f] != y:
            raise ValueError('Inconsistent family labels')
        groups.setdefault(f, []).append(float(p))
        labels[f] = y
    ids = sorted(groups)
    y = np.array([labels[f] for f in ids])
    p = np.array([np.mean(groups[f]) for f in ids])
    return (dict(accuracy=float(accuracy_score(y, p >= 0.5)), balanced_accuracy=float(balanced_accuracy_score(y, p >= 0.5)), logloss=float(log_loss(y, np.clip(p, 1e-07, 1 - 1e-07), labels=[0, 1])), AUROC=float(roc_auc_score(y, p)) if len(set(y)) == 2 else None, Brier=float(brier_score_loss(y, p)), families=len(ids), threshold=0.5), ids, y, p)

class SecondHead(nn.Module):

    def __init__(self, hidden):
        super().__init__()
        if hidden not in (2, 4):
            raise ValueError('Only predeclared micro GRU hidden2/4')
        self.gru = nn.GRU(1, hidden, batch_first=True)
        self.linear = nn.Linear(hidden, 1)

    def forward(self, sequences):
        _, h = self.gru(pack_sequence(sequences, enforce_sorted=False))
        return self.linear(h[-1]).flatten()

def frozen(model):
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    return model

def checkpoint(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.pt.tmp')
    torch.save(value, tmp)
    tmp.replace(path)

@torch.no_grad()
def predict_views(model, scale, rows, config, device, guard, model_name, split_role, provenance=None):
    guard.require_protected()
    model.eval()
    result = []
    for row in rows:
        guard.check([source_path(row)])
        x, indices, cov, metadata = arrays(row, config)
        records = []
        for start in range(0, len(indices), MICRO_VIEWS):
            ix = indices[start:start + MICRO_VIEWS]
            guard.allocation(device, sum((len(a) for a in ix)) * (x.shape[1] + config['projection'] + config['hidden']) * 4 * 24 + 128 * 1024 ** 2)
            seq = [torch.from_numpy(scale.transform(x[a])).to(device) for a in ix]
            c = torch.from_numpy(np.stack([scale.covariates(cov)] * len(ix))).to(device)
            logits = model(seq, c).cpu().numpy()
            p = torch.sigmoid(torch.from_numpy(logits)).numpy()
            if not np.isfinite(logits).all():
                raise ValueError('Nonfinite frozen view inference')
            for a, logit, prob in zip(ix, logits, p):
                records.append(dict(probability=float(prob), logit=float(logit), length=len(a), weight=len(a) / len(x), selected_ranks=[int(i) for i in a], original_positions=[metadata[int(i)]['original_position'] for i in a], roles=[metadata[int(i)]['role'] for i in a], metadata=[metadata[int(i)] for i in a], mask=[True] * len(a)))
        case_probability = sum((r['probability'] * r['weight'] for r in records))
        result.append(dict(case_id=row['case_id'], family_id=row['family_id'], label=int(row['historical_robust'] == 'True'), probability=case_probability, split_role=split_role, source_model_name=model_name, source=config['source'], source_sha256=row['sha256'], provenance=provenance, views=records))
    return result

def sequences_from(records):
    return [torch.from_numpy(ordered_sequence(r['views'])).detach() for r in records]

def logistic_features(records, kind):
    if kind == 'pooled_logistic':
        return np.stack([pooled_statistics(ordered_sequence(r['views'])) for r in records])
    if kind == 'phase_concat':
        if any((len(r['views']) > 3 for r in records)):
            raise ValueError('Only two/three phase-view probabilities for concat')
        x = np.zeros((len(records), 6), dtype=np.float64)
        for i, r in enumerate(records):
            p = ordered_sequence(r['views']).flatten()
            x[i, :len(p)] = p
            x[i, 3:3 + len(p)] = 1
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
    guard.require_protected()
    guard.allocation(device)
    if kind == 'weighted_mean':
        return np.array([r['probability'] for r in records])
    if kind in ('pooled_logistic', 'phase_concat'):
        return model.predict_proba(logistic_features(records, kind))[:, 1]
    model.eval()
    sequences = [x.to(device) for x in sequences_from(records)]
    return torch.sigmoid(model(sequences)).cpu().numpy()

def predict_second_protocol(model, records, kind, protocol, device, guard):
    if protocol == 'crossfit':
        if len(records) != 3:
            raise ValueError('Crossfit apply all three fold heads, average case predictions')
        return np.mean([predict_second(model, batch, kind, device, guard) for batch in records], axis=0)
    return predict_second(model, records, kind, device, guard)

def fit_second(train, train_records, validation, validation_records, kind, protocol, device, guard, name, seed, fixed_schedule=None):
    guard.require_protected()
    validate_meta_inputs(train, train_records, validation, validation_records, protocol)
    path = CACHE / 'meta' / name / 'receipt.json'
    if path.exists():
        raise RuntimeError('Meta fit already attempted; preserve receipt')
    receipt = dict(status='started', kind=kind, protocol=protocol, seed=seed, train_case_ids=[r['case_id'] for r in train], validation_case_ids=[r['case_id'] for r in validation], input_hashes=[object_sha(r) for r in train_records], history=[], post_review_accepted=False)
    save(path, receipt)
    began = time.perf_counter()
    if kind == 'weighted_mean':
        receipt.update(status='complete', best_epoch=0, seconds=0.0)
        save(path, receipt)
        return (None, receipt)
    mass = mass_for(train)
    weights = np.array([mass[r['case_id']] for r in train])
    y = np.array([int(r['historical_robust'] == 'True') for r in train])
    if kind in ('pooled_logistic', 'phase_concat'):
        guard.check()
        model = LogisticRegression(C=1.0, solver='liblinear', max_iter=1000, random_state=seed)
        model.fit(logistic_features(train_records, kind), y, sample_weight=weights * len(train))
        if np.any(model.n_iter_ >= model.max_iter):
            raise RuntimeError('Regularized logistic reached iteration cap')
        receipt.update(status='complete', best_epoch=0, seconds=time.perf_counter() - began)
        save(path, receipt)
        import pickle
        target = CACHE / 'meta' / name / 'model.pkl'
        target.write_bytes(pickle.dumps(model))
        return (model, receipt)
    hidden = {'gru2': 2, 'gru4': 4}[kind]
    torch.manual_seed(seed)
    model = SecondHead(hidden).to(device)
    sequences = [x.to(device) for x in sequences_from(train_records)]
    y = torch.tensor(y, dtype=torch.float32, device=device)
    weight = torch.tensor(weights, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.1)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-05)
    best = float('inf')
    best_epoch = 0
    best_state = None
    epochs = fixed_schedule[0] if fixed_schedule else MAX_EPOCHS
    if not validation and fixed_schedule is None:
        raise ValueError('Outer second head needs frozen own-inner schedule')
    for epoch in range(1, epochs + 1):
        guard.check()
        guard.allocation(device)
        model.train()
        if fixed_schedule:
            for group in optimizer.param_groups:
                group['lr'] = fixed_schedule[1][epoch - 1]
        optimizer.zero_grad(set_to_none=True)
        loss = (nn.functional.binary_cross_entropy_with_logits(model(sequences), y, reduction='none') * weight).sum()
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite meta loss')
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        record = dict(epoch=epoch, lr=optimizer.param_groups[0]['lr'], train_family_case_BCE=float(loss.detach().cpu()))
        if validation:
            p = predict_second_protocol(model, validation_records, kind, protocol, device, guard)
            value = scores(validation, p)[0]['logloss']
            record['inner_family_LL'] = value
            if value < best - 1e-06:
                best = value
                best_epoch = epoch
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            scheduler.step(value)
        else:
            best_epoch = epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        receipt['history'].append(record)
        receipt['best_epoch'] = best_epoch
        save(path, receipt)
        if validation and epoch - best_epoch >= 8:
            break
    model.load_state_dict(best_state)
    frozen(model)
    receipt.update(status='complete', seconds=time.perf_counter() - began)
    save(path, receipt)
    checkpoint(CACHE / 'meta' / name / 'best.pt', dict(state=best_state, receipt=receipt))
    return (model, receipt)

def paired_family_ci(y, candidate, reference, seed=1042, repeats=5000):
    rng = np.random.default_rng(seed)
    classes = [np.flatnonzero(y == k) for k in (0, 1)]

    def delta(ix):
        a = scores_from_family(y[ix], candidate[ix])
        b = scores_from_family(y[ix], reference[ix])
        return [a[k] - b[k] for k in ('accuracy', 'balanced_accuracy', 'logloss', 'AUROC', 'Brier')]
    values = [delta(np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in classes])) for _ in range(repeats)]
    return dict(unit='family', seed=seed, repeats=repeats, metrics=['accuracy', 'balanced_accuracy', 'logloss', 'AUROC', 'Brier'], delta=delta(np.arange(len(y))), ci95=np.quantile(values, [0.025, 0.975], axis=0).tolist(), limitation='Fixed predictions on previously examined cohort; excludes checkpoint/split/seed/retraining and multiplicity uncertainty')

def scores_from_family(y, p):
    return dict(accuracy=float(accuracy_score(y, p >= 0.5)), balanced_accuracy=float(balanced_accuracy_score(y, p >= 0.5)), logloss=float(log_loss(y, np.clip(p, 1e-07, 1 - 1e-07), labels=[0, 1])), AUROC=float(roc_auc_score(y, p)), Brier=float(brier_score_loss(y, p)))
