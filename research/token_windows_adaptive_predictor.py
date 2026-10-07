"""Adaptive explicit params; initial training math and default values preserved."""
from __future__ import annotations
from collections import Counter
import copy
import random
import time
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_sequence
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss, roc_auc_score
from research.token_windows_adaptive_features import Scale, windows
from research.token_windows_candidate_config import complete_config, config_fingerprint
from research.token_windows_adaptive__support import GPU_RESERVE_BYTES, check_time, save, require_worker, code_hashes, CACHE, object_sha, read

class Head(nn.Module):
    def __init__(self, width, metadata=False, hidden_size=16):
        super().__init__()
        self.metadata = metadata
        if metadata:
            self.linear = nn.Linear(width, 1)
        else:
            self.gru = nn.GRU(width, hidden_size, batch_first=True)
            self.linear = nn.Linear(hidden_size, 1)

    def forward(self, arrays):
        if self.metadata:
            return self.linear(torch.stack([x[0] for x in arrays])).flatten()
        _, state = self.gru(pack_sequence(arrays, enforce_sorted=False))
        return self.linear(state[-1]).flatten()

def scores(rows, probabilities):
    groups = {}
    for r, p in zip(rows, probabilities):
        groups.setdefault(r['family_id'], []).append(float(p))
    labels = {r['family_id']: int(r['historical_robust'] == 'True') for r in rows}
    ids = sorted(groups)
    y = np.array([labels[f] for f in ids])
    p = np.array([np.mean(groups[f]) for f in ids])
    return dict(accuracy=float(accuracy_score(y, p >= .5)),
        balanced_accuracy=float(balanced_accuracy_score(y, p >= .5)),
        logloss=float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1])),
        AUROC=float(roc_auc_score(y, p)), families=len(ids)), ids, y, p

def resource_check(device, token_count=0):
    check_time()
    if str(device).startswith('cuda'):
        free, _ = torch.cuda.mem_get_info(device)
        # Conservative admission approximation, recalibrated from actual pilot.
        estimate = token_count * 16 * 4 * 24 + 128 * 1024**2
        if free < GPU_RESERVE_BYTES + estimate:
            raise RuntimeError('GPU reserve/admission guard: stop, do not retry unchanged')
        return int(free)
    return None

@torch.no_grad()
def predict(model, scaler, rows, config, device):
    require_worker()
    config = complete_config(config)
    candidate=next(x for x in read(CACHE/'frozen-hypotheses.json')['folds'] if x['action']=='NEW_CONCEPTUAL_CONFIG')['new_config']
    if config!=candidate or model.metadata or model.gru.hidden_size!=config['hidden_size']:
        raise RuntimeError('Only new frozen candidate inference is allowed; no old baseline inference')
    model.eval()
    values = []
    for r in rows:
        ws = windows(r, config)
        resource_check(device, sum(len(x) for x in ws))
        arrays = [torch.from_numpy(scaler.transform(x)).to(device) for x in ws]
        # Mean probabilities across windows, then mean cases within family.
        values.append(float(torch.sigmoid(model(arrays)).mean().cpu()))
    return np.array(values)

def fit(train, validation, config, device, receipt_path, max_epochs=160, fixed_epochs=None, seed=42, lr_plan=None):
    require_worker()
    config = complete_config(config)
    if max_epochs != 160 or receipt_path.exists() or receipt_path.resolve().parent!=(CACHE/'fits').resolve():
        raise RuntimeError('Exact max160/no replay/new-owned receipt required')
    plan=read(CACHE/'planned-new-fits.json')[receipt_path.name]
    if (plan['config']!=config or plan['seed']!=seed
        or plan['train_case_ids']!=[r['case_id'] for r in train]
        or plan['validation_case_ids']!=[r['case_id'] for r in validation]
        or plan['train_rows_sha256']!=object_sha(train) or plan['validation_rows_sha256']!=object_sha(validation)):
        raise RuntimeError('Only exact frozen fold06 inner/refit scope allowed')
    if fixed_epochs is not None:
        if type(fixed_epochs) is not int or not 1<=fixed_epochs<=160:
            raise RuntimeError('Inner-derived refit epochs must remain within160')
        winner=next(x for x in read(CACHE/'frozen-winners.json')['folds'] if x['outer_fold']==6)
        if winner['selected_config']!=config or winner['refit_epochs']!=fixed_epochs or winner['refit_lr_plan']!=lr_plan:
            raise RuntimeError('Refit must use frozen own-inner-derived winner schedule')
    elif validation==[]:
        raise RuntimeError('Refit epoch plan required')
    resource_check(device)
    assert not {r['family_id'] for r in train} & {r['family_id'] for r in validation}
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if str(device).startswith('cuda'):
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)
    torch.set_num_threads(4)
    scaler = Scale().fit(train, config)
    metadata = config['name'] == 'length_metadata'
    resource_check(device)
    model = Head(len(scaler.mean), metadata, config['hidden_size']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=.5, patience=5, min_lr=1e-5)
    counts = Counter(r['family_id'] for r in train)
    # With case sampling uniform, weighted mean BCE gives each family equal mass.
    weights = {r['case_id']: len(train) / len(counts) / counts[r['family_id']] for r in train}
    batch_cases = 1 if config['width'] is None and not metadata else 8
    best_loss, best_epoch, best_state = float('inf'), 0, None
    history, begun, free_min = [], time.monotonic(), None
    epochs = fixed_epochs if fixed_epochs is not None else max_epochs
    stopped = 'refit_inner_derived_epochs' if fixed_epochs else 'not_converged_epoch_budget'
    for epoch in range(1, epochs + 1):
        resource_check(device)
        if lr_plan is not None:
            for group in optimizer.param_groups:
                group['lr'] = lr_plan[epoch - 1]
        model.train()
        order = np.random.permutation(len(train))
        loss_sum = 0.
        for start in range(0, len(order), batch_cases):
            batch = [train[int(i)] for i in order[start:start + batch_cases]]
            arrays, labels, mass = [], [], []
            for r in batch:
                ws = windows(r, config)
                arrays.extend(torch.from_numpy(scaler.transform(x)) for x in ws)
                labels.extend([float(r['historical_robust'] == 'True')] * len(ws))
                mass.extend([weights[r['case_id']] / len(ws) / len(batch)] * len(ws))
            free = resource_check(device, sum(len(x) for x in arrays))
            if free is not None:
                free_min = free if free_min is None else min(free_min, free)
            arrays = [x.to(device) for x in arrays]
            resource_check(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(arrays)
            losses = nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor(labels, device=device), reduction='none')
            loss = (losses * torch.tensor(mass, device=device)).sum()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss: stop series')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            loss_sum += float(loss.detach().cpu()) * len(batch)
        record = dict(epoch=epoch, train_weighted_bce=loss_sum / len(train),
            lr=float(optimizer.param_groups[0]['lr']), seconds=time.monotonic() - begun)
        if validation:
            probabilities = predict(model, scaler, validation, config, device)
            metric, _, _, _ = scores(validation, probabilities)
            record['inner_family_metrics'] = metric
            score = metric['logloss']
            if score < best_loss - 1e-6:
                best_loss, best_epoch = score, epoch
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            scheduler.step(score)
        else:
            best_epoch = epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        if str(device).startswith('cuda'):
            record['peak_allocated_bytes'] = torch.cuda.max_memory_allocated(device)
            record['peak_reserved_bytes'] = torch.cuda.max_memory_reserved(device)
        history.append(record)
        receipt = dict(status='running', config=config, train_families=scaler.fitted_families,
            validation_families=sorted({r['family_id'] for r in validation}),
            fitted_case_ids=[r['case_id'] for r in train], seed=seed, batch_cases=batch_cases,
            best_epoch=best_epoch, history=history, seconds=time.monotonic() - begun,
            minimum_observed_cuda_free_bytes=free_min, stop_reason=stopped)
        receipt.update(config_sha256=config_fingerprint(config),training_source_code_hashes=code_hashes(),
            training_contract=dict(config=config,config_sha256=config_fingerprint(config),
                split_sha256=object_sha(dict(train_case_ids=plan['train_case_ids'],validation_case_ids=plan['validation_case_ids'])),
                source_code_hashes=code_hashes(),training_integration_implemented=True))
        save(receipt_path, receipt)
        if validation and fixed_epochs is None and epoch - best_epoch >= 15:
            stopped = 'validation_plateau'
            break
    if best_state is None:
        raise RuntimeError('No finite trained checkpoint')
    model.load_state_dict(best_state)
    receipt.update(status='complete', stop_reason=stopped, seconds=time.monotonic() - begun)
    save(receipt_path, receipt)
    return model, scaler, receipt
