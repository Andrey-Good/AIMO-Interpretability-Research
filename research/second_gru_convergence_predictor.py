"""89-parameter scalar GRU; minibatch optimization until validation plateau."""
import copy
import time
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_sequence
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss, roc_auc_score, brier_score_loss
from research.second_gru_convergence_features import family_weights, ordered_sequence

SEEDS = (7143, 8143, 9143)
BATCH_SIZE = 8
MIN_DELTA = 1e-4
PATIENCE = 30


class SecondHead(nn.Module):
    def __init__(self, representation='scalar1'):
        super().__init__()
        if representation not in ('scalar1', 'fc24', 'fc24_linear4'):
            raise ValueError('Unknown representation')
        self.project = nn.Linear(24, 4) if representation == 'fc24_linear4' else nn.Identity()
        self.gru = nn.GRU(24 if representation == 'fc24' else 4 if representation == 'fc24_linear4' else 1, 4, batch_first=True)
        self.linear = nn.Linear(4, 1)

    def forward(self, sequences):
        _, h = self.gru(pack_sequence([self.project(x) for x in sequences], enforce_sorted=False))
        return self.linear(h[-1]).flatten()


def minibatch_loss(logits, labels, global_weights, case_count):
    # Uniform case sampling: E[N * mean(w_i * BCE_i)] = sum_i w_i * BCE_i.
    # Keep GLOBAL family/case weights; never normalize within the minibatch.
    return (nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction='none')
            * global_weights * case_count).mean()


def family_predictions(rows, probabilities):
    order = sorted({r['family_id'] for r in rows})
    if len(rows) != len(probabilities) or not np.isfinite(probabilities).all():
        raise ValueError('Invalid aligned probabilities')
    y, p = [], []
    for family in order:
        ix = [i for i, r in enumerate(rows) if r['family_id'] == family]
        labels = {int(rows[i]['historical_robust'] == 'True') for i in ix}
        if len(labels) != 1:
            raise ValueError('Conflicting labels')
        y.append(labels.pop()); p.append(float(np.mean(np.asarray(probabilities)[ix])))
    return order, np.asarray(y), np.asarray(p)


def scores(rows, probabilities):
    _, y, p = family_predictions(rows, probabilities)
    return dict(accuracy=float(accuracy_score(y, p >= .5)), balanced_accuracy=float(balanced_accuracy_score(y, p >= .5)),
                logloss=float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1])),
                AUROC=float(roc_auc_score(y, p)), Brier=float(brier_score_loss(y, p)), families=len(y), threshold=.5)


@torch.no_grad()
def predict(model, sequences, guard):
    model.eval(); out = []
    for start in range(0, len(sequences), BATCH_SIZE):
        guard.check()
        values = torch.sigmoid(model(sequences[start:start + BATCH_SIZE]))
        if not torch.isfinite(values).all():
            raise ValueError('Nonfinite prediction')
        out.extend(values.tolist())
    return np.asarray(out)


@torch.no_grad()
def train_objective(model, sequences, y, weights, guard):
    # Comparable epoch objective: one fixed END-OF-EPOCH state over all train cases.
    model.eval(); total = 0.
    for start in range(0, len(sequences), BATCH_SIZE):
        guard.check(); end = start + BATCH_SIZE
        losses = nn.functional.binary_cross_entropy_with_logits(model(sequences[start:end]), y[start:end], reduction='none')
        total += float((losses.double() * weights[start:end].double()).sum())
    return total


def prediction_record(rows, p, seed, epoch, representation='scalar1'):
    order, y, fp = family_predictions(rows, p)
    return dict(case_ids=[r['case_id'] for r in rows], family_ids=[r['family_id'] for r in rows],
                labels=[int(r['historical_robust'] == 'True') for r in rows], probabilities=p.tolist(),
                family_order=order, family_labels=y.tolist(), family_probabilities=fp.tolist(),
                fold_id='original42_to_examined22', kind='gru4', seed=seed, epoch=epoch, representation=representation)


def fit(train, tr, validation, va, seed, guard, save_json, save_checkpoint, representation='scalar1'):
    if seed not in SEEDS:
        raise ValueError('Unplanned seed')
    guard.require_protected(); torch.set_num_threads(4); torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(seed)
    model = SecondHead(representation)  # Fresh initialization; old 48-step weights never loaded.
    if sum(p.numel() for p in model.parameters()) != {'scalar1': 89, 'fc24': 365, 'fc24_linear4': 225}[representation]:
        raise RuntimeError('Changed capacity')
    def inputs(records):
        return [torch.from_numpy(ordered_sequence(r['views']) if representation == 'scalar1'
                    else np.asarray([v['fc_input24'] for v in sorted(r['views'], key=lambda v: min(v['selected_ranks']))], dtype=np.float32)).detach() for r in records]
    sequences = inputs(tr); val_sequences = inputs(va)
    y = torch.tensor([int(r['historical_robust'] == 'True') for r in train], dtype=torch.float32)
    weight = torch.from_numpy(family_weights(train)).float()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.1)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=.5, patience=8,
                    threshold=MIN_DELTA, threshold_mode='abs', min_lr=1e-5)
    receipt = dict(status='running', seed=seed, representation=representation, history=[], optimizer_updates=0,
                   checkpoint_selection='lowest validation family LL; min_delta controls plateau clock separately',
                   early_stop_patience=PATIENCE, min_delta=MIN_DELTA, post_review_accepted=False)
    best, significant_best, last_significant, best_epoch, reductions = float('inf'), float('inf'), 0, 0, 0
    began = time.perf_counter(); epoch = 0
    while True:
        guard.check(); epoch += 1; epoch_began = time.perf_counter(); model.train(); permutation = rng.permutation(len(train))
        lr = optimizer.param_groups[0]['lr']; norms = []; clipped = 0; step_losses = []; sizes = []
        for start in range(0, len(train), BATCH_SIZE):
            guard.check(); ix = permutation[start:start + BATCH_SIZE]; optimizer.zero_grad(set_to_none=True)
            loss = minibatch_loss(model([sequences[i] for i in ix]), y[ix], weight[ix], len(train))
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite minibatch loss')
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError('Missing/nonfinite gradient')
            norm = float(nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True))
            norms.append(norm); clipped += int(norm > 1.0); step_losses.append(float(loss.detach())); sizes.append(len(ix))
            optimizer.step(); receipt['optimizer_updates'] += 1
            if any(not torch.isfinite(p).all() for p in model.parameters()) or any(
                not torch.isfinite(v).all() for s in optimizer.state.values() for v in s.values() if torch.is_tensor(v)):
                raise ValueError('Nonfinite optimizer state/parameter')
        objective = train_objective(model, sequences, y, weight, guard)
        vp = predict(model, val_sequences, guard); value = scores(validation, vp)['logloss']
        if not np.isfinite(objective) or not np.isfinite(value):
            raise ValueError('Nonfinite epoch loss')
        if value < best:
            best, best_epoch = value, epoch
            state = copy.deepcopy(model.state_dict())
            save_checkpoint('best.pt', dict(state=state, seed=seed, representation=representation, epoch=epoch, validation_family_LL=value))
            save_json('best-validation-predictions.json', prediction_record(validation, vp, seed, epoch, representation))
        if value < significant_best - MIN_DELTA:
            significant_best, last_significant = value, epoch
        scheduler.step(value); next_lr = optimizer.param_groups[0]['lr']; reductions += int(next_lr < lr)
        states = list(optimizer.state.values())
        record = dict(epoch=epoch, optimizer_updates=receipt['optimizer_updates'], updates_this_epoch=len(sizes),
            lr=lr, next_lr=next_lr, train_family_case_BCE=objective, validation_family_LL=value,
            minibatch_objective_case_weighted_mean=float(np.average(step_losses, weights=sizes)),
            grad_norm_mean=float(np.mean(norms)), grad_norm_max=max(norms), clipped_updates=clipped,
            clipping_fraction=clipped / len(sizes), parameter_norm=float(torch.sqrt(sum((p.detach() ** 2).sum() for p in model.parameters()))),
            adam_first_moment_norm=float(torch.sqrt(sum((s['exp_avg'] ** 2).sum() for s in states))),
            adam_second_moment_sum=float(sum(s['exp_avg_sq'].sum() for s in states)),
            best_epoch=best_epoch, significant_best_epoch=last_significant, lr_reductions=reductions,
            epoch_seconds=time.perf_counter() - epoch_began, elapsed_training_seconds=time.perf_counter() - began)
        receipt['history'].append(record); receipt.update(best_epoch=best_epoch, best_validation_family_LL=best)
        save_json('receipt.json', receipt)
        # Preserve aligned probabilities for every completed epoch privately.
        save_json(f'epoch-predictions/validation-{epoch:06d}.json', prediction_record(validation, vp, seed, epoch, representation))
        if epoch - last_significant >= PATIENCE:
            if reductions < 2:
                raise RuntimeError('Plateau reached without at least two LR reductions; inspect optimization')
            break
    model.load_state_dict(state); model.eval()
    for p in model.parameters():
        p.requires_grad_(False); p.grad = None
    tp = predict(model, sequences, guard); vp = predict(model, val_sequences, guard)
    save_json('train-predictions.json', prediction_record(train, tp, seed, best_epoch, representation))
    save_json('validation-predictions.json', prediction_record(validation, vp, seed, best_epoch, representation))
    recent = receipt['history'][-PATIENCE:]
    first_train = np.mean([r['train_family_case_BCE'] for r in recent[:10]])
    last_train = np.mean([r['train_family_case_BCE'] for r in recent[-10:]])
    train_drop = float(first_train - last_train)
    receipt.update(status='complete_pending_independent_POST', stop_reason='validation_loss_plateau',
        epochs=epoch, seconds=time.perf_counter() - began, lr_reductions=reductions,
        plateau_train_objective_drop=train_drop, train_still_falling=train_drop >= MIN_DELTA,
        convergence_interpretation='validation-selected plateau; optimization convergence unestablished if train still falling',
        train=scores(train, tp), validation=scores(validation, vp))
    save_json('receipt.json', receipt)
    return receipt
