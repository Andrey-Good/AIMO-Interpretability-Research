"""Learn a zero-initialized residual to exact original case pooling logits."""
import copy,time
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_sequence
from research.phasepair_residual_gru_features import family_weights,ordered_sequence,baseline_logits
from research.phasepair_second_gru_predictor import minibatch_loss,family_predictions,scores,prediction_record

SEEDS=(7143,8143,9143)
BATCH_SIZE=8
MIN_DELTA=1e-4
PATIENCE=30

class ResidualHead(nn.Module):
    def __init__(self,representation='fc24'):
        super().__init__()
        if representation not in ('fc24','fc24_linear4'):raise ValueError('Unknown representation')
        self.project=nn.Linear(24,4) if representation=='fc24_linear4' else nn.Identity()
        self.gru=nn.GRU(24 if representation=='fc24' else 4,4,batch_first=True)
        self.linear=nn.Linear(4,1)
        nn.init.zeros_(self.linear.weight);nn.init.zeros_(self.linear.bias)
    def forward(self,sequences,fixed_logits):
        if fixed_logits.requires_grad:raise ValueError('Baseline must be fixed no-grad')
        _,h=self.gru(pack_sequence([self.project(x) for x in sequences],enforce_sorted=False))
        return fixed_logits+self.linear(h[-1]).flatten().double()

def selection_key(metrics):
    # Integer correct-family count, then exact LL; no tolerance or post-hoc rule.
    return (int(round(metrics['accuracy']*metrics['families'])),-metrics['logloss'])

def plateau_ready(epoch,last_significant,reductions):
    if epoch-last_significant<PATIENCE:return False
    if reductions<2:raise RuntimeError('Plateau without two LR drops; convergence unestablished')
    return True

@torch.no_grad()
def predict(model,sequences,fixed_logits,guard):
    model.eval();out=[]
    for start in range(0,len(sequences),BATCH_SIZE):
        guard.check();values=torch.sigmoid(model(sequences[start:start+BATCH_SIZE],fixed_logits[start:start+BATCH_SIZE]))
        if not torch.isfinite(values).all():raise ValueError('Nonfinite probability')
        out.extend(values.tolist())
    return np.asarray(out)

@torch.no_grad()
def train_objective(model,sequences,fixed_logits,y,weights,guard):
    model.eval();total=0.
    for start in range(0,len(sequences),BATCH_SIZE):
        guard.check();end=start+BATCH_SIZE
        losses=nn.functional.binary_cross_entropy_with_logits(model(sequences[start:end],fixed_logits[start:end]),y[start:end],reduction='none')
        total+=float((losses.double()*weights[start:end].double()).sum())
    return total

def fit(train,tr,validation,va,seed,guard,save_json,save_checkpoint,representation='fc24'):
    if seed not in SEEDS:raise ValueError('Unplanned seed')
    guard.require_protected();torch.set_num_threads(4);torch.manual_seed(seed);torch.use_deterministic_algorithms(True)
    rng=np.random.default_rng(seed);model=ResidualHead(representation)
    if sum(p.numel() for p in model.parameters())!={'fc24':365,'fc24_linear4':225}[representation]:raise RuntimeError('Changed capacity')
    sequences=[torch.from_numpy(ordered_sequence(r['views'])).detach() for r in tr]
    val_sequences=[torch.from_numpy(ordered_sequence(r['views'])).detach() for r in va]
    base=torch.from_numpy(baseline_logits(tr)).detach();val_base=torch.from_numpy(baseline_logits(va)).detach()
    y=torch.tensor([int(r['historical_robust']=='True') for r in train],dtype=torch.float64)
    weights=torch.from_numpy(family_weights(train))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.1)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=8,threshold=MIN_DELTA,threshold_mode='abs',min_lr=1e-5)
    began=time.perf_counter();epoch=updates=reductions=0
    receipt=dict(status='running',seed=seed,representation=representation,history=[],optimizer_updates=0,
        checkpoint_selection='maximum validation correct-family count then minimum family LL on exact count ties; epoch0 candidate',
        early_stop_patience=PATIENCE,min_delta=MIN_DELTA,post_review_accepted=False)
    def full_state(metrics):
        return dict(state=copy.deepcopy(model.state_dict()),optimizer=copy.deepcopy(optimizer.state_dict()),
            scheduler=copy.deepcopy(scheduler.state_dict()),numpy_rng_state=copy.deepcopy(rng.bit_generator.state),
            torch_rng_state=torch.get_rng_state().clone(),seed=seed,representation=representation,epoch=epoch,
            optimizer_updates=updates,validation_family_metrics=metrics,selection_key=selection_key(metrics),
            checkpoint_selection=receipt['checkpoint_selection'])
    def save_predictions(name,rows,p):
        rec=prediction_record(rows,p,seed,epoch,representation);rec['kind']='residual_gru4';rec['baseline_fixed']=True
        save_json(name,rec)
    # A valid full epoch0 state and unchanged baseline are candidates before any update.
    tp=predict(model,sequences,base,guard);vp=predict(model,val_sequences,val_base,guard)
    for rows,records,pred in ((train,tr,tp),(validation,va,vp)):
        p0=np.asarray([r['p0'] for r in records]);diff=float(np.max(np.abs(pred-p0)))
        _,_,fp=family_predictions(rows,pred);_,_,fp0=family_predictions(rows,p0)
        metric_diff=max(abs(scores(rows,pred)[k]-scores(rows,p0)[k]) for k in ('accuracy','balanced_accuracy','logloss','AUROC','Brier'))
        if max(diff,float(np.max(np.abs(fp-fp0))),metric_diff)>1e-6:raise ValueError('Epoch0 baseline preservation failed')
    metrics=scores(validation,vp);best_key=selection_key(metrics);best_epoch=ll_epoch=0;ll_best=significant_best=metrics['logloss'];last_significant=0
    scheduler.step(metrics['logloss'])
    state=full_state(metrics);best_state=copy.deepcopy(state)
    save_checkpoint('epoch-checkpoints/epoch-000000.pt',state);save_checkpoint('best.pt',state);save_checkpoint('ll-best.pt',state)
    save_predictions('best-validation-predictions.json',validation,vp);save_predictions('ll-best-validation-predictions.json',validation,vp)
    save_predictions('epoch-predictions/validation-000000.json',validation,vp);save_predictions('epoch-predictions/train-000000.json',train,tp)
    receipt['epoch0']=dict(train=scores(train,tp),validation=metrics,baseline_preserved=True)
    while True:
        guard.check();epoch+=1;epoch_began=time.perf_counter();model.train();permutation=rng.permutation(len(train))
        lr=optimizer.param_groups[0]['lr'];norms=[];clipped=0;losses=[];sizes=[]
        for start in range(0,len(train),BATCH_SIZE):
            guard.check();ix=permutation[start:start+BATCH_SIZE];optimizer.zero_grad(set_to_none=True)
            loss=minibatch_loss(model([sequences[i] for i in ix],base[ix]),y[ix],weights[ix],len(train))
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):raise ValueError('Missing/nonfinite gradient')
            norm=float(nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True));norms.append(norm);clipped+=int(norm>1.)
            losses.append(float(loss.detach()));sizes.append(len(ix));optimizer.step();updates+=1
            if any(not torch.isfinite(p).all() for p in model.parameters()) or any(not torch.isfinite(v).all() for s in optimizer.state.values() for v in s.values() if torch.is_tensor(v)):
                raise ValueError('Nonfinite parameters/optimizer')
        objective=train_objective(model,sequences,base,y,weights,guard);vp=predict(model,val_sequences,val_base,guard);metrics=scores(validation,vp);value=metrics['logloss']
        if not np.isfinite(objective) or not np.isfinite(value):raise ValueError('Nonfinite epoch objective')
        if value<significant_best-MIN_DELTA:significant_best,last_significant=value,epoch
        scheduler.step(value);next_lr=optimizer.param_groups[0]['lr'];reductions+=int(next_lr<lr)
        current=full_state(metrics);save_checkpoint(f'epoch-checkpoints/epoch-{epoch:06d}.pt',current)
        if selection_key(metrics)>best_key:
            best_key,best_epoch,best_state=selection_key(metrics),epoch,copy.deepcopy(current)
            save_checkpoint('best.pt',current);save_predictions('best-validation-predictions.json',validation,vp)
        if value<ll_best:
            ll_best,ll_epoch=value,epoch;save_checkpoint('ll-best.pt',current);save_predictions('ll-best-validation-predictions.json',validation,vp)
        states=list(optimizer.state.values())
        record=dict(epoch=epoch,optimizer_updates=updates,updates_this_epoch=len(sizes),lr=lr,next_lr=next_lr,
            train_family_case_BCE=objective,validation_family_LL=value,validation_family_ACC=metrics['accuracy'],validation_correct_families=selection_key(metrics)[0],
            minibatch_objective_case_weighted_mean=float(np.average(losses,weights=sizes)),grad_norm_mean=float(np.mean(norms)),grad_norm_max=max(norms),
            clipped_updates=clipped,clipping_fraction=clipped/len(sizes),parameter_norm=float(torch.sqrt(sum((p.detach()**2).sum() for p in model.parameters()))),
            adam_first_moment_norm=float(torch.sqrt(sum((s['exp_avg']**2).sum() for s in states))),adam_second_moment_sum=float(sum(s['exp_avg_sq'].sum() for s in states)),
            best_epoch=best_epoch,ll_best_epoch=ll_epoch,significant_best_epoch=last_significant,lr_reductions=reductions,
            epoch_seconds=time.perf_counter()-epoch_began,elapsed_training_seconds=time.perf_counter()-began)
        receipt['history'].append(record);receipt.update(optimizer_updates=updates,best_epoch=best_epoch,best_selection_key=best_key,ll_best_epoch=ll_epoch,best_validation_family_LL=best_state['validation_family_metrics']['logloss'],ll_best_validation_family_LL=ll_best)
        save_predictions(f'epoch-predictions/validation-{epoch:06d}.json',validation,vp);save_json('receipt.json',receipt)
        if plateau_ready(epoch,last_significant,reductions):break
    model.load_state_dict(best_state['state']);model.eval()
    for p in model.parameters():p.requires_grad_(False);p.grad=None
    selected_epoch=epoch;epoch=best_epoch
    tp=predict(model,sequences,base,guard);vp=predict(model,val_sequences,val_base,guard)
    save_predictions('train-predictions.json',train,tp);save_predictions('validation-predictions.json',validation,vp)
    recent=receipt['history'][-PATIENCE:];drop=float(np.mean([r['train_family_case_BCE'] for r in recent[:10]])-np.mean([r['train_family_case_BCE'] for r in recent[-10:]]))
    receipt.update(status='complete_pending_independent_POST',stop_reason='validation_loss_plateau',epochs=selected_epoch,seconds=time.perf_counter()-began,lr_reductions=reductions,
        plateau_train_objective_drop=drop,train_still_falling=drop>=MIN_DELTA,convergence_interpretation='validation LL plateau does not establish optimization convergence',
        selected_checkpoint='ACC_lexicographic',baseline_fallback=best_epoch==0,train=scores(train,tp),validation=scores(validation,vp),
        ll_best_diagnostic_unselected=dict(epoch=ll_epoch,validation_family_LL=ll_best),selection_validation_only_guarantee=True)
    save_json('receipt.json',receipt);return receipt
