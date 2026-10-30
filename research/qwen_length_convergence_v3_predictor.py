"""Fresh long Qwen trajectories; packed per-epoch model and AdamW states."""
import time
import numpy as np
import torch
from torch import nn
from research.qwen_length_convergence_v3_features import lengths,weights,balanced_weights,scale_train,scale

SEEDS=(42,43,44)

class LengthNetwork(nn.Module):
    def __init__(self,hidden):
        super().__init__()
        self.network=nn.Sequential(nn.Linear(1,1)) if hidden==0 else nn.Sequential(nn.Linear(1,hidden),nn.Tanh(),nn.Linear(hidden,1))
    def forward(self,x):return self.network(x).squeeze(-1)

def fit_member(problems,y,groups,config,seed,deadline,validation=None):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    w=weights(groups);balanced,balance_receipt=balanced_weights(y,groups)
    raw=lengths(problems);mean,sd=scale_train(raw,w)
    x=torch.from_numpy(scale(raw,mean,sd));target=torch.tensor(y,dtype=torch.float32);tw=torch.tensor(balanced,dtype=torch.float32);basew=torch.tensor(w,dtype=torch.float32)
    if validation is not None:
        vp,vy,vg=validation
        vx=torch.from_numpy(scale(lengths(vp),mean,sd));vtarget=torch.tensor(vy,dtype=torch.float32);vw=torch.tensor(weights(vg),dtype=torch.float32)
        validation_balanced,_=balanced_weights(vy,vg);vbw=torch.tensor(validation_balanced,dtype=torch.float32)
    net=LengthNetwork(config['hidden'])
    # Same bias-decay convention as v1; no hidden optimizer correction.
    optimizer=torch.optim.AdamW(net.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
    curves=[]; parameter_history=[]; optimizer_history=[]; validation_history=[]
    for epoch in range(config['epochs']):
        if time.monotonic()>=deadline:raise TimeoutError('Qwen convergence v3 CPU budget exhausted')
        optimizer.zero_grad()
        loss=(nn.functional.binary_cross_entropy_with_logits(net(x),target,reduction='none')*tw).sum()
        if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
        loss.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in net.parameters()):raise ValueError('Nonfinite/missing gradient')
        gradient_norm=float(torch.sqrt(sum((p.grad*p.grad).sum() for p in net.parameters())))
        optimizer.step()
        with torch.no_grad():
            logits=net(x)
            after=float((nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none')*tw).sum())
            correct=((logits>=0)==(target>=.5)).float()
            acc=float((basew*correct).sum());ba=float((tw*correct).sum())
            ordinary=float((nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none')*basew).sum())
        if not np.isfinite(after):raise ValueError('Nonfinite post-update loss')
        point={'epoch':epoch+1,'train_balanced_bce':after,'train_family_bce':ordinary,'train_family_accuracy':acc,'train_family_balanced_accuracy':ba,'gradient_l2_before_update':gradient_norm}
        if validation is not None:
            with torch.no_grad():
                vl=net(vx)
                point['inner_validation_family_bce']=float((nn.functional.binary_cross_entropy_with_logits(vl,vtarget,reduction='none')*vw).sum())
                point['inner_validation_family_accuracy']=float((vw*((vl>=0)==(vtarget>=.5)).float()).sum())
                point['inner_validation_balanced_bce']=float((nn.functional.binary_cross_entropy_with_logits(vl,vtarget,reduction='none')*vbw).sum())
                point['inner_validation_family_balanced_accuracy']=float((vbw*((vl>=0)==(vtarget>=.5)).float()).sum())
            if not np.isfinite(point['inner_validation_family_bce']):raise ValueError('Nonfinite inner validation loss')
        point['lr']=float(optimizer.param_groups[0]['lr'])
        parameter_history.append(np.concatenate([p.detach().numpy().ravel().copy() for p in net.parameters()]))
        # AdamW states flattened in exactly the same parameter order: m,v,step.
        optimizer_history.append(np.concatenate([np.concatenate([optimizer.state[p]['exp_avg'].numpy().ravel(),
            optimizer.state[p]['exp_avg_sq'].numpy().ravel(),np.array([float(optimizer.state[p]['step'])])]) for p in net.parameters()]))
        if validation is not None:
            member={'config':config,'mean':mean.tolist(),'sd':sd.tolist(),'parameters':[p.detach().numpy().tolist() for p in net.parameters()]}
            validation_history.append(probability_member(member,vp))
        curves.append(point)
    return {'config':config,'seed':seed,'mean':mean.tolist(),'sd':sd.tolist(),'training_class_balance':balance_receipt,
            'parameters':[p.detach().numpy().tolist() for p in net.parameters()], 'curves':curves,
            'parameter_shapes':[list(p.shape) for p in net.parameters()],
            'parameter_history':np.asarray(parameter_history), 'optimizer_history':np.asarray(optimizer_history),
            'validation_history':np.asarray(validation_history),
            'training_scalar_summary':{'train_only':True,'minimum':float(raw.min()),'maximum':float(raw.max()),'zero_variance':bool(np.all(raw==raw[0])),'sd_floor':1e-6}}

def probability_member(member,problems):
    z=scale(lengths(problems),np.asarray(member['mean']),np.asarray(member['sd']))
    arrays=[np.asarray(p,dtype=np.float32) for p in member['parameters']]
    if member['config']['hidden']==0:
        w,b=arrays;logits=(z@w.T+b).ravel().astype(np.float64)
    else:
        w1,b1,w2,b2=arrays;logits=(np.tanh(z@w1.T+b1)@w2.T+b2).ravel().astype(np.float64)
    return 1/(1+np.exp(-np.clip(logits,-700,700)))

def probability(ensemble,problems):
    return np.mean([probability_member(m,problems) for m in ensemble['members']],axis=0)

def fit_ensemble(problems,y,groups,config,deadline,seed_base=42,validation=None):
    seeds=[seed_base+j for j in range(config['members'])]
    return {'config':config,'seeds':seeds,'members':[fit_member(problems,y,groups,config,s,deadline,validation) for s in seeds]}
