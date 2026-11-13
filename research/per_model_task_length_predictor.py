"""CPU scalar MLP, explicit fit schedule and portable NumPy inference."""
import time
import numpy as np
import torch
from torch import nn
from research.per_model_task_length_features import lengths, fit_scale, apply_scale

class LengthMLP(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(1, hidden), nn.Tanh(), nn.Linear(hidden, 1))
    def forward(self, x):
        return self.network(x).squeeze(-1)

def family_weights(groups):
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights = 1 / counts[inverse].astype(float)
    return weights / weights.sum()

def fit(problems, labels, groups, config, seed, deadline):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    weights = family_weights(groups)
    raw = lengths(problems, config['length'])
    mean, sd = fit_scale(raw, weights)
    x = torch.from_numpy(apply_scale(raw, mean, sd))
    y = torch.tensor(labels, dtype=torch.float32)
    w = torch.tensor(weights, dtype=torch.float32)
    model = LengthMLP(config['hidden'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    curves = []
    for epoch in range(config['epochs']):
        if time.monotonic() >= deadline:
            raise TimeoutError('Series CPU budget exhausted; no partial candidate acceptance')
        optimizer.zero_grad()
        loss = (nn.functional.binary_cross_entropy_with_logits(model(x), y, reduction='none') * w).sum()
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite loss; stop series')
        loss.backward()
        if any(not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise ValueError('Nonfinite gradient; stop series')
        optimizer.step()
        with torch.no_grad():
            logits=model(x)
            after = (nn.functional.binary_cross_entropy_with_logits(logits, y, reduction='none') * w).sum().item()
            accuracy=(w*((logits>=0)==(y>=.5)).float()).sum().item()
        if not np.isfinite(after):raise ValueError('Nonfinite post-update loss; stop series')
        curves.append({'epoch': epoch + 1, 'train_family_bce': after, 'train_family_accuracy':accuracy,'lr': config['lr']})
    arrays = [p.detach().numpy().copy() for p in model.parameters()]
    return {'config': config, 'mean': mean.tolist(), 'sd': sd.tolist(),
            'parameters': [p.tolist() for p in arrays], 'curves': curves,
            'training_scalar_summary':{'train_only':True,'raw_log_length_min':float(raw.min()),'raw_log_length_max':float(raw.max()),
                                       'zero_variance':bool(np.all(raw==raw[0])),'scale_sd_floor':1e-6}}

def probability(artifact, problems):
    z = apply_scale(lengths(problems, artifact['config']['length']), np.asarray(artifact['mean']), np.asarray(artifact['sd']))
    w1,b1,w2,b2 = [np.asarray(p, dtype=np.float32) for p in artifact['parameters']]
    logits = (np.tanh(z @ w1.T + b1) @ w2.T + b2).ravel().astype(np.float64)
    return 1 / (1 + np.exp(-np.clip(logits, -700, 700)))
