"""Shared CV: repeated stratified 5-fold (groups are unique per task, so group split == task split)."""
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, log_loss

def splits(y, repeats=10, k=5):
    yb = (np.asarray(y) > 0.5).astype(int)
    for r in range(repeats):
        for tr, te in StratifiedKFold(k, shuffle=True, random_state=r).split(yb, yb):
            yield r, tr, te

def score(y, oof_by_rep):
    yb = (np.asarray(y) > 0.5).astype(int)
    aucs = [roc_auc_score(yb, o) for o in oof_by_rep]
    lls = [log_loss(np.asarray(y), np.clip(o, 1e-4, 1 - 1e-4), labels=[0, 1]) for o in oof_by_rep]
    return np.mean(aucs), np.std(aucs), np.mean(lls), np.std(lls)
