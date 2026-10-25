"""GRU over per-position top-20 inputs. Usage: gru.py VARIANT MODE [reps] [labels6.json]  (VARIANT A|B|C|D6|D3, MODE digit|full).
With labels6.json: all tasks with logits, soft target p_nonrobust (positive = NONROBUST), metrics rho/AUC vs own labels.
TARGET=cond (env, labels_final.json): target 1 - robust_score, loss weight 1 - p_band."""
import sys, time, json, os
import numpy as np, torch, torch.nn as nn
import feats, evalcv

V, MODE = sys.argv[1], sys.argv[2]; REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 5
LAB = sys.argv[4] if len(sys.argv) > 4 else None
L6 = {r['task_id']: r for r in json.load(open(LAB, encoding='utf-8'))['rows']} if LAB else None
H, EPOCHS, LR, WD, DROP = 16, 60, 3e-3, 1e-2, 0.2
dev = 'cuda'
tasks = feats.load(labelled=L6 is None)
if L6: tasks = [t for t in tasks if t['meta']['task_id'] in L6]
TGT = os.environ.get('TARGET', 'p'); seqs, y, w = [], [], []
for t in tasks:
    f = feats.position_feats(t)
    keep = (f['top1d'] | (f['dmass'] > 0.05)) if MODE == 'digit' else np.ones(len(f['fork']), bool)
    seqs.append(torch.tensor(feats.seq_inputs(f, V)[keep], dtype=torch.float32))
    r6 = L6[t['meta']['task_id']] if L6 else None
    y.append((1 - r6['robust_score'] if TGT == 'cond' else r6['p_nonrobust']) if L6 else t['y'])
    w.append(1 - r6['p_band'] if L6 and TGT == 'cond' else 1.0)
y = np.array(y); w = np.array(w); D = seqs[0].shape[1]
lens = torch.tensor([len(s) for s in seqs])
Xpad = nn.utils.rnn.pad_sequence(seqs, batch_first=True).to(dev)
print(V, MODE, 'in', D, 'len max', int(lens.max()), 'median', int(lens.median()), flush=True)

class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.drop = nn.Dropout(DROP); s.gru = nn.GRU(D, H, batch_first=True); s.out = nn.Linear(2 * H, 1)
    def forward(s, x, L):
        pk = nn.utils.rnn.pack_padded_sequence(s.drop(x), L.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = s.gru(pk); h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=x.shape[1])
        m = (torch.arange(x.shape[1], device=x.device)[None] < L.to(x.device)[:, None]).float()[..., None]
        mean = (h * m).sum(1) / m.sum(1); mx = (h - 1e4 * (1 - m)).max(1).values
        return s.out(torch.cat([mean, mx], 1)).squeeze(1)

oof = np.zeros((REPS, len(y))); t0 = time.time()
for r, tr, te in evalcv.splits(y, REPS):
    torch.manual_seed(1000 * r + int(te[0]))
    net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=WD)
    tri = torch.tensor(tr); yt = torch.tensor(y[tr], dtype=torch.float32, device=dev); wt = torch.tensor(w[tr], dtype=torch.float32, device=dev)
    for ep in range(EPOCHS):
        net.train(); opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(net(Xpad[tri], lens[tri]), yt, weight=wt)
        loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        oof[r, te] = torch.sigmoid(net(Xpad[torch.tensor(te)], lens[te])).cpu().numpy()
if L6:
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    hard = np.array([{'robust': 0, 'band': -1, 'nonrobust': 1}[L6[t['meta']['task_id']]['hard_label']] for t in tasks]); m = hard >= 0
    ll = lambda o: -np.average(y * np.log(np.clip(o, 1e-4, 1)) + (1 - y) * np.log(np.clip(1 - o, 1e-4, 1)), weights=w)
    drop = np.array([L6[t['meta']['task_id']]['max_drop'] for t in tasks])
    res = dict(variant=V, mode=MODE, reps=REPS, labels=os.path.basename(LAB), target=TGT, n=len(y), rho_drop=float(np.mean([spearmanr(o, drop).statistic for o in oof])), rho=float(np.mean([spearmanr(o, y).statistic for o in oof])),
               auc_hard=float(np.mean([roc_auc_score(hard[m], o[m]) for o in oof])), auc_hard_band=float(np.mean([roc_auc_score(hard != 0, o) for o in oof])),
               soft_ll=float(np.mean([ll(o) for o in oof])), sec=time.time() - t0)
else:
    a, sa, l, sl = evalcv.score(y, oof)
    res = dict(variant=V, mode=MODE, reps=REPS, auc=a, auc_sd=sa, ll=l, ll_sd=sl, sec=time.time() - t0)
print(json.dumps(res), flush=True)
open('gru_results_labels6.jsonl' if L6 else 'gru_results.jsonl', 'a').write(json.dumps(res) + '\n')
np.save(f'oof_gru_{V}_{MODE}{("_" + os.path.basename(LAB).split(".")[0] + "_" + TGT) if L6 else ""}.npy', oof)
