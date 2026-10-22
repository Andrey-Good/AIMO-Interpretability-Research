"""GRU over per-position top-20 inputs. Usage: gru.py VARIANT MODE [reps]  (VARIANT A|B|C|D6|D3, MODE digit|full)"""
import sys, time, json
import numpy as np, torch, torch.nn as nn
import feats, evalcv

V, MODE = sys.argv[1], sys.argv[2]; REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 5
H, EPOCHS, LR, WD, DROP = 16, 60, 3e-3, 1e-2, 0.2
dev = 'cuda'
tasks = feats.load()
seqs, y = [], []
for t in tasks:
    f = feats.position_feats(t)
    keep = (f['top1d'] | (f['dmass'] > 0.05)) if MODE == 'digit' else np.ones(len(f['fork']), bool)
    seqs.append(torch.tensor(feats.seq_inputs(f, V)[keep], dtype=torch.float32))
    y.append(t['y'])
y = np.array(y); D = seqs[0].shape[1]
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
    tri = torch.tensor(tr); yt = torch.tensor(y[tr], dtype=torch.float32, device=dev)
    for ep in range(EPOCHS):
        net.train(); opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(net(Xpad[tri], lens[tri]), yt)
        loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        oof[r, te] = torch.sigmoid(net(Xpad[torch.tensor(te)], lens[te])).cpu().numpy()
a, sa, l, sl = evalcv.score(y, oof)
res = dict(variant=V, mode=MODE, reps=REPS, auc=a, auc_sd=sa, ll=l, ll_sd=sl, sec=time.time() - t0)
print(json.dumps(res), flush=True)
open('gru_results.jsonl', 'a').write(json.dumps(res) + '\n')
np.save(f'oof_gru_{V}_{MODE}.npy', oof)
