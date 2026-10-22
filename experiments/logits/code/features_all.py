"""Per-task aggregate logit features (01 digit/entropy/boxed + 02 hesitation) for ALL tasks with extracted logits -> features_all.csv"""
import csv, json, re, sys
import numpy as np
from tokenizers import Tokenizer
import feats, toktypes as tt

tk = Tokenizer.from_file(tt.TOK)
WORDS = ['Wait', 'But', 'Hmm', 'Alternatively', 'However', 'Actually', 'Let', 'So', 'Therefore', 'check', 'verify', 'mistake', 'wrong']
ids = {}
for w in WORDS:
    for v in (w, ' ' + w, w.lower(), ' ' + w.lower()):
        e = tk.encode(v, add_special_tokens=False).ids
        if len(e) == 1:
            ids.setdefault(w, set()).add(e[0])
BOX = chr(92) + 'boxed{'
rows = []
for t in feats.load(labelled=False):
    f = feats.position_feats(t); n = len(f['fork']); d = f['top1d']
    ent = -(f['p'] * np.log(f['p'] + 1e-12)).sum(1)
    pieces = [tk.decode([int(i)]) for i in t['nxt']]
    starts = np.cumsum([0] + [len(s) for s in pieces])[:-1]
    b = ''.join(pieces).rfind(BOX)
    inbox = (starts >= b) & (starts < b + 40) & d if b >= 0 else np.zeros(n, bool)
    snt = t['nxt'] != t['ids'][:, 0]
    r = dict(task_id=t['meta']['task_id'], official=json.dumps(t['meta']['labels']),
             loglen=np.log(n), logprompt=np.log(t['meta']['prompt_length']),
             digit_frac=d.mean(), fork_rate=1000 * (f['fork'] > 0).sum() / n,
             fork_per_digit=(f['fork'][d] > 0).mean(), lowmargin_per_digit=(f['margin'][d] < 2).mean(),
             mean_margin_digit=np.minimum(f['margin'][d], 20).mean(), dmass_nondigit_top=f['dmass'][~d].mean(),
             ent_mean=ent.mean(), ent_digit=ent[d].mean(), surprise_rate=snt.mean(), surprise_digit=snt[d].mean(),
             box_min_margin=np.minimum(f['margin'][inbox], 20).min() if inbox.any() else 20.0,
             box_fork=float((f['fork'][inbox] > 0).any()) if inbox.any() else 0.0,
             tail_fork_rate=1000 * (f['fork'][-max(1, n // 10):] > 0).mean())
    for w, s in ids.items():
        hit = np.isin(t['ids'], list(s)); mass = (f['p'] * hit).sum(1); taken = np.isin(t['nxt'], list(s))
        r[f'{w}_mass'] = mass.mean(); r[f'{w}_consider'] = 1000 * ((mass > 0.05) & ~taken).sum() / n; r[f'{w}_taken'] = 1000 * taken.sum() / n
    rows.append(r)
with open('features_all.csv', 'w', newline='', encoding='utf-8') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), 'tasks,', len(rows[0]) - 2, 'features')
