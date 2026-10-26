"""Model-side third answer: 'undetermined' when the out-of-fold prediction is close to the threshold."""
import csv, json, numpy as np
T = list(csv.DictReader(open('anatomy/per_task.csv', encoding='utf-8'))); thr = json.load(open('anatomy/anatomy.json'))['thr']
p = np.array([float(r['p_stumps']) for r in T]); lab = np.array([r['label'] for r in T])
lo = np.log(p / (1 - p)) - np.log(thr / (1 - thr))
res = []
for a, b in ((0, 0), (-.25, .25), (-.5, .5), (-.5, 1.0), (-1, 1), (0, 1.0), (0, 1.5)):
    und = (lo > a) & (lo < b) if b > a else np.zeros(len(T), bool)
    pr = lo >= b; ok = ~und
    r = dict(zone=[a, b], undetermined=int(und.sum()), und_r=int((und & (lab == 'robust')).sum()), und_band=int((und & (lab == 'band')).sum()), und_nr=int((und & (lab == 'nonrobust')).sum()),
             TP=int((ok & pr & (lab == 'nonrobust')).sum()), FN=int((ok & ~pr & (lab == 'nonrobust')).sum()), FP=int((ok & pr & (lab == 'robust')).sum()), TN=int((ok & ~pr & (lab == 'robust')).sum()))
    res.append(r); print(r)
json.dump(res, open('anatomy/abstain.json', 'w'), indent=1)
