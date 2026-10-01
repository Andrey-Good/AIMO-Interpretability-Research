"""Length logistic / tiny full-batch MLP. Every learned operation fits train."""
import warnings
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from research.length_baseline_features import features, family_arrays, training_arrays, standardize


def predict(train, test, config):
    if {r['family_id'] for r in train} & {r['family_id'] for r in test}:
        raise ValueError('Family leakage')
    a,y,w,mean,scale = training_arrays(train, config)
    b = features(test, config['subset'], config['transform'])
    if config['unit']=='family':
        ids,b,_ = family_arrays(test,b)
    a = standardize(a,mean,scale,config.get('scaled',True))
    b = standardize(b,mean,scale,config.get('scaled',True))
    if config['model']=='logistic':
        model = LogisticRegression(C=config['C'],solver=config.get('solver','liblinear'),
                                   random_state=42,max_iter=5000)
    else:
        model = MLPClassifier(hidden_layer_sizes=(config['hidden'],),activation='tanh',solver='adam',
                              alpha=.01,batch_size=len(y),learning_rate_init=config['lr'],
                              max_iter=config['epochs'],tol=0,n_iter_no_change=config['epochs']+1,
                              early_stopping=False,shuffle=False,random_state=42)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always',ConvergenceWarning)
        model.fit(a,y,sample_weight=w)
    convergence = [str(v.message) for v in seen if issubclass(v.category,ConvergenceWarning)]
    if config['model']=='logistic' and convergence:
        raise ValueError('Logistic did not converge')
    p = model.predict_proba(b)[:,1]
    if not np.isfinite(p).all():
        raise ValueError('Nonfinite prediction')
    if config['unit']=='family':
        lookup=dict(zip(ids,p))
        p=np.array([lookup[r['family_id']] for r in test])
    return p,dict(iterations=np.asarray(model.n_iter_).tolist(),convergence_warning=bool(convergence),
                  train_case_count=len(train),train_family_count=len({r['family_id'] for r in train}),
                  weight_sum=float(w.sum()),mean=mean.tolist(),scale=scale.tolist())
