"""Fixed study heads and scalar inference. Functions require explicit review approval.

No training or statistical execution occurs on import or during checkpoint.
Family rows, existing train IDs only; existing inner validation remains unused.
"""
from __future__ import annotations

import json
import warnings
from collections import defaultdict

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, log_loss, roc_auc_score

from research.activation_differences import CACHE, STUDY, digest, save_json


def require_review(approved):
    if not isinstance(approved,dict) or approved.get("packet_sha256")!=digest(CACHE/"fixed-neutral-pre-review-packet.json"):
        raise RuntimeError("pre-run independent review must be accepted before execution")


def family_table():
    """Means of observed cases; retain counts and any-case missing indicators."""
    schema=json.loads((CACHE/"feature-schema.json").read_text(encoding="utf-8"))
    members=json.loads((CACHE/"case-membership.json").read_text(encoding="utf-8"))
    grouped=defaultdict(list)
    for item in members:
        path=CACHE/"cases"/(item["case_id"].replace(":","__")+".npz")
        if not path.exists():
            raise RuntimeError("family aggregation requires all417 case caches")
        with np.load(path) as data:
            grouped[item["family_id"]].append((item,data["values"].copy()))
    ids=sorted(grouped); x=[]; counts=[]; labels=[]; missing=[]
    for fam in ids:
        values=np.stack([v for _,v in grouped[fam]])
        observed=np.isfinite(values)
        n=observed.sum(axis=0)
        total=np.where(observed,values,0).sum(axis=0)
        x.append(np.divide(total,n,out=np.full(len(n),np.nan),where=n>0))
        counts.append(n); missing.append(n<len(values))
        labels.append(grouped[fam][0][0]["label"])
    provenance=json.loads((CACHE/"input-freeze.json").read_text(encoding="utf-8"))["collection_provenance"]
    vocabulary={key:sorted({str(v[key]) for v in provenance.values()}) for key in ("collector_sha256","max_new_tokens")}
    extra_names=[f"provenance/{key}/{value}" for key,values in vocabulary.items() for value in values]
    fractions=[]
    for fam in ids:
        cases=[item["case_id"] for item,_ in grouped[fam]]
        fractions.append([np.mean([str(provenance[cid][key])==value for cid in cases]) for key,values in vocabulary.items() for value in values])
    extra=np.array(fractions)
    schema={**schema,"names":schema["names"]+extra_names,"groups":schema["groups"]+["provenance"]*len(extra_names)}
    return ids,np.array(labels),np.column_stack([x,extra]),np.column_stack([counts,np.ones_like(extra,dtype=int)]),np.column_stack([missing,np.zeros_like(extra,dtype=bool)]),schema


def standardize_train(train,test,train_missing=None,test_missing=None):
    """Median/zero imputation, missing flags, constant-drop and z-score, all train-only."""
    med=np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else 0. for v in train.T])
    a=np.where(np.isfinite(train),train,med); b=np.where(np.isfinite(test),test,med)
    tm=~np.isfinite(train) if train_missing is None else train_missing
    vm=~np.isfinite(test) if test_missing is None else test_missing
    a=np.column_stack([a,tm]); b=np.column_stack([b,vm])
    mean=a.mean(axis=0); sd=a.std(axis=0); keep=sd>0
    return (a[:,keep]-mean[keep])/sd[keep],(b[:,keep]-mean[keep])/sd[keep],{"median":med.tolist(),"keep":keep.tolist(),"mean":mean.tolist(),"sd":sd.tolist()}


SCALAR_ALIASES={"s01_entropy":"output/full/entropy/mean","s02_surprisal":"output/full/surprisal/mean","s03_margin":"output/full/gap1_2/mean","s04_tail_mass":"output/full/tail_mass/mean","s05_entropy_sd":"output/full/entropy/sample_sd"}


def design_matrix(head,train,test,missing_train,missing_test,schema,registry):
    names=schema["names"]; groups=schema["groups"]; lookup={n:i for i,n in enumerate(names)}
    scalar_group={t["id"]:t["group"] for t in registry["scalar_tests"]}
    wanted=head.get("groups",["L","O","G","V","scalar_main","interactions"])
    ablate=head.get("ablate")
    wanted=[g for g in wanted if g!=ablate]
    chunks_train=[]; chunks_test=[]; settings={}; retained=[]
    for group in wanted:
        if group in ("scalar_main","interactions"):
            continue
        columns=[i for i,g in enumerate(groups) if g==group]
        if group=="provenance":
            columns=[i for i,n in enumerate(names) if n.startswith("provenance/")]
        a,b,state=standardize_train(train[:,columns],test[:,columns],missing_train[:,columns],missing_test[:,columns])
        if group!="L" and group!="early_L" and a.shape[1]:
            a/=np.sqrt(a.shape[1]); b/=np.sqrt(b.shape[1])
        chunks_train.append(a); chunks_test.append(b); settings[group]=state
        retained.extend(names[i] for i in columns)
    if head.get("single"):
        columns=[lookup[head["single"]]]
        a,b,state=standardize_train(train[:,columns],test[:,columns],missing_train[:,columns],missing_test[:,columns])
        chunks_train.append(a); chunks_test.append(b); settings["single"]=state
    if "scalar_main" in wanted:
        mains=[t["id"] for t in registry["scalar_tests"] if t["group"]!=ablate and SCALAR_ALIASES.get(t["id"]) not in retained]
        columns=[lookup[n] for n in mains]
        a,b,state=standardize_train(train[:,columns],test[:,columns],missing_train[:,columns],missing_test[:,columns])
        if a.shape[1]:
            a/=np.sqrt(a.shape[1]); b/=np.sqrt(b.shape[1])
        chunks_train.append(a); chunks_test.append(b); settings["scalar_main"]={"columns":mains,"transform":state}
    if "interactions" in wanted:
        operands=[t["id"] for t in registry["scalar_tests"]]
        columns=[lookup[n] for n in operands]
        # Products use raw scalar train-standardization BEFORE group block scaling.
        a=train[:,columns]; b=test[:,columns]
        med=np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else 0. for v in a.T])
        a=np.where(np.isfinite(a),a,med); b=np.where(np.isfinite(b),b,med)
        mean=a.mean(0); sd=a.std(0); sd=np.where(sd>0,sd,1.)
        a=np.clip((a-mean)/sd,-3,3); b=np.clip((b-mean)/sd,-3,3)
        terms=[term for term in registry["interactions"] if all(scalar_group[o]!=ablate for o in term["operands"])]
        pa=np.column_stack([np.prod(a[:,[operands.index(o) for o in t["operands"]]],axis=1) for t in terms])
        pb=np.column_stack([np.prod(b[:,[operands.index(o) for o in t["operands"]]],axis=1) for t in terms])
        pm=pa.mean(0); ps=pa.std(0); keep=ps>0
        pa=(pa[:,keep]-pm[keep])/ps[keep]; pb=(pb[:,keep]-pm[keep])/ps[keep]
        if pa.shape[1]:
            pa/=np.sqrt(pa.shape[1]); pb/=np.sqrt(pb.shape[1])
        chunks_train.append(pa); chunks_test.append(pb)
        settings["interactions"]={"terms":[t["id"] for t in terms],"scalar_median":med.tolist(),"scalar_mean":mean.tolist(),"scalar_sd":sd.tolist(),"keep":keep.tolist(),"product_mean":pm.tolist(),"product_sd":ps.tolist()}
    return np.column_stack(chunks_train),np.column_stack(chunks_test),settings


def metrics(y,p):
    return {"AUROC":float(roc_auc_score(y,p)),"logloss":float(log_loss(y,p,labels=[0,1])),"AP":float(average_precision_score(y,p)),"Brier":float(brier_score_loss(y,p)),"balanced_accuracy_at_0.5":float(balanced_accuracy_score(y,p>=.5))}


def predict_all(review_approved=False,table=None,guard=lambda:None):
    require_review(review_approved)
    registry=json.loads((STUDY/"test-registry.json").read_text(encoding="utf-8"))
    ids,y,x,counts,missing,schema=family_table() if table is None else table
    folds=json.loads((CACHE/"folds.json").read_text(encoding="utf-8"))["folds"]
    heads=registry["prediction"]["full_heads"]+registry["prediction"]["early_heads"]+registry["prediction"]["sensitivity_heads"]
    records=[]; transformations=[]
    for fold in folds:
        guard()
        train=np.array([ids.index(f) for f in fold["train_ids"]]); test=np.array([ids.index(f) for f in fold["test_ids"]])
        for i in test:
            records.append({"family_id":ids[i],"fold":fold["fold"],"label":int(y[i]),"head":"constant","probability":float(y[train].mean())})
        for head in heads:
            guard()
            a,b,state=design_matrix(head,x[train],x[test],missing[train],missing[test],schema,registry)
            if not a.shape[1] or not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError("empty/nonfinite predictor design")
            config=registry["prediction"]["model"]
            model=LogisticRegression(penalty=config["penalty"],C=config["C"],solver=config["solver"],max_iter=config["max_iter"],tol=config["tol"],random_state=config["random_state"],class_weight=config["class_weight"])
            with warnings.catch_warnings():
                warnings.simplefilter("error",ConvergenceWarning)
                model.fit(a,y[train])
            p=model.predict_proba(b)[:,1]
            transformations.append({"head":head["id"],"fold":fold["fold"],"settings":state,"iterations":model.n_iter_.tolist()})
            for i,score in zip(test,p):
                records.append({"family_id":ids[i],"fold":fold["fold"],"label":int(y[i]),"head":head["id"],"probability":float(score)})
            save_json(CACHE/"oof-progress.json",{"records":records,"fits_completed":len(transformations)})
            save_json(CACHE/"transforms"/f"{head['id']}-fold{fold['fold']}.json",transformations[-1])
            guard()
    save_json(CACHE/"transforms-progress.json",transformations)
    return records,transformations


def scalar_inference(review_approved=False,table=None,guard=lambda:None):
    require_review(review_approved)
    registry=json.loads((STUDY/"test-registry.json").read_text(encoding="utf-8"))
    ids,y,x,counts,missing,schema=family_table() if table is None else table
    columns=[schema["names"].index(t["id"]) for t in registry["scalar_tests"]]
    values=x[:,columns]; observed=np.isfinite(values)
    eligible=observed.all(0)&(np.nanstd(values,axis=0)>0)
    effects=np.array([v[y==1][np.isfinite(v[y==1])].mean()-v[y==0][np.isfinite(v[y==0])].mean() for v in values.T])
    config=registry["inference"]; m=config["test_count"]
    rng=np.random.default_rng(config["permutation_seed"]); extreme=np.zeros(m,int)
    for iteration in range(config["permutations"]):
        if iteration%100==0:
            guard()
        perm=rng.permutation(y)
        null=values[perm==1].mean(0)-values[perm==0].mean(0)
        extreme+=eligible&(np.abs(null)>=np.abs(effects))
    p=np.where(eligible,(extreme+1)/(config["permutations"]+1),1.)
    order=np.argsort(p,kind="stable"); harmonic=sum(1/k for k in range(1,m+1))
    q=np.empty(m); q[order]=np.minimum(1,np.minimum.accumulate((p[order]*m*harmonic/np.arange(1,m+1))[::-1])[::-1])
    bootstrap=config["bootstrap"];rng=np.random.default_rng(bootstrap["seed"]); draws=[]
    for iteration in range(bootstrap["repeats"]):
        if iteration%100==0:
            guard()
        pos=rng.choice(np.flatnonzero(y==1),sum(y==1),replace=True); neg=rng.choice(np.flatnonzero(y==0),sum(y==0),replace=True)
        # Missing scalar values remain missing, never imputed for inference.
        draws.append(np.nanmean(values[pos],0)-np.nanmean(values[neg],0))
    ci=np.nanquantile(draws,[.025,.975],axis=0)
    results=[]
    for j,t in enumerate(registry["scalar_tests"]):
        a=values[y==1,j]; a=a[np.isfinite(a)]; b=values[y==0,j]; b=b[np.isfinite(b)]
        denom=np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2)) if len(a)>1 and len(b)>1 else np.nan
        valid_ci=len(a)>=bootstrap["minimum_observed_families_per_class"] and len(b)>=bootstrap["minimum_observed_families_per_class"]
        results.append({"id":t["id"],"effect":float(effects[j]) if np.isfinite(effects[j]) else None,"standardized_effect":float(effects[j]/denom) if denom>0 else None,"p":float(p[j]),"q_BY_24":float(q[j]),"p_eligible":bool(eligible[j]),"class_observed_families":[len(b),len(a)],"CI_pointwise_95":[float(ci[0,j]),float(ci[1,j])] if valid_ci else None,"status":"completed" if eligible[j] else "constant" if observed[:,j].all() else "descriptive"})
    return results


def synthetic_checks():
    a=np.array([[1.,np.nan,2.],[3.,np.nan,2.]])
    b=np.array([[100.,4.,2.]])
    ta,tb,state=standardize_train(a,b)
    assert state["median"]==[2.,0.,2.] and ta.shape==(2,1) and tb.shape==(1,1)
    assert np.allclose(ta[:,0],[-1,1]) and tb[0,0]==98
    try:
        require_review(False)
    except RuntimeError:
        pass
    else:
        raise AssertionError("review gate failed")
    return {"status":"passed","train_only_transform":True,"review_gate":True,"fits":0,"metrics_evaluations":0}
