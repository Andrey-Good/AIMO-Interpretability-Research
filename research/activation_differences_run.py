"""Complete bounded study run after acceptance of one exact review packet.

python -m research.activation_differences_run --accepted-packet-sha256 HASH
The hash is supplied by the coordinator only after independent pre-run review.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict

import numpy as np
import psutil
from threadpoolctl import threadpool_limits

from research.activation_differences import (CACHE, ROOT, STUDY, FEATURE_VERSION,
    canonical, digest, extract_case, save_json)
from research.activation_differences_predictor import (family_table, metrics,
    predict_all, scalar_inference)

CODE_PATHS=(ROOT/"research/activation_differences.py",ROOT/"research/activation_differences_predictor.py",ROOT/"research/activation_differences_run.py")
STAGE_CAPS={"extraction_checks":4*3600,"effects_maps":2*3600,"fits_controls_report":2*3600}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def clean(value):
    """Serialize undefined numerical summaries as JSON null, never nonstandard NaN."""
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value,(np.bool_,bool)):
        return bool(value)
    if isinstance(value,(np.integer,int)):
        return int(value)
    if isinstance(value,(np.floating,float)):
        return float(value) if np.isfinite(value) else None
    return value


class Resources:
    def __init__(self,prior):
        self.prior={k:float(prior.get(k,0)) for k in STAGE_CAPS}
        self.stage="extraction_checks";self.started=time.monotonic();self.process=psutil.Process()
        self.peak=0;self.scratch_peak=0;self.units=100;self.fits=0

    def snapshot(self):
        seconds=self.prior.copy();seconds[self.stage]+=time.monotonic()-self.started
        return {"stage_seconds":seconds,"total_execution_seconds":sum(seconds.values()),"peak_rss_bytes":self.peak,"scratch_peak_bytes":self.scratch_peak,"units_completed":self.units,"fits_completed":self.fits}

    def check(self,storage=False):
        memory=self.process.memory_info();self.peak=max(self.peak,memory.rss,getattr(memory,"peak_wset",0))
        if storage:
            size=sum(p.stat().st_size for p in CACHE.rglob("*") if p.is_file());self.scratch_peak=max(self.scratch_peak,size)
        state=self.snapshot()
        if state["total_execution_seconds"]>8*3600 or state["stage_seconds"][self.stage]>STAGE_CAPS[self.stage] or self.peak>12*1024**3 or self.scratch_peak>4*1024**3:
            save_json(CACHE/"resource-ledger.json",{**state,"status":"blocked_budget"})
            raise RuntimeError("registered resource ceiling exceeded")
        if storage:
            save_json(CACHE/"resource-ledger.json",state)

    def enter(self,stage):
        self.prior[self.stage]+=time.monotonic()-self.started
        self.started=time.monotonic();self.stage=stage;self.check(storage=True)


def binding_preflight(accepted_hash):
    packet_path=CACHE/"fixed-neutral-pre-review-packet.json"
    if digest(packet_path)!=accepted_hash:
        raise ValueError("accepted packet hash mismatch")
    packet=read_json(packet_path)
    if packet["feature_version"]!=FEATURE_VERSION:
        raise ValueError("accepted feature version mismatch")
    for path in CODE_PATHS:
        if packet["code_hashes"][str(path)]!=digest(path):
            raise ValueError(f"code changed after accepted review: {path.name}")
    for name,expected in packet["binding_hashes"].items():
        if digest(ROOT/name)!=expected:
            raise ValueError(f"frozen input artifact changed: {name}")
    registry=read_json(STUDY/"test-registry.json")
    inference=registry["inference"]
    if inference["test_count"]!=24 or inference["multiplicity"]["m"]!=24 or inference["multiplicity"]["method"]!="Benjamini-Yekutieli" or not inference["two_sided"]:
        raise ValueError("unsupported frozen inference contract")
    heads=registry["prediction"]["full_heads"]+registry["prediction"]["early_heads"]+registry["prediction"]["sensitivity_heads"]
    if len(heads)!=20 or len({h["id"] for h in heads})!=20 or registry["prediction"]["fit_count"]!=200:
        raise ValueError("head count contract")
    frozen=read_json(CACHE/"input-freeze.json");members=read_json(CACHE/"case-membership.json");folds=read_json(CACHE/"folds.json")
    if len(frozen["label_blind_inputs"])!=417 or len(members)!=417 or len({m["case_id"] for m in members})!=417:
        raise ValueError("case universe mismatch")
    families=defaultdict(set)
    for m in members:
        families[m["family_id"]].add(m["label"])
    if len(families)!=72 or any(len(v)!=1 for v in families.values()) or Counter(next(iter(v)) for v in families.values())!=Counter({0:36,1:36}):
        raise ValueError("family labels/universe")
    membership={m["family_id"]:m["fold"] for m in members}
    if hashlib.sha256(canonical(folds["folds"]).encode()).hexdigest()!=folds["membership_sha256"]:
        raise ValueError("fold membership content hash")
    seen=[]
    for fold in folds["folds"]:
        train=set(fold["train_ids"]);val=set(fold["inner_val_ids"]);test=set(fold["test_ids"])
        if train&val or train&test or val&test or train|val|test!=set(families):
            raise ValueError("fold leakage/coverage")
        if any(membership[f]!=fold["fold"] for f in test) or any(len({next(iter(families[f])) for f in part})!=2 for part in (train,val,test)):
            raise ValueError("fold class/membership mismatch")
        seen.extend(test)
    if len(seen)!=72 or set(seen)!=set(families):
        raise ValueError("one test fold per family")
    return packet,registry,frozen,{"packet_sha256":accepted_hash}


def audit_case_cache(row,schema,expected_pilot=None):
    path=CACHE/"cases"/(row["case_id"].replace(":","__")+".npz")
    meta=read_json(path.with_suffix(".json"))
    current=digest(path)
    if current!=meta["cache_sha256"] or expected_pilot is not None and current!=expected_pilot:
        raise ValueError("cache content hash mismatch")
    expected_schema=hashlib.sha256(canonical(schema).encode()).hexdigest()
    with np.load(path,allow_pickle=False) as values:
        required={"values","finite_counts","case_id","source_sha256","feature_version","schema_sha256","registry_sha256"}
        if set(values.files)!=required:
            raise ValueError("cache archive fields differ")
        for key,expected in (("case_id",row["case_id"]),("source_sha256",row["sha256"]),("feature_version",FEATURE_VERSION),("schema_sha256",expected_schema),("registry_sha256",digest(STUDY/"test-registry.json"))):
            if values[key].item()!=expected:
                raise ValueError(f"stale/mixed case cache: {key}")
        x=values["values"];n=values["finite_counts"]
        if x.shape!=(len(schema["names"]),) or n.shape!=x.shape or np.isinf(x).any() or np.any(n<0) or np.any(n[np.isnan(x)]!=0) or np.any(n[np.isfinite(x)]<1):
            raise ValueError("cache shape/nonfinite/count contract")
        # Undefined values have zero observation count; fixed lengths/counts never undefined.
        mandatory=[i for i,name in enumerate(schema["names"]) if schema["groups"][i] in ("L","early_L") or name.startswith("metadata/") and "position_fraction" not in name]
        if not np.isfinite(x[mandatory]).all():
            raise ValueError("undefined mandatory length/availability/count")
    if meta["input_file_sha256"]!=row["sha256"] or meta["case_id"]!=row["case_id"] or meta["family_id"]!=row["family_id"] or meta["feature_version"]!=FEATURE_VERSION:
        raise ValueError("case sidecar identity")
    return meta


def audit_oof(records,ids,y,membership,head_names):
    grouped=defaultdict(dict)
    labels=dict(zip(ids,y))
    for r in records:
        fam=r["family_id"];head=r["head"]
        if fam not in labels or fam in grouped[head] or r["label"]!=int(labels[fam]) or r["fold"]!=membership[fam] or not np.isfinite(r["probability"]) or not 0<=r["probability"]<=1:
            raise ValueError("invalid/duplicate/misaligned OOF")
        grouped[head][fam]=r
    if set(grouped)!=set(head_names) or any(set(grouped[h])!=set(ids) for h in head_names):
        raise ValueError("OOF head/family coverage")
    return {h:np.array([grouped[h][f]["probability"] for f in ids]) for h in head_names}


def oof_summary(records,ids,y,membership,registry,guard=lambda:None):
    """Paired class-stratified bootstrap of fixed OOF; no refitting uncertainty."""
    heads=registry["prediction"]["full_heads"]+registry["prediction"]["early_heads"]+registry["prediction"]["sensitivity_heads"]
    scores=audit_oof(records,ids,y,membership,["constant"]+[h["id"] for h in heads])
    summaries={}
    for name,p in scores.items():
        folds=[]
        for fold in sorted(set(membership.values())):
            take=np.array([membership[f]==fold for f in ids])
            folds.append({"fold":fold,"n":int(take.sum()),"AUROC":metrics(y[take],p[take])["AUROC"]})
        summaries[name]={"pooled_family_OOF":metrics(y,p),"per_fold":folds,"mean_fold_AUROC":float(np.mean([f["AUROC"] for f in folds]))}
    comparisons=[(h["id"],"EL" if h["id"] in {e["id"] for e in registry["prediction"]["early_heads"]} else "L") for h in heads if h["id"] not in ("L","EL")]+[("INT","ALL")]
    bootstrap=registry["prediction"]["oof_bootstrap"]
    rng=np.random.default_rng(bootstrap["seed"])
    draws={f"{h}_minus_{b}":[] for h,b in comparisons}
    # Reuse each class-stratified sample across all paired comparisons.
    for iteration in range(bootstrap["repeats"]):
        if iteration%25==0:
            guard()
        take=np.concatenate([rng.choice(np.flatnonzero(y==c),int(np.sum(y==c)),replace=True) for c in (0,1)])
        # Only primary metrics are bootstrapped; secondary metrics are reported above.
        sample={h:(metrics_primary(y[take],p[take])) for h,p in scores.items()}
        for h,b in comparisons:
            draws[f"{h}_minus_{b}"].append([sample[h][k]-sample[b][k] for k in ("AUROC","logloss")])
    paired=[]
    for h,b in comparisons:
        delta=[summaries[h]["pooled_family_OOF"][k]-summaries[b]["pooled_family_OOF"][k] for k in ("AUROC","logloss")]
        ci=np.quantile(draws[f"{h}_minus_{b}"],[.025,.975],axis=0)
        paired.append({"head":h,"baseline":b,"AUROC_difference":delta[0],"AUROC_CI95":ci[:,0].tolist(),"logloss_difference":delta[1],"logloss_CI95":ci[:,1].tolist(),"interpretation":"conditional on fixed fitted OOF; no refitting uncertainty"})
    return {"heads":summaries,"paired":paired,"OOF_audit":{"families_per_head":len(ids),"heads":len(scores),"valid":True}}


def metrics_primary(y,p):
    from sklearn.metrics import roc_auc_score,log_loss
    return {"AUROC":float(roc_auc_score(y,p)),"logloss":float(log_loss(y,p,labels=[0,1]))}


def summary_vector(v):
    v=np.asarray(v);v=v[np.isfinite(v)]
    return {"n":len(v),"mean":v.mean() if len(v) else None,"sample_sd":v.std(ddof=1) if len(v)>1 else None,"q10_q50_q90":np.quantile(v,[.1,.5,.9]).tolist() if len(v) else [None]*3}


def controls(table,members,frozen):
    ids,y,x,counts,missing,schema=table
    family_labels=dict(zip(ids,y));by_family=defaultdict(list)
    for m in members:
        by_family[m["family_id"]].append(m)
    provenance=frozen["collection_provenance"]
    rows=[]
    for key in ("collector_sha256","max_new_tokens","collector_and_limit"):
        def category(cid):
            p=provenance[cid]
            return str(p[key]) if key!="collector_and_limit" else str(p["collector_sha256"])+"|"+str(p["max_new_tokens"])
        vocab=sorted({category(m["case_id"]) for m in members})
        for label in (0,1):
            selected=[m for m in members if m["label"]==label]
            for value in vocab:
                families=[f for f in ids if family_labels[f]==label]
                fractions=[np.mean([category(m["case_id"])==value for m in by_family[f]]) for f in families]
                rows.append({"class":label,"category_type":key,"category":value,"cases":sum(category(m["case_id"])==value for m in selected),"families_with_category":sum(v>0 for v in fractions),"families_exclusively_category":sum(v==1 for v in fractions),"family_fraction_sum":sum(fractions),"mixed_families_with_category":sum(0<v<1 for v in fractions)})
    meta=[(i,n) for i,n in enumerate(schema["names"]) if n.startswith("metadata/") or n.startswith("L/")]
    lengths=[{"name":n,"class":label,"family_summary":summary_vector(x[y==label,i]),"families_any_case_missing":int(missing[y==label,i].sum())} for i,n in meta for label in (0,1)]
    coverage=[{"class":label,"cases_per_family":dict(Counter(len(by_family[f]) for f in ids if family_labels[f]==label)),"variants":dict(Counter(m["case_id"].split(":",1)[1] for m in members if m["label"]==label))} for label in (0,1)]
    return clean({"class_collector_limit":rows,"length_phase_availability":lengths,"variant_coverage":coverage,"unit":"family; case category counts additionally shown; mixed families explicitly retained"})


def descriptive_maps(table,guard=lambda:None):
    import csv
    ids,y,x,counts,missing,schema=table
    path=CACHE/"descriptive-family-catalogue.csv"
    with path.open("w",encoding="utf-8",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(["feature","head_group","status","nonrobust_n","robust_n","nonrobust_mean","robust_mean","nonrobust_sd","robust_sd","nonrobust_q10","nonrobust_q50","nonrobust_q90","robust_q10","robust_q50","robust_q90","nonrobust_anycase_missing","robust_anycase_missing"])
        statuses=Counter();prefixes=defaultdict(Counter)
        for j,name in enumerate(schema["names"]):
            if j%256==0:
                guard()
            a=summary_vector(x[y==0,j]);b=summary_vector(x[y==1,j])
            observed=x[np.isfinite(x[:,j]),j]
            status="absent" if not len(observed) else "constant" if np.ptp(observed)==0 else "descriptive"
            statuses[status]+=1;prefixes[name.split("/")[0]][status]+=1
            writer.writerow(clean([name,schema["groups"][j],status,a["n"],b["n"],a["mean"],b["mean"],a["sample_sd"],b["sample_sd"],*a["q10_q50_q90"],*b["q10_q50_q90"],int(missing[y==0,j].sum()),int(missing[y==1,j].sum())]))
    # Between-variant variation remains descriptive and family-balanced.
    members=read_json(CACHE/"case-membership.json");byfam=defaultdict(list)
    for m in members:
        with np.load(CACHE/"cases"/(m["case_id"].replace(":","__")+".npz")) as data:
            byfam[m["family_id"]].append(data["values"].copy())
    width=len(read_json(CACHE/"feature-schema.json")["names"])
    between=[]
    for fam in ids:
        matrix=np.stack(byfam[fam]);n=np.isfinite(matrix).sum(0)
        mean=np.divide(np.nansum(matrix,0),n,out=np.full(width,np.nan),where=n>0)
        m2=np.nansum((matrix-mean)**2,0)
        between.append(np.divide(m2,n-1,out=np.full(width,np.nan),where=n>1))
    np.savez_compressed(CACHE/"within-family-variant-variance.npz",family_ids=np.array(ids),variance=np.array(between))
    return {"path":str(path),"features":len(schema["names"]),"statuses":dict(statuses),"groups":{k:dict(v) for k,v in prefixes.items()},"between_variant_variance_path":str(CACHE/"within-family-variant-variance.npz"),"p_values":False}


def sensitivities_and_combinations(table,registry,guard=lambda:None):
    ids,y,x,counts,missing,schema=table;lookup={n:i for i,n in enumerate(schema["names"])}
    length=x[:,[i for i,g in enumerate(schema["groups"]) if g=="L"]]
    design=np.column_stack([np.ones(len(ids)),length])
    logg=x[:,lookup["L/log_G"]];edges=np.quantile(logg,np.linspace(0,1,6))
    bins=np.searchsorted(edges[1:-1],logg,side="right")
    overlaps=[]
    for bin_id in range(5):
        take=bins==bin_id;class_counts=[int(np.sum(take&(y==label))) for label in (0,1)]
        overlaps.append({"bin":bin_id,"edges":edges[bin_id:bin_id+2].tolist(),"class_families":class_counts,"adequate_overlap":min(class_counts)>=3})
    residual=[];bin_effects=[]
    for test in registry["scalar_tests"]:
        guard();value=x[:,lookup[test["id"]]];valid=np.isfinite(value)
        result=np.full(len(ids),np.nan)
        if valid.any():
            beta=np.linalg.pinv(design[valid])@value[valid]
            result[valid]=value[valid]-design[valid]@beta
        residual.append({"id":test["id"],"class_summary":[summary_vector(result[y==label]) for label in (0,1)],"p_value":None,"interpretation":"full-sample descriptive OLS scalar~fixed length; no conditional causal claim"})
        for overlap in overlaps:
            take=bins==overlap["bin"]
            bin_effects.append({"id":test["id"],"bin":overlap["bin"],"status":"descriptive" if overlap["adequate_overlap"] else "absent_overlap","class_summary":[summary_vector(value[take&(y==label)]) for label in (0,1)] if overlap["adequate_overlap"] else None})
    combos=[];scatter=[]
    for term in registry["interactions"]:
        guard();values=x[:,[lookup[n] for n in term["operands"]]]
        med=np.nanmedian(values,axis=0);valid=np.isfinite(values).all(1)
        products=np.prod(values-med,axis=1)
        regime=np.sum((values>=med)*(2**np.arange(values.shape[1])),axis=1)
        combos.append({"id":term["id"],"operands":term["operands"],"pooled_medians":med.tolist(),"product":"product of raw components minus their pooled label-blind medians; differs from train-z clipped predictor interactions","class_product_summary":[summary_vector(products[y==label]) for label in (0,1)],"regimes":[{"class":label,"counts":dict(Counter(regime[valid&(y==label)].tolist())),"missing_families":int(np.sum(~valid&(y==label)))} for label in (0,1)],"p_value":None})
        scatter.append({"id":term["id"],"family_ids":ids,"family_labels":y.tolist(),"components":clean(values),"centered_product":clean(products),"regime":clean(np.where(valid,regime,np.nan))})
    save_json(CACHE/"combination-family-scatter.json",clean(scatter))
    # Case-level component views use the same fixed pooled FAMILY medians.
    members=read_json(CACHE/"case-membership.json");case_views=[]
    for m in members:
        with np.load(CACHE/"cases"/(m["case_id"].replace(":","__")+".npz")) as data:
            values=data["values"]
            case_views.append({"case_id":m["case_id"],"family_id":m["family_id"],"components":{t["id"]:clean(values[lookup[t["id"]]]) for t in registry["scalar_tests"]}})
    save_json(CACHE/"combination-case-components.json",case_views)
    return clean({"length_quintile_overlap":overlaps,"scalar_length_bin_descriptives":bin_effects,"residual_descriptives":residual,"combinations":combos,"regimes_interpretation":"fixed pooled median >= sign regimes; no label-selected threshold, map/combo p-values absent"})


ABSENT_GROUPS=["full_vocabulary_logits","complete_token_h_trajectory","full_r_u_vectors","Q_K_V","attention_weights","individual_attention_head_outputs","MLP_gate_up_hidden_states","full_coordinate_covariance","independent_stochastic_response_repeats"]


def report(result,directory=STUDY):
    save_json(directory/"result.json",clean(result))
    lines=["# Activation differences: exploratory исследование", "", f"Статус: **{result['status']}**. Единица анализа — семья; {result['families']} семей, {result['cases']} случаев. Метка — имеющаяся historical_robust в accepted-EOS корпусе.", "", "Признаки случая усредняются по наблюдаемым случаям семьи; каждая семья имеет одинаковый вес. Полный EOS и набор доступных вариантов нужны на входе основного предиктора. Early использует первые 256 исходных шагов и по-прежнему условен на accepted-EOS выборку вариантов.", "", "## Предикторы", "", "| Head | Pooled family AUROC | Pooled logloss | Mean fold AUROC |", "|---|---:|---:|---:|"]
    for name,item in result.get("prediction",{}).get("heads",{}).items():
        m=item["pooled_family_OOF"]
        lines.append(f"| {name} | {m['AUROC']:.4f} | {m['logloss']:.4f} | {item['mean_fold_AUROC']:.4f} |")
    lines.extend(["", "Primary — pooled family OOF AUROC/logloss; mean-fold AUROC описывает другую агрегацию. AP/Brier/balanced accuracy при 0,5 и fold AUROC сохранены в result.json. Paired CI — bootstrap фиксированных OOF, без неопределённости переобучения.", "", "## 24 заданных scalar tests", "", "| ID | Robust−nonrobust | CI95 | p | BY q | Status |", "|---|---:|---|---:|---:|---|"])
    for item in result.get("scalar_tests",[]):
        lines.append(f"| {item['id']} | {item['effect']} | {item['CI_pointwise_95']} | {item['p']:.4g} | {item['q_BY_24']:.4g} | {item['status']} |")
    lines.extend(["", "CI — pointwise class-stratified family bootstrap. Все 24 tests входят в BY; undefined/constant сохраняют p=1. Global permutations — marginal reference с предположением exchangeability, не поправка на collector/limit/length и не причинный test.", "", "## Охват и ограничения", "", f"Descriptive catalogue: {result.get('descriptive',{}).get('features',0)} признаков; полный class/family catalogue приватный. Все 12 сочетаний описаны без дополнительных p; raw только descriptive на 18 случаях/6 семьях. Отсутствующие tensors: {', '.join(ABSENT_GROUPS)}.", "", "Происхождение historical labels частично неизвестно: правило присвоения, число исторических перефразов, grading conditions, response identity/overlap и дата labels не восстановлены. Alias модели не устанавливает тождество условий оценивания. Отбор 36/36 семей из 137 и accepted-EOS исключения ограничивают estimand. Варианты доступны неравномерно; 15 canonical cases отсутствуют. CSV text имеет расхождения с canonical inputs, признаки берутся из проверенных H5.", "", "Existing CV уже exploratory; повторные folds не являются независимым подтверждением. Предсказательная ассоциация не доказывает причинность, перенос на исходные 137 семей или новую устойчивость. Длины, provenance overlap, missingness, 12 combinations и descriptive residuals приведены в result.json. При недостаточном overlap эффекты не объявляются отделёнными от условий сбора.", "", "Результат требует отдельного независимого post-run review. Коммит и публикация не выполнены.", "", "## Ресурсы", "", json.dumps(result.get("resources",{}),ensure_ascii=False), ""])
    (directory/"REPORT_RU.md").write_text("\n".join(lines),encoding="utf-8")


def run(accepted_packet_sha256):
    packet,registry,frozen,receipt=binding_preflight(accepted_packet_sha256)
    existing=CACHE/"oof-progress.json"
    if existing.exists() and read_json(existing).get("fits_completed",0)>0:
        raise RuntimeError("previous real fitting progress exists; inspect it before a new execution")
    resources=Resources(packet["prior_execution_stage_seconds"])
    schema=read_json(CACHE/"feature-schema.json");caseinfo=[]
    base={"experiment_id":registry["experiment_id"],"status":"running","families":72,"cases":417,"input_sha256":registry["data"]["ready_sha256"],"accepted_packet_sha256":accepted_packet_sha256,"code_hashes":packet["code_hashes"],"feature_version":FEATURE_VERSION,"provenance":packet["provenance"],"deviations":packet["corrections"],"absent_groups":ABSENT_GROUPS,"exploratory":True}
    save_json(CACHE/"run-status.json",base)
    try:
        with threadpool_limits(limits=8):
            for row in frozen["label_blind_inputs"]:
                resources.check(storage=True)
                path=CACHE/"cases"/(row["case_id"].replace(":","__")+".npz")
                if path.exists():
                    # Reuse only current compatible caches; verify source remains unchanged.
                    if digest(ROOT/"data/eos-corpus"/row["h5_path"])!=row["sha256"]:
                        raise ValueError("cached source changed")
                else:
                    actual,info=extract_case(row,guard=resources.check)
                    if actual!=schema:
                        raise ValueError("remaining extraction schema differs")
                meta=audit_case_cache(row,schema,packet["pilot_cache_sha256"].get(row["case_id"]))
                caseinfo.append(meta);resources.units=58+len(caseinfo)
                save_json(CACHE/"extraction-progress.json",{"completed":len(caseinfo),"cases":caseinfo})
            if sum(c["raw_present"] for c in caseinfo)!=18 or len({c["family_id"] for c in caseinfo if c["raw_present"]})!=6:
                raise ValueError("raw availability universe changed")
            table=family_table();ids,y,x,counts,missing,fullschema=table
            if len(ids)!=72 or Counter(y)!=Counter({0:36,1:36}) or np.isinf(x).any():
                raise ValueError("family table pre-inference audit")
            np.savez_compressed(CACHE/"family-features.npz",family_ids=np.array(ids),labels=y,values=x,case_finite_counts=counts,any_case_missing=missing)
            save_json(CACHE/"family-feature-schema.json",fullschema)
            resources.units=500;resources.check(storage=True)
            resources.enter("effects_maps")
            # Provenance/length/availability controls precede all marginal tests.
            control=controls(table,read_json(CACHE/"case-membership.json"),frozen)
            save_json(CACHE/"controls.json",control)
            base["controls"]=control
            effects=scalar_inference(receipt,table,guard=resources.check)
            save_json(CACHE/"scalar-tests.json",clean(effects));resources.units=600
            base["scalar_tests"]=effects
            descriptives=descriptive_maps(table,guard=resources.check)
            sensitivity=sensitivities_and_combinations(table,registry,guard=resources.check)
            save_json(CACHE/"sensitivities-combinations.json",sensitivity);resources.units=700
            base.update({"descriptive":descriptives,"sensitivities":sensitivity})
            resources.enter("fits_controls_report")
            def fit_guard():
                if (CACHE/"oof-progress.json").exists():
                    resources.fits=read_json(CACHE/"oof-progress.json")["fits_completed"]
                    resources.units=700+resources.fits
                resources.check(storage=True)
            oof,transforms=predict_all(receipt,table,guard=fit_guard)
            if len(transforms)!=200:
                raise ValueError("not200 completed fits")
            with (CACHE/"oof.jsonl").open("w",encoding="utf-8") as file:
                for record in oof:
                    file.write(json.dumps(record)+"\n")
            members=read_json(CACHE/"case-membership.json")
            membership={m["family_id"]:m["fold"] for m in members}
            prediction=oof_summary(oof,ids,y,membership,registry,guard=resources.check)
            scores={(r["family_id"],r["head"]):r["probability"] for r in oof}
            # Case tracing duplicates family scores, not independent predictions/metrics.
            with (CACHE/"case-family-score-tracing.jsonl").open("w",encoding="utf-8") as file:
                for m in members:
                    file.write(json.dumps({**m,"unit":"case_trace_of_family_score","scores":{h:scores[(m["family_id"],h)] for h in prediction["heads"]}})+"\n")
            resources.units=960;resources.check(storage=True)
            base.update({"status":"completed_awaiting_post_review","scalar_tests":effects,"prediction":prediction,"controls":control,"descriptive":descriptives,"sensitivities":sensitivity,"coverage":{"case_extraction":"completed","stored_numeric_groups":descriptives["groups"],"raw":"descriptive","missing_tensors":{n:"absent" for n in ABSENT_GROUPS},"scalar_tests":24,"interactions":12,"heads":20,"fits":200,"OOF":"completed"},"resources":resources.snapshot(),"private_artifacts":{"root":str(CACHE),"family_table":"family-features.npz","OOF":"oof.jsonl","folds":"folds.json","transforms":"transforms-progress.json","finite_counts":"family-features.npz"}})
            report(base);resources.units=1000;resources.check(storage=True)
            base["resources"]=resources.snapshot();save_json(STUDY/"result.json",clean(base));save_json(CACHE/"run-status.json",clean(base))
    except BaseException as exc:
        base.update({"status":"blocked_budget" if "ceiling" in str(exc) else "blocked_method","failure":{"type":type(exc).__name__,"message":str(exc)},"resources":resources.snapshot(),"partial_artifacts_retained":True})
        save_json(CACHE/"run-status.json",clean(base));save_json(STUDY/"result.json",clean(base))
        raise
    return base


def synthetic_checks():
    """Known toy predictions only: no fit and no real corpus class summary/inference."""
    import copy
    registry=copy.deepcopy(read_json(STUDY/"test-registry.json"))
    registry["prediction"]["oof_bootstrap"]["repeats"]=8
    heads=registry["prediction"]["full_heads"]+registry["prediction"]["early_heads"]+registry["prediction"]["sensitivity_heads"]
    ids=["toy0","toy1","toy2","toy3"];y=np.array([0,0,1,1]);membership=dict(zip(ids,[1,2,1,2]))
    records=[]
    for head in ["constant"]+[h["id"] for h in heads]:
        p=np.full(4,.5) if head=="constant" else np.where(y==1,.8,.2) if head=="ALL" else np.where(y==1,.75,.25)
        records.extend({"family_id":f,"label":int(label),"fold":membership[f],"head":head,"probability":float(score)} for f,label,score in zip(ids,y,p))
    output=oof_summary(records,ids,y,membership,registry)
    assert output["heads"]["constant"]["pooled_family_OOF"]["AUROC"]==.5
    assert np.isclose(output["heads"]["constant"]["pooled_family_OOF"]["logloss"],np.log(2))
    assert output["heads"]["ALL"]["pooled_family_OOF"]["AUROC"]==1
    paired=next(p for p in output["paired"] if p["head"]=="ALL" and p["baseline"]=="L")
    assert np.isclose(paired["logloss_difference"],-np.log(.8)+np.log(.75))
    assert np.allclose(paired["logloss_CI95"],paired["logloss_difference"])
    try:
        audit_oof(records+[records[0]],ids,y,membership,["constant"]+[h["id"] for h in heads])
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate OOF was accepted")
    assert summary_vector(np.array([1.,3.,np.nan]))["mean"]==2
    toy_dir=CACHE/"synthetic-report";toy_dir.mkdir(exist_ok=True)
    report({"status":"synthetic_fixture_only","families":4,"cases":4,"prediction":output},toy_dir)
    assert read_json(toy_dir/"result.json")["status"]=="synthetic_fixture_only"
    assert "Pooled family AUROC" in (toy_dir/"REPORT_RU.md").read_text(encoding="utf-8")
    return {"status":"passed","checks":["OOF family/fold/order audit","duplicate rejection","known pooled/fold metrics","known paired logloss difference and toyCI","summary missingness","report JSON/Markdown wiring"],"toy_bootstrap_repeats":8,"real_fits":0,"real_metrics":0,"real_statistical_runs":0}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-checks",action="store_true")
    parser.add_argument("--accepted-packet-sha256")
    args=parser.parse_args()
    if args.synthetic_checks:
        print(json.dumps(synthetic_checks()))
    elif args.accepted_packet_sha256:
        run(args.accepted_packet_sha256)
    else:
        parser.error("only --synthetic-checks or accepted packet hash is supported")
