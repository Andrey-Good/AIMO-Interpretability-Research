"""Frozen nested family evaluation with fold-local, separately reviewed rounds."""
from __future__ import annotations
import argparse
import copy
import time
import numpy as np
from research.phase_summary_support import (CACHE,FREEZE,STUDY,Limit,anchor_budget,canonical,code_hashes,
    digest,gpu_gate,read,require_gate,save,snapshot,supervised)
from research.phase_summary_features import View,prepare,synthetic_checks as feature_checks
from research.phase_summary_predictor import (cached_fit,family_loss,family_points,inner_splits,metrics,
    predict_checkpoint,synthetic_checks as predictor_checks,derive_refit_schedule,refit_epoch_count)

def candidates():
    base=dict(group='geometry',stats='raw',covariates='counts',architecture='gru',compression=32,
        hidden=16,lr=.001,weight_decay=.01,dropout=.1,min_epochs=80,max_epochs=400,patience=50)
    out=[]
    def add(name,**kwargs):out.append(dict(base,name=name,**kwargs))
    add('old_length',group='counts',architecture='logistic',covariates='length')
    add('rich_counts',group='counts',architecture='logistic',covariates='counts')
    add('rich_counts_mlp',group='counts',architecture='mlp',covariates='counts')
    # All raw M2, means, and identical count sets are the first neural batch.
    for g in ('geometry','h','joint'):
        for architecture in ('gru','mlp'):add('raw_'+g+'_'+architecture,group=g,architecture=architecture)
    # No count/length input; masks remain explicit, so implicit length is possible.
    for g in ('geometry','h','joint'):
        for architecture in ('gru','mlp'):
            add('meanvar_'+g+'_'+architecture,group=g,stats='meanvar',covariates='missing',architecture=architecture)
        add('meanvar_counts_'+g,group=g,stats='meanvar',covariates='counts')
    for g in ('geometry','h'):
        for stat in ('mean','variance','m2'):
            add(stat+'_'+g,group=g,stats=stat,covariates='counts' if stat=='m2' else 'missing')
    for g in ('geometry','h'):
        for phase in range(3):
            add('phase_'+str(phase)+'_'+g,group=g,stats='meanvar',covariates='missing',phases=[phase])
    # G is structurally missing when confirmed segmentation is present; audit it,
    # retain it in the raw all-fields model, but do not invent a G-only signal fit.
    for g in ('h','joint'):
        for compression in (16,64):
            add('compression_'+str(compression)+'_'+g,group=g,stats='meanvar',covariates='missing',compression=compression)
        for blocks in (list(range(2,36,3)),list(range(1,36,2))):
            add('blocks_'+str(len(blocks))+'_'+g,group=g,stats='meanvar',covariates='missing',blocks=blocks)
    return out
def indices_for(rows,families):return [i for i,r in enumerate(rows) if r['family_id'] in set(families)]
def maximum_fit_ceiling():
    return 1727+sum(read(f)['status']=='failed' for f in (CACHE/'fits').glob('*/receipt.json'))
CORE_NAMES=('old_length','rich_counts','rich_counts_mlp','raw_geometry_gru','raw_h_gru','raw_joint_gru',
    'meanvar_geometry_gru','meanvar_h_gru','meanvar_joint_gru',
    'meanvar_counts_geometry','meanvar_counts_h','meanvar_counts_joint')
def endpoint_order():
    allc={c['name']:c for c in candidates()}
    return [allc[n] for n in CORE_NAMES]+[c for c in candidates() if c['name'] not in CORE_NAMES]
def calibration_design():
    d=snapshot();sizes=[]
    for fold in d['folds']:
        tr=indices_for(d['rows'],fold['train']+fold['validation'])
        for inner,(a,b) in enumerate(inner_splits(d['rows'],tr),1):sizes.append((len(a)+len(b),len(a),-fold['fold'],-inner,fold['fold'],inner,a,b))
    _,_,_,_,fold,inner,a,b=max(sizes)
    configs=[dict(next(c for c in candidates() if c['name']=='raw_'+g+'_gru'),
        name='calibration_'+g,compression=64,hidden=32,max_epochs=160,min_epochs=80) for g in ('geometry','h','joint')]
    return dict(maximum_actual_fits=3,configs=configs,outer_fold=fold,inner_fold=inner,train_indices=a,validation_indices=b,
        selection_rule='Largest outer-train case total then inner-train case count; deterministic smaller fold/inner tie break, without quality or outer evaluation',
        unchanged_original_deadline_unix=read(CACHE/'budget.json')['absolute_deadline_unix'],
        checkpoints_eligible_from_epoch=1,diagnostic_min_epochs=80,max_epochs=160,
        continuation_diagnostic_min_epochs=160,all_study_longer_cap_epochs=800,
        goal='Only cost/memory calibration of resident arrays and largest64 compression/32 hidden; no global feature selection from its quality')
def calibration(device):
    packet=require_gate('calibration');d=snapshot();design=packet['calibration'];limit=Limit(read(CACHE/'budget.json')['absolute_deadline_unix'])
    records=[]
    for cfg in design['configs']:
        p,diag,key=cached_fit(View(d['rows'],cfg),design['train_indices'],design['validation_indices'],cfg,device,limit,
            dict(stage='calibration',outer_fold=design['outer_fold'],inner_fold=design['inner_fold']))
        receipt=read(CACHE/'fits'/key/'receipt.json');records.append(dict(name=cfg['name'],attempt_id=key,seconds=receipt['seconds'],diagnostics=diag))
        save(CACHE/'resident-calibration-receipt.json',dict(status='partial',fits=records,original_budget=read(CACHE/'budget.json')))
    result=dict(status='completed_only3_awaiting_root_resource_gate',fits=records,original_budget=read(CACHE/'budget.json'),
        packet_sha256=digest(CACHE/'neutral-pre-review-packet.json'),design=design)
    save(CACHE/'resident-calibration-receipt.json',result)
    resident_resource_forecast();return result
def audit_splits():
    d=snapshot();out=[]
    for fold in d['folds']:
        tr=indices_for(d['rows'],fold['train']+fold['validation']);outer=set(fold['test'])
        inner=inner_splits(d['rows'],tr)
        for a,b in inner:
            af={d['rows'][i]['family_id'] for i in a};bf={d['rows'][i]['family_id'] for i in b}
            assert not af&bf and not (af|bf)&outer
        out.append(dict(fold=fold['fold'],inner_train_cases=[len(a) for a,b in inner],inner_validation_cases=[len(b) for a,b in inner]))
    return dict(outer_exact_frozen=True,inner_stratified_three_family_folds=True,all_family_leakage_checks_passed=True,fold_sizes=out)
def make_packet():
    d=snapshot();receipt=read(CACHE/'preparation-receipt.json')
    p=dict(status='actual_code_ready_no_fit',code_hashes=code_hashes(),input_freeze_sha256=digest(FREEZE),
        preparation_receipt_sha256=digest(CACHE/'preparation-receipt.json'),data=dict(cases=426,families=72,
            family_labels_unchanged=True,outer_folds=10,phase_shapes=receipt['array_sha256'],source_check_scope=receipt['check_scope']),
        candidates=candidates(),splits=audit_splits(),tests=feature_checks()|predictor_checks(),
        protocol=dict(primary='Pooled OOF family logloss; each family probability arithmetic mean of case probabilities',
            secondary=['pooled_family_AUROC','AP','Brier','balanced_accuracy_at_0.5','row_metrics','mean_fold_metrics_separately'],
            comparisons='All raw models + exact same rich counts versus rich counts baseline; mean/variance models alone and +same counts versus counts; historical two-length arm on same 426 cases, not old 417 score',
            transforms='Fixed signed log; current training families only weighted coordinate mean/SD; missing imputed at training mean; clip z to +-20; learned linear compression optimized only on train',
            selection='Pooled inner-OOF family logloss across3 splits within each outer fold. Logistic old-length/rich-counts baselines select C=.1/1/10 using the same inner folds. Every epoch is checkpoint-eligible; refit is exactly median winning inner best epochs >=1 with no diagnostic80/160 floor. Outer never visible to proposer/critic.',
            plateau='10-epoch LR warmup; diagnostic run minimum80, max400; every epoch1+ eligible as best; validation patience50; ReduceLR patience20 factor0.5; restore best; trace train+inner validation metrics/lr per epoch. Longer diagnostic run min160/max800 still may restore an early best; maxepoch is not convergence.',
            adaptive='One reviewed round per outer fold after fixed inner batch. Fresh Sol proposer reads only that fold inner results, then DIFFERENT fresh Sol critic reviews exact proposed config/code. Gate binds packet+config+existing base name; allowed one-coordinate change architectureGRU/MLP, compression16/32/64, hidden8/16/32, lr.0003/.001/.003, weight_decay .001/.01/.1, blocks12/18/36, phases subsetsQ/R/A; data/labels/folds/eval unchanged. No other-fold inner or outer results in packets.',
            budget=dict(hours=12,anchor='first scientific pilot launch',automatic_extension=False,
                training_reserve_seconds=3600,coordination_and_review_forecast_seconds=5400,
                final_aggregation_postreview_reserve_seconds=3600),
            pilot='One logistic rich-count fit plus geometry/h/joint raw GRU on first inner split, full plateau policy. No outer evaluation. Root measured resource gate before full batches.',
            stages=['prepare/tests','old_bounded_pilot4_complete','resident_cache_profile_no_fit_and_synthetic_equivalence',
                'fresh_pre_review_calibration_gate','bounded_resident_calibration3','root_resource_gate',
                'core12_endpoint_major_all10_inner_then_refit_sealed','longer_inner_all_fields_diagnostics_if_budget',
                'one_fold_local_fresh_proposer_and_different_critic_each_fold','remaining26_endpoint_major_if_budget',
                'close_all_model_selection','aggregate_complete_endpoints','fresh_post_review'],
            stop='NaN/OOM/leakage/12h limit: preserve failure/checkpoints, stop series; no silent retry or budget extension',
            uncertainty='Exploratory previously seen 72 families; all multiple candidates retained, no pristine-test/causal claim'),
        resources=dict(pilot_fits=4,fixed_candidates=len(candidates()),fixed_inner_fits=len(candidates())*3*10+120,
            adaptive_inner_fits=30,continuation_inner_fits=30,outer_refits=(len(candidates())+2)*10,
            cuda='existing main-repo .venv only; sequential; RTX3060Ti8GB;2500MiBreserve; no external compute/model downloads'))
    import platform,torch
    p['environment']=dict(python=platform.python_version(),torch=torch.__version__,torch_cuda=torch.version.cuda,
        cuda_available=torch.cuda.is_available(),gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    p['evidence_sha256']={n:digest(CACHE/n) for n in ('math-and-freeze-tests.json','job-boundary-test-results.json') if (CACHE/n).exists()}
    p['plan_sha256']=digest(STUDY/'PLAN_RU.md') if (STUDY/'PLAN_RU.md').exists() else None
    if (CACHE/'pilot-receipt.json').exists():
        p['status']='resident_revision_ready_pilot4_completed_calibration3_not_authorized_yet'
        fit_receipts=[read(f) for f in (CACHE/'fits').glob('*/receipt.json')]
        p['actual_scientific_attempts']=len(fit_receipts)
        p['completed_scientific_fits']=sum(r['status']=='completed' for r in fit_receipts)
        p['failed_scientific_attempts']=sum(r['status']=='failed' for r in fit_receipts)
        p['actual_pilot_receipt_sha256']=digest(CACHE/'pilot-receipt.json')
        p['original_budget']=read(CACHE/'budget.json')
        p['pilot_original_packet_sha256']=digest(CACHE/'pilot-original-neutral-packet.json')
        p['protocol']['selection']+=' Neural refit LR is pointwise median of the three winning inner LR traces, shorter trace held at its last LR; frozen for all folds before any outer prediction.'
        p['protocol']['plateau']+=' The longer-budget endpoint is a fresh longer fit, not checkpoint continuation. Explicit CUDA RNG is now saved; incomplete fit still requires investigation, not automatic resume.'
        if (CACHE/'resource-forecast-v2.json').exists():p['archived_old_cpu_forecast_sha256']=digest(CACHE/'resource-forecast-v2.json')
        if (CACHE/'revision-boundary-tests.json').exists():p['revision_boundary_tests_sha256']=digest(CACHE/'revision-boundary-tests.json')
        p['calibration']=calibration_design()
        p['protocol']['checkpoint_correction_basis']='General validation logic: diagnostic minimum controls stopping, not best-checkpoint eligibility; no global feature/model choice from one-fold pilot quality'
        p['protocol']['cache']='Identical train-only CPU transform once, contiguous FP32 arrays copied once to GPU; same permutation/batch loss/gradient math, no feature extraction or H2D feature transfer per epoch;2500MiBreserve+memory-plan gate'
        p['protocol']['traversal']='Core9 feature endpoints + oldlength/richcounts/richcountsMLP baselines. For EACH endpoint all10 inner selections freeze before all10 refits; complete426-case endpoint predictions stay sealed from later selection. Budget/resource-only admission before new endpoint, explicit omitted/incomplete names; no dropping folds and no outer-quality scheduling.'
        p['core_endpoint_names']=list(CORE_NAMES);p['endpoint_order']=[c['name'] for c in endpoint_order()]
        if (CACHE/'resident-cache-profile.json').exists():p['resident_cache_profile_sha256']=digest(CACHE/'resident-cache-profile.json')
        if (CACHE/'resident-equivalence-tests.json').exists():p['resident_equivalence_tests_sha256']=digest(CACHE/'resident-equivalence-tests.json')
        if (CACHE/'resident-forecast-tests.json').exists():p['resident_forecast_tests_sha256']=digest(CACHE/'resident-forecast-tests.json')
        if (CACHE/'fixed-log-cache-receipt.json').exists():p['fixed_log_cache_receipt_sha256']=digest(CACHE/'fixed-log-cache-receipt.json')
        if (CACHE/'checkpoint-io-tests.json').exists():p['checkpoint_io_tests_sha256']=digest(CACHE/'checkpoint-io-tests.json')
        p['resource_forecast_protocol']=dict(status='HOLD_FULL_until_actual_calibration_and_affirmative_root_gate',
            method='Largest64/32 resident calibration per-epoch timing includes history/checkpoint IO; separate measured preparation. Empirical stops,160 sensitivity and400/800 cap sensitivity; longer/adaptive reserve always>=160epochs. Outer ratio at least1.5 and actual maximum;50percent allowance;90min coordination+60min final reserve.',
            workload_mode='anytime_endpoint_major',maximum_total_actual_fits=maximum_fit_ceiling(),
            admission='Before each endpoint reserve its measured empirical cost plus remaining longer/adaptive/review/final reserve. Hard original deadline and fit count stop attempts. Incomplete endpoints omitted explicitly, outer quality sealed until selection is permanently closed.',
            storage='8GiB private artifact disk reserve checked before every actual fit')
        p['runtime_technical_guards']=dict(immutable_original_budget=True,atomic_checkpoint_replace_same_io_bounded_retries=True,
            per_epoch_gpu_free_reserved_and_peak_logged=True,per_epoch_2500MiB_reserve_enforced=True)
        if p['failed_scientific_attempts']:
            p['status']='technical_checkpoint_io_recovery_ready_no_restart_authorized'
            p['failed_attempt_receipt_sha256']={r['attempt_id']:digest(CACHE/'fits'/r['attempt_id']/'receipt.json') for r in fit_receipts if r['status']=='failed'}
    save(CACHE/'neutral-pre-review-packet.json',p);return p
def pilot(device):
    require_gate('pilot');d=snapshot();rows=d['rows'];budget=anchor_budget();limit=Limit(budget['absolute_deadline_unix'])
    fold=d['folds'][0];train=indices_for(rows,fold['train']+fold['validation']);a,b=inner_splits(rows,train)[0]
    chosen=[c for c in candidates() if c['name'] in ('rich_counts','raw_geometry_gru','raw_h_gru','raw_joint_gru')]
    records=[]
    for cfg in chosen:
        p,diag,key=cached_fit(View(rows,cfg),a,b,cfg,device,limit,dict(stage='pilot',outer_fold=1,inner_fold=1))
        receipt=read(CACHE/'fits'/key/'receipt.json');records.append(dict(name=cfg['name'],attempt_id=key,seconds=receipt['seconds'],diagnostics=diag))
    neural=[r['seconds'] for r in records if r['name']!='rich_counts']
    # Pessimistic measured maximum; include coordination and post-review reserve.
    count=len(candidates())*3*10+120+60+(len(candidates())+2)*10
    expected=max(neural)*count*1.25+5400+3600
    result=dict(status='completed_awaiting_root_resource_gate',fits=records,budget=budget,
        forecast=dict(total_remaining_fit_upper_count=count,maximum_neural_pilot_seconds=max(neural),
            conservative_seconds=expected,remaining_seconds=limit.remaining(),fits_within_remaining_budget=expected<=limit.remaining(),
            method='maximum measured full-plateau fit x remaining planned fits x1.25 plus90min coordination+60min finalization; root may revise documented budget allocation, not silently curtail'))
    save(CACHE/'pilot-receipt.json',result);return result
def resource_forecast():
    """Cap-aware workload reservation, explicitly not a proven wall-time bound."""
    pilot=read(CACHE/'pilot-receipt.json');d=snapshot();budget=read(CACHE/'budget.json')
    measured={r['name']:r['seconds']/max(1,r['diagnostics']['epochs']) for r in pilot['fits']}
    geo=measured['raw_geometry_gru'];wide=max(measured['raw_h_gru'],measured['raw_joint_gru'])
    # All outer/train size ratios, not an assumed 1.5 approximation.
    ratios=[]
    for fold in d['folds']:
        tr=indices_for(d['rows'],fold['train']+fold['validation'])
        ratios.extend(len(tr)/len(a) for a,b in inner_splits(d['rows'],tr))
    outerratio=max(1.5,max(ratios))
    def shape(cfg):
        stats=1 if cfg['stats'] in ('mean','variance','m2') else 2
        coords=(13 if cfg['group']=='geometry' else 4096 if cfg['group']=='h' else 4109)
        width=len(cfg.get('phases',[0,1,2,3]))*stats*coords
        blocks=len(cfg.get('blocks',list(range(36))));comp=min(width,cfg.get('compression',32));hidden=cfg.get('hidden',16)
        return width,blocks,comp,hidden
    def operations(width,blocks,comp,hidden):
        return blocks*(width*comp+3*hidden*(comp+hidden))+hidden*(hidden+14)
    reference=operations(32768,36,32,16)
    def seconds(cfg,epochs,outer=False):
        if cfg['architecture']=='logistic':return 3*measured['rich_counts']*outerratio
        width,blocks,comp,hidden=shape(cfg)
        if cfg['group']=='geometry':rate=geo*max(1,operations(width,blocks,comp,hidden)/operations(104,36,32,16))
        else:
            io=width*blocks/(32768*36);compute=operations(width,blocks,comp,hidden)/reference
            rate=geo+(wide-geo)*max(io,compute)
        return epochs*rate*(outerratio if outer else 1)
    detail=[];total=0
    for cfg in candidates():
        inner_count=90 if cfg['architecture']=='logistic' else 30
        cap=cfg['max_epochs']
        inner=inner_count*seconds(cfg,cap);outer=10*seconds(cfg,cap,True)
        total+=inner+outer
        detail.append(dict(name=cfg['name'],inner_fits=inner_count,refits=10,max_epochs=cap,
                           estimated_inner_seconds=inner,estimated_refit_seconds=outer))
    # Stronger than the single-coordinate menu: conservatively allow the largest
    # dimensions/compression/hidden/max_epochs together for the two adaptive endpoints.
    worst=dict(group='joint',stats='raw',architecture='gru',compression=64,hidden=32,max_epochs=800)
    longer=30*seconds(worst,800)+10*seconds(worst,800,True)
    adaptive=longer;total+=longer+adaptive
    overhead=total*.5 # uncertainty reserve; does not assert a mathematical runtime bound
    final=3600;coordination=5400;now=time.time();estimate=total+overhead+coordination+final
    forecast=dict(status='documented_reservation_estimate_not_runtime_guarantee',generated_unix=now,
        absolute_deadline_unix=budget['absolute_deadline_unix'],pilot_receipt_sha256=digest(CACHE/'pilot-receipt.json'),
        actual_seconds_per_epoch_including_transform_and_checkpoint_overhead=measured,
        actual_max_outer_to_inner_train_case_ratio=max(ratios),reserved_outer_ratio=outerratio,
        candidate_workload=detail,longer_budget_endpoint_seconds=longer,adaptive_endpoint_seconds=adaptive,
        training_cap_estimate_seconds=total,uncertainty_reserve_seconds=overhead,
        coordination_review_seconds=coordination,finalization_postreview_seconds=final,
        estimated_total_seconds=estimate,remaining_seconds=budget['absolute_deadline_unix']-now,
        fits_within_remaining_budget=estimate<=budget['absolute_deadline_unix']-now,
        assumptions=['All fixed neural fits reach configured400epochs; longer/adaptive reach800',
            'Compression64 and hidden32 charged together; all36blocks/all phases',
            'h cost includes larger of input-transfer and learned-projection operation ratio',
            'MLP charged as GRU; smaller geometry not assumed cheaper than geometry pilot',
            'Measured average epoch rate includes preprocessing and checkpoint writes; not measured maximum epoch latency',
            '50percent additional uncertainty allowance, 90min coordination,60min finalization',
            'Actual hard Windows deadline enforces budget; reservation estimate cannot guarantee completion'],
        decision='HOLD_FULL_SERIES' if estimate>budget['absolute_deadline_unix']-now else 'AWAIT_AFFIRMATIVE_ROOT_RESOURCE_GATE')
    save(CACHE/'resource-forecast-v2.json',forecast);return forecast

def resident_resource_forecast():
    """Measured cost sensitivity; endpoint admission is resource-only, not quality selection."""
    cal=read(CACHE/'resident-calibration-receipt.json');budget=read(CACHE/'budget.json');d=snapshot()
    if cal['status']!='completed_only3_awaiting_root_resource_gate' or len(cal['fits'])!=3:
        raise RuntimeError('Complete reviewed three-fit resident calibration required for forecast')
    packet_sha=digest(CACHE/'neutral-pre-review-packet.json')
    if cal['packet_sha256']!=packet_sha:raise RuntimeError('Calibration packet differs from current code packet')
    measured={}
    for r in cal['fits']:
        h=r['diagnostics']['history'];timings=[z['epoch_seconds_including_history_checkpoint_write'] for z in h]
        if not timings or not all(np.isfinite(t) and t>0 for t in timings):raise RuntimeError('Missing valid full epoch cost')
        measured[r['name'].removeprefix('calibration_')]=dict(mean_epoch_seconds=float(np.mean(timings)),
            maximum_epoch_seconds=max(timings),epochs=len(h),preparation_seconds=max(0,r['seconds']-sum(timings)))
    ratios=[]
    for f in d['folds']:
        tr=indices_for(d['rows'],f['train']+f['validation'])
        ratios.extend(len(tr)/len(a) for a,b in inner_splits(d['rows'],tr))
    outerratio=max(1.5,max(ratios));counts_seconds=max(.1,next(r['seconds'] for r in read(CACHE/'pilot-receipt.json')['fits'] if r['name']=='rich_counts'))
    def cost(cfg,epochs,outer=False):
        if cfg['architecture']=='logistic':return counts_seconds*2*(outerratio if outer else 1)
        group='geometry' if cfg['group']=='counts' else cfg['group'];m=measured[group]
        width=(13 if group=='geometry' else 4096 if group=='h' else 4109)
        width*=len(cfg.get('phases',[0,1,2,3]))*(1 if cfg['stats'] in ('mean','variance','m2') else 2)
        reference=(13 if group=='geometry' else 4096 if group=='h' else 4109)*8
        work=(width/reference)*(len(cfg.get('blocks',list(range(36))))/36)*(cfg.get('compression',32)/64)
        # CPU scaling overhead is retained; operation scaling has a conservative floor.
        factor=max(.2,work);rate=m['mean_epoch_seconds']*factor
        return m['preparation_seconds']+epochs*rate*(outerratio if outer else 1)
    empirical_epochs={g:max(80,m['epochs']) for g,m in measured.items()}
    scenarios={};details=[]
    for scenario in ('empirical','160_epoch_sensitivity','all_caps_400_800'):
        total=0;per={}
        for cfg in endpoint_order():
            epochs=cfg['max_epochs'] if scenario=='all_caps_400_800' else 160 if scenario=='160_epoch_sensitivity' else empirical_epochs['geometry' if cfg['group']=='counts' else cfg['group']]
            n=90 if cfg['architecture']=='logistic' else 30
            inner=n*cost(cfg,epochs);outer=10*cost(cfg,epochs,True);reservation=(inner+outer)*1.5
            per[cfg['name']]=reservation;total+=reservation
            if scenario=='empirical':details.append(dict(name=cfg['name'],inner_fits=n,outer_refits=10,resource_epochs=epochs,reservation_seconds=reservation))
        worst=dict(group='joint',stats='raw',architecture='gru',compression=64,hidden=32)
        extra_epochs=800 if scenario=='all_caps_400_800' else 160 if scenario=='160_epoch_sensitivity' else max(160,max(empirical_epochs.values()))
        longer=30*cost(worst,extra_epochs)*1.5
        adaptive=(30*cost(worst,extra_epochs)+10*cost(worst,extra_epochs,True))*1.5
        scenarios[scenario]=dict(fixed_seconds=total,longer_inner_seconds=longer,adaptive_inner_and_refits_seconds=adaptive,
            total_with_coordination_and_final_seconds=total+longer+adaptive+5400+3600,per_endpoint_reservations_seconds=per)
    empirical=scenarios['empirical'];now=time.time();reserve=empirical['longer_inner_seconds']+empirical['adaptive_inner_and_refits_seconds']+5400
    core=sum(empirical['per_endpoint_reservations_seconds'][n] for n in CORE_NAMES)+reserve+3600
    result=dict(status='empirical_reservation_with_cap_sensitivity_not_wall_time_guarantee',generated_unix=now,
        packet_sha256=packet_sha,calibration_receipt_sha256=digest(CACHE/'resident-calibration-receipt.json'),
        original_pilot_receipt_sha256=digest(CACHE/'pilot-receipt.json'),absolute_deadline_unix=budget['absolute_deadline_unix'],
        measured_costs=measured,actual_outer_to_inner_train_ratio=max(ratios),reserved_outer_ratio=outerratio,
        scenarios=scenarios,candidate_workload=details,planned_candidate_names=[c['name'] for c in candidates()],
        core_endpoint_names=list(CORE_NAMES),per_endpoint_reservations_seconds=empirical['per_endpoint_reservations_seconds'],
        longer_diagnostic_reservation_seconds=empirical['longer_inner_seconds'],remaining_adaptation_review_reserve_seconds=reserve,
        adaptive_inner_and_refits_reservation_seconds=empirical['adaptive_inner_and_refits_seconds'],
        core_reservation_seconds=core,core_fits_within_remaining_budget=core<=budget['absolute_deadline_unix']-now,
        full38_fits_within_remaining_budget=empirical['total_with_coordination_and_final_seconds']<=budget['absolute_deadline_unix']-now,
        maximum_total_actual_fits=maximum_fit_ceiling(),fit_caps_fixed400_longer_adaptive800=True,
        longer_and_adaptive_reserved_minimum_epochs=160,
        assumptions=['Empirical calibration stopping epochs only forecast compute cost, not feature/architecture selection',
            'MLP charged as GRU; width/block/compression operation scaling has20percent floor',
            'CPU preparation retained at full measured group cost;50percent timing uncertainty allowance',
            'All38 planned endpoints retained;12 core endpoints prioritized uniformly across all10folds',
            'Any omitted/incomplete endpoint is named; original hard deadline and actual-fit maximum enforce budget'])
    save(CACHE/'resource-forecast-resident.json',result);return result

def remaining_round_reserve(forecast):
    """Reduce compute reservations only on completed work, never on its quality."""
    d=snapshot();reserve=5400
    longer_done=all((CACHE/'folds'/str(f['fold'])/'continuation-inner-result.json').exists() for f in d['folds'])
    if not longer_done:reserve+=forecast['longer_diagnostic_reservation_seconds']
    if not endpoint_complete('fold_local_adaptive_algorithm'):
        adaptive_done=all((CACHE/'folds'/str(f['fold'])/'adaptive-inner-result.json').exists() for f in d['folds'])
        # Keep half for all10 refits until the adaptive endpoint is sealed complete.
        reserve+=forecast['adaptive_inner_and_refits_reservation_seconds']*(.5 if adaptive_done else 1)
    return reserve
def evaluate_candidate(rows,fold,cfg,device,limit,stage='fixed_inner'):
    if cfg['architecture']=='logistic' and 'C' not in cfg:
        records=[evaluate_candidate(rows,fold,dict(cfg,C=c),device,limit,stage+'_baseline_C') for c in (.1,1,10)]
        selected=copy.deepcopy(min(records,key=lambda r:r['pooled_inner_family_metrics']['logloss']))
        selected['baseline_C_search']=records
        return selected
    tr=indices_for(rows,fold['train']+fold['validation']);view=View(rows,cfg);parts=[];diag=[];fits=[]
    for inner,(a,b) in enumerate(inner_splits(rows,tr),1):
        p,h,key=cached_fit(view,a,b,cfg,device,limit,dict(stage=stage,outer_fold=fold['fold'],inner_fold=inner),seed=42+inner)
        parts.extend(dict(case_id=rows[i]['case_id'],family_id=rows[i]['family_id'],label=int(rows[i]['historical_robust']=='True'),probability=float(v),inner_fold=inner) for i,v in zip(b,p))
        diag.append(h);fits.append(key)
    ordered={r['case_id']:r for r in parts};selected=[rows[i] for i in tr];p=[ordered[r['case_id']]['probability'] for r in selected]
    ids,y,pp=family_points(selected,p)
    return dict(config=cfg,pooled_inner_family_metrics=metrics(y,pp),inner_oof=parts,diagnostics=diag,attempt_ids=fits,
                refit_epochs=refit_epoch_count(diag) if cfg['architecture']!='logistic' else 0)
def effective_config(cfg,refit=False):
    """Actual model/optimizer inputs; omit fields that the implementation ignores."""
    if cfg['architecture']=='logistic':
        if cfg['group']!='counts':raise ValueError('Logistic needs count covariates')
        return dict(architecture='logistic',covariates=cfg['covariates'],C=cfg.get('C',1))
    group=cfg['group'];kind=cfg['architecture'];blocks=cfg.get('blocks',list(range(36)))
    if group=='counts':
        width=1;features=dict(group=group,zero_sequence_length=len(blocks) if kind=='gru' else 1)
    else:
        phases=cfg.get('phases',list(range(4)))
        width={'geometry':13,'h':4096,'joint':4109}[group]*len(phases)*(1 if cfg['stats'] in ('mean','variance','m2') else 2)
        features=dict(group=group,statistics=cfg['stats'],phases=phases,blocks=blocks)
    cap=cfg.get('compression',32)
    result=dict(architecture=kind,features=features,covariates=cfg['covariates'],
        projection_width=min(width,cap),learned_projection=width>cap,
        hidden=cfg.get('hidden',16),dropout=cfg.get('dropout',.1),weight_decay=cfg.get('weight_decay',.01))
    if not refit:
        result.update(lr=cfg.get('lr',.001),min_epochs=cfg.get('min_epochs',80),
            max_epochs=cfg.get('max_epochs',400),patience=cfg.get('patience',50))
    # Outer refit has an explicit target and LR replay; diagnostic bounds and
    # initial optimizer LR do not affect its updates. They remain in inner keys.
    return result

def adaptive_preflight(base,cfg,records):
    key=canonical(effective_config(cfg))
    if key==canonical(effective_config(base)):raise ValueError('Adaptive coordinate is an effective no-op')
    if any(key==canonical(effective_config(r['config'])) for r in records):
        raise ValueError('Adaptive candidate duplicates a completed own-fold fit')
    return effective_config(cfg)

def adaptive_keep(new_loss,base_loss):return new_loss<base_loss-1e-4

def round_candidates(fixed,proposed,continuation=None):
    out=list(fixed)
    if continuation is not None:out.append(continuation)
    if proposed['round_decision']=='keep':out.append(proposed)
    return out

def refit_equivalent(wanted,prior):
    return (canonical(effective_config(wanted['config'],refit=True))==canonical(effective_config(prior['config'],refit=True))
        and wanted['refit_epochs']==prior['refit_epochs']
        and canonical(wanted['refit_lr_schedule'])==canonical(prior['refit_lr_schedule']))

def reused_prediction_rows(wanted,prior,predictions,expected,fold,source_name,target_name):
    """Copy frozen inference after selection; never score or use it to select."""
    if not refit_equivalent(wanted,prior):raise ValueError('Frozen refit config/epochs/LR mismatch')
    byid={r['case_id']:r for r in predictions}
    if len(byid)!=len(predictions) or set(byid)!={r['case_id'] for r in expected}:
        raise ValueError('Frozen prediction membership mismatch')
    out=[]
    for row in expected:
        p=byid[row['case_id']]
        if (p['outer_fold']!=fold or p['model']!=source_name or p['family_id']!=row['family_id']
            or p['label']!=int(row['historical_robust']=='True')
            or not np.isfinite(p['probability']) or not 0<=p['probability']<=1 or not p.get('attempt_id')):
            raise ValueError('Frozen prediction identity/value mismatch')
        out.append(dict(p,model=target_name))
    return out

def training_hashes_unchanged(original,current):
    return set(original)==set(current) and all(current[k]==v for k,v in original.items()
        if k.replace('\\','/')!='research/phase_summary_experiment.py')

def fixed_prediction_reuse(rows,fold,wanted,target_name):
    locked=read(CACHE/'sealed-outer'/target_name/'selection-freeze.json')
    if len(locked)!=10 or {x['fold'] for x in locked}!=set(range(1,11)):
        raise ValueError('All10 algorithm choices must freeze before reading old outer inference')
    ownlock=next(x['record'] for x in locked if x['fold']==fold['fold'])
    if not refit_equivalent(wanted,ownlock):raise ValueError('Own algorithm selection freeze differs')
    freeze=read(CACHE/'fixed-endpoint-set-freeze.json');oldhash=freeze['fixed_training_code_hashes'];now=code_hashes()
    if not training_hashes_unchanged(oldhash,now):
        raise RuntimeError('Training/feature implementation changed; fixed inference reuse denied')
    number=fold['fold'];own=CACHE/'folds'/str(number)
    tr=indices_for(rows,fold['train']+fold['validation']);te=indices_for(rows,fold['test'])
    for source in freeze['complete_endpoint_names']:
        prior=read(own/'endpoint-inner'/(source+'.json'))
        matches=refit_equivalent(wanted,prior)
        if source==wanted['config']['name'] and not matches:
            raise ValueError('Existing fixed winner refit changed; cannot silently repeat it')
        if not matches:continue
        folder=CACHE/'sealed-outer'/source;receipt=read(folder/'receipt.json');path=folder/'private-predictions.json'
        if receipt['predictions_sha256']!=digest(path):raise ValueError('Frozen inference bytes changed')
        pred=[r for r in read(path) if r['outer_fold']==number]
        keys={r['attempt_id'] for r in pred}
        if len(keys)!=1:raise ValueError('One source refit per outer fold required')
        fit=read(CACHE/'fits'/next(iter(keys))/'receipt.json');identity=fit['identity']
        if (fit['status']!='completed' or identity['code_hashes']!=oldhash
            or identity['context']!=dict(stage='outer_refit',outer_fold=number) or identity['seed']!=42
            or identity['train_case_ids']!=[rows[i]['case_id'] for i in tr] or identity['validation_case_ids']
            or identity['input_freeze_sha256']!=digest(FREEZE)
            or identity['preparation_receipt_sha256']!=digest(CACHE/'preparation-receipt.json')
            or canonical(effective_config(identity['config'],refit=True))!=canonical(effective_config(prior['config'],refit=True))
            or identity['target_epochs']!=(prior['refit_epochs'] or None)
            or canonical(identity['refit_schedule'])!=canonical(prior['refit_lr_schedule'])):
            raise ValueError('Source refit provenance mismatch; reuse denied')
        copied=reused_prediction_rows(wanted,prior,pred,[rows[i] for i in te],number,source,target_name)
        return copied,dict(source_endpoint=source,source_attempt_id=next(iter(keys)),outer_fold=number,
            source_packet_sha256=freeze['fixed_training_packet_sha256'],identical_probabilities=True)
    return None

def adaptive(number,device):
    require_gate('adaptive');folder=CACHE/'folds'/str(number);roundpath=folder/'neutral-round-packet.json';gate=read(folder/'round-gate.json');cfg=read(folder/'proposed-config.json')
    if (gate.get('approved') is not True or gate.get('critic_verdict')!='APPROVE'
        or gate.get('round_packet_sha256')!=digest(roundpath) or gate.get('config_sha256')!=digest(folder/'proposed-config.json') or not gate.get('fresh_proposer') or not gate.get('different_fresh_critic')):
        raise RuntimeError('Separate fresh proposer and different critic gate required')
    d=snapshot();limit=Limit(read(CACHE/'budget.json')['absolute_deadline_unix'])
    if cfg.get('name')!='adaptive_foldlocal':raise ValueError('Adaptive endpoint name must be common across all folds')
    packet=read(roundpath);bases=[r['config'] for r in packet['records']]
    if 'continuation' in packet:bases.append(packet['continuation']['config'])
    base=next((c for c in bases if c['name']==gate.get('base_config_name')),None)
    if base is None:raise ValueError('Adaptive gate must name one existing fold-local base config')
    changed=[k for k in set(base)|set(cfg) if k!='name' and base.get(k)!=cfg.get(k)]
    allowed=dict(compression=[16,32,64],hidden=[8,16,32],lr=[.0003,.001,.003],weight_decay=[.001,.01,.1],
        architecture=['gru','mlp'],blocks=[list(range(36)),list(range(2,36,3)),list(range(1,36,2))],
        phases=[[0],[1],[2],[0,1],[0,2],[1,2],[0,1,2],[0,1,2,3]])
    if len(changed)!=1 or changed[0] not in allowed or cfg[changed[0]] not in allowed[changed[0]]:
        raise ValueError('Exactly one prespecified coordinate may change in adaptive round')
    actual=adaptive_preflight(base,cfg,packet['records']+([packet['continuation']] if 'continuation' in packet else []))
    save(folder/'adaptive-preflight.json',dict(status='effective_new_candidate',effective_config=actual,
        config_sha256=digest(folder/'proposed-config.json'),round_packet_sha256=digest(roundpath)))
    result=evaluate_candidate(d['rows'],d['folds'][number-1],cfg,device,limit,'adaptive_inner')
    base_record=next(r for r in packet['records']+([packet['continuation']] if 'continuation' in packet else []) if r['config']['name']==base['name'])
    result['round_decision']='keep' if adaptive_keep(result['pooled_inner_family_metrics']['logloss'],base_record['pooled_inner_family_metrics']['logloss']) else 'discard'
    result['round_base_name']=base['name']
    save(folder/'adaptive-inner-result.json',result);return result
def endpoint_complete(name):
    path=CACHE/'sealed-outer'/name/'receipt.json'
    return path.exists() and read(path).get('status')=='complete_all10_outer_folds'
def run_endpoint(cfg,device,limit):
    """All10 inner selections freeze, then all10 refits; outer quality stays sealed."""
    d=snapshot();rows=d['rows'];folder=CACHE/'sealed-outer'/cfg['name'];folder.mkdir(parents=True,exist_ok=True)
    selections=[]
    for fold in d['folds']:
        record=evaluate_candidate(rows,fold,cfg,device,limit)
        record['refit_lr_schedule']=derive_refit_schedule(record['diagnostics'],record['refit_epochs']) if cfg['architecture']!='logistic' else None
        selections.append(dict(fold=fold['fold'],record=record))
        private=CACHE/'folds'/str(fold['fold'])/'endpoint-inner'/ (cfg['name']+'.json')
        save(private,record)
    save(folder/'selection-freeze.json',selections)
    predictions=[]
    for item in selections:
        fold=d['folds'][item['fold']-1];record=item['record'];selected=record['config'];view=View(rows,selected)
        tr=indices_for(rows,fold['train']+fold['validation']);te=indices_for(rows,fold['test'])
        _,diag,key=cached_fit(view,tr,[],selected,device,limit,dict(stage='outer_refit',outer_fold=fold['fold']),
            target_epochs=record['refit_epochs'] or None,refit_schedule=record['refit_lr_schedule'])
        p=predict_checkpoint(view,tr,te,selected,key,device)
        predictions.extend(dict(model=cfg['name'],outer_fold=fold['fold'],case_id=rows[i]['case_id'],family_id=rows[i]['family_id'],
            label=int(rows[i]['historical_robust']=='True'),probability=float(v),attempt_id=key) for i,v in zip(te,p))
        save(folder/'private-predictions.json',predictions)
    assert len(predictions)==426 and len({r['case_id'] for r in predictions})==426
    save(folder/'receipt.json',dict(status='complete_all10_outer_folds',name=cfg['name'],cases=426,families=72,
        predictions_sha256=digest(folder/'private-predictions.json'),selection_freeze_sha256=digest(folder/'selection-freeze.json'),
        quality_access='sealed: not used to schedule/select later models or adaptation',finished_unix=time.time()))
    return cfg['name']
def refresh_round_packets():
    d=snapshot();completed=[c['name'] for c in endpoint_order() if endpoint_complete(c['name'])]
    longer_ready=all((CACHE/'folds'/str(f['fold'])/'continuation-inner-result.json').exists() for f in d['folds'])
    for fold in d['folds']:
        folder=CACHE/'folds'/str(fold['fold'])
        def compact(record):
            out={k:record[k] for k in ('config','pooled_inner_family_metrics','refit_epochs','attempt_ids')}
            out['inner_training_diagnostics']=[]
            for diag in record['diagnostics']:
                h=diag['history'];which=sorted(set(range(0,len(h),10))|({diag['best_epoch']-1,len(h)-1} if h else set()))
                out['inner_training_diagnostics'].append(dict(best_epoch=diag['best_epoch'],epochs=diag['epochs'],
                    stop_reason=diag['stop_reason'],parameters=diag['parameters'],
                    train_plateau=diag.get('train_plateau'),validation_plateau=diag.get('validation_plateau'),overfit=diag.get('overfit'),
                    curve=[{k:h[i][k] for k in ('epoch','train_family_logloss','inner_validation_family_logloss','lr')} for i in which if i>=0]))
            return out
        records=[compact(read(folder/'endpoint-inner'/(n+'.json'))) for n in completed]
        packet=dict(outer_fold=fold['fold'],outer_heldout_access='none',outer_predictions_access='sealed',
            input_freeze_sha256=digest(FREEZE),code_hashes=code_hashes(),train_families=sorted(fold['train']+fold['validation']),
            records=records,completed_uniform_endpoint_names=completed,
            allowed_moves=read(CACHE/'neutral-pre-review-packet.json')['protocol']['adaptive'])
        if (CACHE/'fixed-endpoint-set-freeze.json').exists():
            original=read(CACHE/'fixed-endpoint-set-freeze.json')
            packet['fixed_training_code_hashes']=original['fixed_training_code_hashes']
            packet['fixed_training_packet_sha256']=original['fixed_training_packet_sha256']
        if longer_ready:packet['continuation']=compact(read(folder/'continuation-inner-result.json'))
        packet['longer_diagnostic_status']='complete_uniform_all10' if longer_ready else 'omitted_or_incomplete_uniformly_ignored'
        save(folder/'neutral-round-packet.json',packet)
    return completed
def longer_diagnostics(device):
    require_gate('longer');d=snapshot();limit=Limit(read(CACHE/'budget.json')['absolute_deadline_unix'])
    if not all(endpoint_complete(n) for n in CORE_NAMES):raise RuntimeError('All core12 endpoints must complete before longer diagnostics')
    if (CACHE/'selection-freeze.json').exists():raise RuntimeError('Selection already closed')
    forecast=read(CACHE/'resource-forecast-resident.json')
    if limit.remaining()<forecast['longer_diagnostic_reservation_seconds']+5400+3600:
        return dict(status='explicitly_omitted_longer_diagnostics_for_budget',original_budget=read(CACHE/'budget.json'))
    completed=[]
    try:
        for fold in d['folds']:
            folder=CACHE/'folds'/str(fold['fold']);raw=[read(folder/'endpoint-inner'/(n+'.json')) for n in ('raw_geometry_gru','raw_h_gru','raw_joint_gru')]
            winner=min(raw,key=lambda r:r['pooled_inner_family_metrics']['logloss'])
            cfg=dict(winner['config'],name='continued_all_fields',min_epochs=160,max_epochs=800)
            result=evaluate_candidate(d['rows'],fold,cfg,device,limit,'inner_longer_diagnostic')
            save(folder/'continuation-inner-result.json',result);completed.append(fold['fold'])
    except TimeoutError:pass
    refresh_round_packets()
    result=dict(status='complete_all10' if len(completed)==10 else 'incomplete_uniformly_ignored',completed_folds=completed,
        original_budget=read(CACHE/'budget.json'))
    save(CACHE/'longer-diagnostic-progress.json',result);return result
def study(device):
    require_gate('study');limit=Limit(read(CACHE/'budget.json')['absolute_deadline_unix'])
    if (CACHE/'selection-freeze.json').exists():raise RuntimeError('Final selection is closed; no later science may use revealed outer quality')
    gate=read(CACHE/'root-resource-gate.json');phase=gate.get('approved_endpoint_phase')
    if phase not in ('core','remaining'):raise RuntimeError('Root must explicitly approve core or remaining endpoint phase')
    planned=[c for c in endpoint_order() if (c['name'] in CORE_NAMES)==(phase=='core')]
    if phase=='remaining' and not all(endpoint_complete(n) for n in CORE_NAMES):raise RuntimeError('Core endpoints must complete first')
    receipts=[];stop='completed_approved_endpoint_phase'
    for cfg in planned:
        if endpoint_complete(cfg['name']):continue
        limit.check(reserve=3600)
        forecast=read(CACHE/'resource-forecast-resident.json')
        next_reservation=forecast['per_endpoint_reservations_seconds'][cfg['name']]
        # Resource-only admission; no outer quality is read. All10 folds remain.
        if limit.remaining()<next_reservation+remaining_round_reserve(forecast)+3600:
            stop='budget_admission_stopped_before_next_endpoint';break
        try:run_endpoint(cfg,device,limit)
        except TimeoutError:
            stop='cooperative_budget_stop_with_incomplete_endpoint_'+cfg['name'];break
        receipts.append(dict(endpoint=cfg['name'],completed_unix=time.time()))
        save(CACHE/'endpoint-progress.json',dict(status='running',phase=phase,completed_endpoint_names=refresh_round_packets(),
            planned_endpoint_names=[c['name'] for c in endpoint_order()],quality_access='sealed',events=receipts))
        print('completed endpoint all10 folds',cfg['name'],flush=True)
    complete=refresh_round_packets()
    result=dict(status=stop,phase=phase,completed_endpoint_names=complete,
        omitted_planned_endpoint_names=[c['name'] for c in endpoint_order() if c['name'] not in complete],
        original_budget=read(CACHE/'budget.json'),quality_access='sealed_until_selection_closed')
    save(CACHE/'endpoint-progress.json',result);return result
def run_adaptive_endpoint(device,limit):
    d=snapshot();rows=d['rows'];name='fold_local_adaptive_algorithm';folder=CACHE/'sealed-outer'/name;folder.mkdir(parents=True,exist_ok=True)
    completed=[c['name'] for c in endpoint_order() if endpoint_complete(c['name'])];locked=[]
    longer_ready=all((CACHE/'folds'/str(f['fold'])/'continuation-inner-result.json').exists() for f in d['folds'])
    for fold in d['folds']:
        own=CACHE/'folds'/str(fold['fold']);fixed=[read(own/'endpoint-inner'/(n+'.json')) for n in completed]
        records=round_candidates(fixed,read(own/'adaptive-inner-result.json'),
            read(own/'continuation-inner-result.json') if longer_ready else None)
        winner=min(records,key=lambda r:r['pooled_inner_family_metrics']['logloss'])
        winner['refit_lr_schedule']=derive_refit_schedule(winner['diagnostics'],winner['refit_epochs']) if winner['refit_epochs'] else None
        locked.append(dict(fold=fold['fold'],record=winner))
    save(folder/'selection-freeze.json',locked);predictions=[];reuse=[]
    for item in locked:
        fold=d['folds'][item['fold']-1];record=item['record'];cfg=record['config'];view=View(rows,cfg)
        tr=indices_for(rows,fold['train']+fold['validation']);te=indices_for(rows,fold['test'])
        old=fixed_prediction_reuse(rows,fold,record,name)
        if old is not None:
            copied,proof=old;predictions.extend(copied);reuse.append(proof);continue
        _,diag,key=cached_fit(view,tr,[],cfg,device,limit,dict(stage='outer_refit',outer_fold=fold['fold']),
            target_epochs=record['refit_epochs'] or None,refit_schedule=record['refit_lr_schedule'])
        p=predict_checkpoint(view,tr,te,cfg,key,device)
        predictions.extend(dict(model=name,outer_fold=fold['fold'],case_id=rows[i]['case_id'],family_id=rows[i]['family_id'],
            label=int(rows[i]['historical_robust']=='True'),probability=float(v),attempt_id=key) for i,v in zip(te,p))
    assert len(predictions)==426
    save(folder/'private-predictions.json',predictions)
    save(folder/'receipt.json',dict(status='complete_all10_outer_folds',name=name,cases=426,families=72,
        predictions_sha256=digest(folder/'private-predictions.json'),selection_freeze_sha256=digest(folder/'selection-freeze.json'),
        reused_fixed_refits=reuse))
    return name
def finalize(device):
    require_gate('finalize');d=snapshot();rows=d['rows'];limit=Limit(read(CACHE/'budget.json')['absolute_deadline_unix'])
    complete=refresh_round_packets()
    if not complete:raise RuntimeError('No complete all10 endpoint to aggregate')
    adaptive_ready=all((CACHE/'folds'/str(f['fold'])/'adaptive-inner-result.json').exists() for f in d['folds'])
    if adaptive_ready and not endpoint_complete('fold_local_adaptive_algorithm'):
        run_adaptive_endpoint(device,limit)
    if endpoint_complete('fold_local_adaptive_algorithm'):complete.append('fold_local_adaptive_algorithm')
    # No more scientific fits are permitted after this marker or metric reveal.
    save(CACHE/'selection-freeze.json',dict(closed_all_parameter_choices=True,complete_endpoint_names=complete,
        omitted_planned_endpoint_names=[c['name'] for c in endpoint_order() if c['name'] not in complete],
        adaptive_completed=adaptive_ready,closed_unix=time.time()))
    allpred=[]
    for name in complete:
        folder=CACHE/'sealed-outer'/name;receipt=read(folder/'receipt.json')
        if receipt['predictions_sha256']!=digest(folder/'private-predictions.json'):raise ValueError('Sealed endpoint predictions changed')
        allpred.extend(read(folder/'private-predictions.json'))
    save(CACHE/'outer-oof.json',allpred)
    result=dict(status='actual_results_awaiting_independent_postreview',cases=426,families=72,input_freeze_sha256=digest(FREEZE),
        code_hashes=code_hashes(),budget=read(CACHE/'budget.json'),models={},
        complete_endpoint_names=complete,omitted_planned_endpoint_names=[c['name'] for c in endpoint_order() if c['name'] not in complete],
        adaptive_completed=adaptive_ready)
    names=sorted({r['model'] for r in allpred})
    family_predictions={}
    for name in names:
        pred=[r for r in allpred if r['model']==name]
        if len(pred)!=426:continue # Adaptive config names may differ; algorithm pooled below.
        selected=[next(x for x in rows if x['case_id']==r['case_id']) for r in pred];ids,y,p=family_points(selected,[r['probability'] for r in pred])
        family_predictions[name]=(ids,y,p)
        row_y=np.array([r['label'] for r in pred]);row_p=np.array([r['probability'] for r in pred])
        folds=[]
        for fi in range(1,11):
            rr=[r for r in pred if r['outer_fold']==fi];ss=[next(x for x in rows if x['case_id']==r['case_id']) for r in rr]
            ii,yy,pp=family_points(ss,[r['probability'] for r in rr]);folds.append(dict(fold=fi,families=len(ii),metrics=metrics(yy,pp)))
        result['models'][name]=dict(pooled_family=metrics(y,p),pooled_row=metrics(row_y,row_p),folds=folds,
            mean_fold={m:float(np.mean([f['metrics'][m] for f in folds])) for m in folds[0]['metrics']},cases=len(pred),families=len(ids))
    paired=[]
    for name,(ids,y,p) in family_predictions.items():
        for baseline in ('old_length','rich_counts','rich_counts_mlp'):
            if name==baseline or baseline not in family_predictions:continue
            bi,by,bp=family_predictions[baseline]
            assert ids==bi and np.array_equal(y,by)
            # Resampling fixed family OOF does not cover repeated-CV/model-fit uncertainty.
            rng=np.random.default_rng(104004);idx0=np.flatnonzero(y==0);idx1=np.flatnonzero(y==1)
            ii0=rng.choice(idx0,(2000,len(idx0)));ii1=rng.choice(idx1,(2000,len(idx1)));ii=np.concatenate((ii0,ii1),1)
            def pointloss(prob):
                z=np.clip(prob,1e-15,1-1e-15);return -(y*np.log(z)+(1-y)*np.log1p(-z))
            def boot_auc(prob):
                gap=prob[ii1][:,:,None]-prob[ii0][:,None,:]
                return ((gap>0)+.5*(gap==0)).mean((1,2))
            delta=np.stack(((pointloss(bp)[ii]-pointloss(p)[ii]).mean(1),boot_auc(p)-boot_auc(bp)),1)
            paired.append(dict(model=name,baseline=baseline,families=72,
                delta_logloss_improvement=family_logloss(y,bp)-family_logloss(y,p),
                delta_AUROC=metrics(y,p)['AUROC']-metrics(y,bp)['AUROC'],
                logloss_CI95=np.quantile(np.array(delta)[:,0],[.025,.975]).tolist(),
                AUROC_CI95=np.quantile(np.array(delta)[:,1],[.025,.975]).tolist(),
                uncertainty='Pointwise class-stratified paired bootstrap of fixed family OOF; no refit uncertainty or multiplicity correction'))
    result['paired_comparisons']=paired
    save(STUDY/'result.json',result)
    save(CACHE/'neutral-post-review-packet.json',dict(result=result,selection_freeze_sha256=digest(CACHE/'selection-freeze.json'),
        private_oof_path=str(CACHE/'outer-oof.json'),private_oof_sha256=digest(CACHE/'outer-oof.json'),
        fit_directory=str(CACHE/'fits'),preparation_receipt_sha256=digest(CACHE/'preparation-receipt.json')))
    return result
def family_logloss(y,p):
    from sklearn.metrics import log_loss
    return float(log_loss(y,p,labels=[0,1]))
def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','packet','pilot','calibration','forecast','study','longer','adaptive','finalize','supervise'))
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda');p.add_argument('--fold',type=int);p.add_argument('--child-stage')
    a=p.parse_args()
    if a.stage=='prepare':prepare();make_packet()
    elif a.stage=='packet':make_packet()
    elif a.stage=='pilot':pilot(a.device)
    elif a.stage=='calibration':calibration(a.device)
    elif a.stage=='forecast':resident_resource_forecast()
    elif a.stage=='study':study(a.device)
    elif a.stage=='longer':longer_diagnostics(a.device)
    elif a.stage=='adaptive':adaptive(a.fold,a.device)
    elif a.stage=='finalize':finalize(a.device)
    else:
        command=[a.child_stage,'--device',a.device]
        if a.fold:command+=['--fold',str(a.fold)]
        supervised(command,a.child_stage)
if __name__=='__main__':main()
