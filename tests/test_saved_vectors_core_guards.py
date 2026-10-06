"""Isolated CPU admission/scope/clock tests. Never fit, predict or access CUDA."""
import copy,json,shutil,sys,tempfile,time,subprocess
from pathlib import Path
from unittest.mock import patch
from research import saved_vectors_support as io
from research import saved_vectors_experiment as ex

REAL=io.CACHE

def rejected(call):
    try:call()
    except (RuntimeError,FileNotFoundError,FileExistsError,TimeoutError,ValueError):return
    raise AssertionError('Invalid authority/resource action was accepted')

def fixture(folder):
    series=folder/io.NEW_SERIES_ID;series.mkdir(parents=True)
    original=io.read(REAL/io.NEW_SERIES_ID/'core-repair-history/neutral-pre-review-packet.json')
    packet=copy.deepcopy(original);packet['code_hashes']=io.code_hashes()
    io.save(folder/'preparation-receipt.json',dict(array_sha256={}))
    io.save(folder/'prior-checkpoint-audit.json',dict(prior_arrays_sha256={}))
    packet['preparation_receipt_sha256']=io.digest(folder/'preparation-receipt.json');packet['prior_checkpoint_audit_sha256']=io.digest(folder/'prior-checkpoint-audit.json')
    io.save(folder/'neutral-pre-review-packet.json',packet)
    shutil.copy2(REAL/io.NEW_SERIES_ID/'core8-resource-proposal.json',series/'core8-resource-proposal.json')
    shutil.copy2(REAL/io.NEW_SERIES_ID/'pilot-receipt.json',series/'pilot-receipt.json')
    shutil.copy2(REAL/io.NEW_SERIES_ID/'resource-forecast.json',series/'resource-forecast.json')
    budget=dict(started_unix=time.time(),absolute_deadline_unix=time.time()+43200,budget_seconds=43200)
    io.save(series/'budget.json',budget)
    run=dict(approved=True,allowed_stages=['study','finalize'],maximum_actual_fits=323,packet_sha256=io.digest(folder/'neutral-pre-review-packet.json'),fresh_sol_review='CPU-only',remarks_delivered_to_user=True)
    io.save(folder/'root-run-gate.json',run)
    gate=dict(approved=True,packet_sha256=run['packet_sha256'],pilot_receipt_sha256=io.digest(series/'pilot-receipt.json'),forecast_sha256=io.digest(series/'resource-forecast.json'),new_series_id=io.NEW_SERIES_ID,
        budget_sha256=io.digest(series/'budget.json'),absolute_deadline_unix=budget['absolute_deadline_unix'],core_proposal_sha256=io.CORE_PROPOSAL_SHA,candidate_names=io.CORE_NAMES,
        candidate_configs=[next(c for c in packet['candidates'] if c['name']==n) for n in io.CORE_NAMES],adaptive_authorized=False,scope='fixed_core8_best_effort_completed_endpoint_prefix',maximum_actual_fits=323,cost_policy=io.core_cost_policy())
    io.save(folder/'root-resource-gate.json',gate)
    for record in io.read(series/'pilot-receipt.json')['records']:
        dest=folder/'fits'/record['attempt_id'];dest.mkdir(parents=True)
        shutil.copy2(REAL/'fits'/record['attempt_id']/'receipt.json',dest/'receipt.json')
    return packet,run,gate,budget

def toy_fit(folder,cfg,outer=1,inner=1,status='completed',seconds=1,epochs=80,best=9,key='toy'):
    identity=dict(config=cfg,context=dict(stage='study',outer_fold=outer,inner_fold=inner),code_hashes=io.code_hashes(),train_case_ids=list(range(249)))
    receipt=dict(identity=identity,status=status,seconds=seconds*epochs,diagnostics=dict(history=[dict(epoch_seconds_including_io=seconds) for _ in range(epochs)],best_epoch=best))
    io.save(folder/'fits'/key/'receipt.json',receipt);return receipt

def integrated_owned_timeout(folder,existing_terminal=False):
    """Actual suspended CPU Job timeout, production parent terminal and finalizer."""
    import numpy as np,psutil
    packet,run_gate,gate,budget=fixture(folder);series=folder/io.NEW_SERIES_ID
    cfg=gate['candidate_configs'][1];toy_fit(folder,cfg,status='started',key='owned-interrupted')
    checkpoint=folder/'fits/owned-interrupted/checkpoint.pt';checkpoint.write_bytes(b'Synthetic CPU checkpoint sentinel, not model weights')
    checkpoint_bytes=checkpoint.read_bytes();legacy=folder/'core-terminal.json';legacy.write_text('historical terminal sentinel')
    data=io.snapshot();family_fold={family:f['fold'] for f in data['folds'] for family in f['test']}
    predictions=[dict(case_id=r['case_id'],family_id=r['family_id'],label=int(r['historical_robust']=='True'),outer_fold=family_fold[r['family_id']],probability=.5) for r in data['rows']]
    # Fabricated test predictions only; all metric calculators are stubbed below.
    io.save(folder/'sealed-outer'/io.CORE_NAMES[0]/'private-predictions.json',predictions)
    io.save(folder/'sealed-outer'/io.CORE_NAMES[0]/'receipt.json',dict(status='complete_all10'))
    for name in ('raw_h_mlp','old_length','rich_counts'):io.save(folder/'CPU-prior/sealed-outer'/name/'private-predictions.json',predictions)
    deadline=time.time()+2;budget['absolute_deadline_unix']=deadline+3600
    io.save(series/'budget.json',budget);gate['budget_sha256']=io.digest(series/'budget.json');gate['absolute_deadline_unix']=budget['absolute_deadline_unix'];io.save(folder/'root-resource-gate.json',gate)
    real_popen=subprocess.Popen;real_wait=io.wait_owned_stage;existing_bytes=None
    def dummy(command,**kwargs):return real_popen([sys.executable,'-c','import time;time.sleep(20)'],**kwargs)
    def waited(proc,hard_deadline,job):
        nonlocal existing_bytes
        receipt=real_wait(proc,hard_deadline,job)
        if existing_terminal:
            value=dict(status='stopped_resource_admission_completed_prefix_only',completed_endpoint_prefix=io.CORE_NAMES[:1],incomplete_endpoint=cfg['name'],complete_endpoint_metrics_only=True,synthetic_cooperative_terminal=True)
            io.reserve_file(series/'core-terminal.json',value);existing_bytes=(series/'core-terminal.json').read_bytes()
        return receipt
    with patch.object(io,'CACHE',folder),patch.object(io,'anchor_budget',return_value=budget),patch.object(subprocess,'Popen',dummy),patch.object(io,'wait_owned_stage',waited):
        receipt=io.supervised(['study','--device','cpu'],'study')
        assert receipt['status']=='hard_timeout' and receipt['owned_job_cleanup_complete'] and receipt['owned_job_active_after_kill']==0
        assert not psutil.pid_exists(receipt['child_pid'])
        terminal=io.read(series/'core-terminal.json');assert terminal['completed_endpoint_prefix']==io.CORE_NAMES[:1] and terminal['incomplete_endpoint']==cfg['name'] and terminal['complete_endpoint_metrics_only']
        assert checkpoint.read_bytes()==checkpoint_bytes and legacy.read_text()=='historical terminal sentinel'
        assert io.read(folder/'fits/owned-interrupted/receipt.json')['status']=='interrupted_external_stage_deadline'
        if existing_terminal:assert (series/'core-terminal.json').read_bytes()==existing_bytes
        else:assert terminal['status']=='stopped_external_stage_deadline_completed_prefix_only'
        (folder/'STOP').write_text('CPU timeout hold')
        ids=sorted(data['family_labels']);y=np.array([data['family_labels'][i] for i in ids]);p=np.full(len(y),.5)
        with patch.object(ex,'CACHE',folder),patch.object(ex,'PRIOR',folder/'CPU-prior'),patch.object(ex,'STUDY',folder/'CPU-results'),patch.object(ex,'anchor_budget',return_value=budget),patch.object(ex,'snapshot',return_value=data),patch.object(ex,'aggregation',return_value=(dict(synthetic_CPU_metric_stub=True),ids,y,p)),patch.object(ex,'pooled_ci',return_value=dict(synthetic_CPU_metric_stub=True)),patch.object(ex,'metric_arrays',return_value={}),patch.object(ex,'metrics',return_value={}),patch.object(ex,'fit') as fit,patch.object(ex,'predict') as predict:
            finalized=ex.close_and_summarize();fit.assert_not_called();predict.assert_not_called()
        assert finalized['core_terminal']==terminal and cfg['name'] not in finalized['models'] and io.CORE_NAMES[0] in finalized['models']
        assert (folder/'STOP').exists() and (folder/'CPU-results/result.json').exists()
    return dict(status='passed',owned_timeout_receipt=receipt,parent_terminal=terminal,existing_terminal_bytes_preserved=existing_terminal,legacy_terminal_bytes_preserved=True,partial_checkpoint_bytes_preserved=True,
        CPU_finalization_stub_receipt_written=True,finalized_names=list(finalized['models']),metrics_stubbed=True,scientific_fits=0,real_GPU_operations=0)

def run():
    checks=[];forecasts={};integration=[]
    with tempfile.TemporaryDirectory() as temp:
        folder=Path(temp)/'scope';packet,run_gate,gate,budget=fixture(folder)
        cfg=gate['candidate_configs'][0]
        with patch.object(io,'CACHE',folder),patch.object(io,'anchor_budget',return_value=budget):
            assert io.require_gate('study')==packet;assert io.require_core_scope(cfg,dict(stage='study',outer_fold=1,inner_fold=1))==gate['candidate_configs']
            checks.append('positive_exact_core_scope_unchanged_configs_order323_three_pilots')
            for key,bad in [('candidate_names',list(reversed(io.CORE_NAMES))),('candidate_configs',[dict(cfg,max_epochs=800)]),('adaptive_authorized',True),('maximum_actual_fits',363),('core_proposal_sha256','wrong'),('scope','generic'),('cost_policy',{})]:
                mutated=copy.deepcopy(gate);mutated[key]=bad;io.save(folder/'root-resource-gate.json',mutated);rejected(lambda:io.require_gate('study'))
            io.save(folder/'root-resource-gate.json',gate)
            rejected(lambda:io.require_core_scope(dict(cfg,max_epochs=800)))
            for context in (dict(stage='adaptive',outer_fold=1,inner_fold=1),dict(stage='adaptive_outer_refit',outer_fold=1),dict(stage='study',outer_fold=11,inner_fold=1),dict(stage='study',outer_fold=1,inner_fold=4)):
                rejected(lambda:io.require_fit(context,cfg))
            for dispatch in ('adaptive','adaptive-outer','round-packets'):
                rejected(lambda:io.require_core_scope(dispatch=dispatch))
                with patch.object(sys,'argv',['experiment',dispatch]):rejected(ex.main)
            with patch.object(sys,'argv',['experiment','supervise','--child-stage','adaptive-outer']):rejected(ex.main)
            with patch.object(io,'require_study_child',return_value={}),patch.object(io,'admit_core_work',return_value={}) as admission:
                io.require_fit(dict(stage='study',outer_fold=1,inner_fold=1),cfg);assert admission.call_count==1
            checks.append('resource_missing_mutation_order_cfg800_adaptive_inner_outer_CLI_and_valid_fit_guard')
            proposal=folder/io.NEW_SERIES_ID/'core8-resource-proposal.json';before=proposal.read_bytes();proposal.write_bytes(before+b' ')
            rejected(lambda:io.require_core_scope());proposal.write_bytes(before)
            mutated=copy.deepcopy(run_gate);mutated['maximum_actual_fits']=363;io.save(folder/'root-run-gate.json',mutated);rejected(lambda:io.require_core_scope());io.save(folder/'root-run-gate.json',run_gate)
            launch=folder/io.NEW_SERIES_ID/'core-launch.json';io.save(launch,dict(resource_gate_sha256=io.digest(folder/'root-resource-gate.json'),run_gate_sha256=io.digest(folder/'root-run-gate.json'),packet_sha256=io.digest(folder/'neutral-pre-review-packet.json'),core_proposal_sha256=io.CORE_PROPOSAL_SHA))
            io.require_core_scope();mutated=copy.deepcopy(gate);mutated['extra']='replacement';io.save(folder/'root-resource-gate.json',mutated);rejected(lambda:io.require_core_scope());io.save(folder/'root-resource-gate.json',gate);launch.unlink()
            for j in range(320):
                c=gate['candidate_configs'][j//40];outer=(j%40)//4+1;inner=j%4+1
                r=toy_fit(folder,c,outer,inner if inner<4 else None,key='ceiling-'+str(j))
                if inner==4:r['identity']['context']['stage']='outer_refit';io.save(folder/'fits'/('ceiling-'+str(j))/'receipt.json',r)
            io.require_core_scope();rejected(lambda:io.require_fit(dict(stage='study',outer_fold=1,inner_fold=1),cfg))
            toy_fit(folder,cfg,key='overflow');rejected(lambda:io.require_core_scope())
            for p in (folder/'fits').iterdir():
                if p.name.startswith('ceiling') or p.name=='overflow':shutil.rmtree(p)
            toy_fit(folder,cfg,key='duplicate1');toy_fit(folder,cfg,key='duplicate2');rejected(lambda:io.require_core_scope())
            shutil.rmtree(folder/'fits/duplicate1');shutil.rmtree(folder/'fits/duplicate2')
            checks.append('proposal_bytes_gate_replacement_fit_ceiling_including3pilot_duplicate_replay_denied')

        folder=Path(temp)/'admission';packet,run_gate,gate,budget=fixture(folder);cfg=gate['candidate_configs'][0]
        with patch.object(io,'CACHE',folder),patch.object(io,'anchor_budget',return_value=budget):
            now=time.time();original_deadline=budget['absolute_deadline_unix'];base=io.core_cost_forecast(cfg['name'],now);assert base['admit_current_endpoint'] and not base['outer_quality_read']
            assert base['tasks'][cfg['name']]['remaining_fits']==40 and base['final_reserve_seconds']==3600
            forecasts['initial']=base
            with patch.object(io.time,'time',return_value=now):
                io.admit_core_work(cfg['name']);io.admit_core_work(cfg['name'],dict(stage='study',outer_fold=1,inner_fold=1))
                rejected(lambda:io.admit_core_work(io.CORE_NAMES[1]))
                budget['absolute_deadline_unix']=now+3600+base['current_endpoint_estimated_completion_seconds']-.1
                rejected(lambda:io.admit_core_work(cfg['name']))
                last=json.loads((folder/io.NEW_SERIES_ID/'core-admission-ledger.jsonl').read_text().splitlines()[-1]);assert last['admit_current_endpoint'] is False
                budget['absolute_deadline_unix']=original_deadline
                toy_fit(folder,cfg,seconds=40,epochs=400,best=200,key='slow')
                slow=io.core_cost_forecast(cfg['name'],now);assert not slow['admit_current_endpoint'] and slow['tasks'][cfg['name']]['inner_tail_estimate_epochs']==400
                assert slow['tasks'][cfg['name']]['remaining_fits']==39 and slow['live_normalized_epoch_p90_seconds']['both']==40
                rejected(lambda:io.admit_core_work(cfg['name'],dict(stage='study',outer_fold=1,inner_fold=2)));forecasts['updated_slow_tail']=slow
                shutil.rmtree(folder/'fits/slow')
                io.save(folder/'folds/1'/(cfg['name']+'.json'),dict(refit_epochs=9))
                exact=io.core_cost_forecast(cfg['name'],now);assert exact['tasks'][cfg['name']]['counts']['known_exact_refit_epochs']==[9]
                toy_fit(folder,cfg,status='started',key='interrupted');partial=folder/'fits/interrupted/receipt.json';partial_bytes=partial.read_bytes()
                rejected(lambda:io.admit_core_work(cfg['name']));assert partial.read_bytes()==partial_bytes
                terminal=io.record_core_terminal('stopped_resource_admission_completed_prefix_only',cfg['name'],'incomplete consumed fit')
                assert terminal['completed_endpoint_prefix']==[] and terminal['incomplete_endpoint']==cfg['name'] and terminal['complete_endpoint_metrics_only']
                rejected(lambda:io.require_core_scope());io.require_core_scope(finalizing=True)
                (folder/'STOP').write_text('hold')
                rejected(lambda:io.require_gate('study'));io.require_gate('finalize')
                io.Limit(now+10,reserve_seconds=0,check_stop=False).check();rejected(lambda:io.Limit(now-1,reserve_seconds=0,check_stop=False).check())
            checks.append('endpoint_and_before_fit_ledgers_low_time_live400epoch_long_tail_exact_refit_partial_preservation_terminal_no_replay_finalization_STOP_deadline')

        folder=Path(temp)/'prefix';packet,run_gate,gate,budget=fixture(folder)
        with patch.object(io,'CACHE',folder),patch.object(io,'anchor_budget',return_value=budget):
            io.save(folder/'sealed-outer'/io.CORE_NAMES[1]/'receipt.json',dict(status='complete_all10'));rejected(lambda:io.require_core_scope())
            shutil.rmtree(folder/'sealed-outer')
            io.save(folder/'sealed-outer'/io.CORE_NAMES[0]/'receipt.json',dict(status='partial'));rejected(lambda:io.require_core_scope())
            io.save(folder/'sealed-outer'/io.CORE_NAMES[0]/'receipt.json',dict(status='complete_all10'));io.require_core_scope()
            assert io.core_cost_forecast(io.CORE_NAMES[1])['completed_endpoint_prefix']==io.CORE_NAMES[:1]
            checks.append('all10_only_complete_fixed_endpoint_prefix_order')

        folder=Path(temp)/'graceful';packet,run_gate,gate,budget=fixture(folder);cfg=gate['candidate_configs'][0]
        with patch.object(io,'CACHE',folder),patch.object(ex,'CACHE',folder),patch.object(ex,'anchor_budget',return_value=budget),patch.object(ex,'require_gate',return_value=packet),patch.object(ex,'require_study_child',return_value={}):
            toy_fit(folder,cfg,status='started',key='retained');raw=(folder/'fits/retained/receipt.json').read_bytes()
            with patch.object(ex,'admit_core_work',side_effect=io.CoreResourceStop('updated runtime insufficient')),patch.object(ex,'endpoint') as endpoint:
                result=ex.study('cpu');endpoint.assert_not_called()
            assert result['incomplete_endpoint']==cfg['name'] and result['completed_endpoint_prefix']==[] and (folder/'STOP').exists()
            assert (folder/'fits/retained/receipt.json').read_bytes()==raw and not (folder/'sealed-outer').exists()
            checks.append('study_graceful_resource_stop_no_fit_no_partial_OOF_no_checkpoint_deletion')

        folder=Path(temp)/'rebind';folder.mkdir();series=folder/io.NEW_SERIES_ID;series.mkdir()
        for name in ('budget.json','pilot-launch.json','pilot-receipt.json'):
            shutil.copy2(REAL/name,folder/name)
        io.save(folder/'neutral-pre-review-packet.json',dict(original=True));original_sha=io.digest(folder/'neutral-pre-review-packet.json')
        io.save(folder/'new-budget-proposal.json',dict(approval=True,proposed_new_series=dict(total_wall_seconds=43200,maximum_actual_fits=363)))
        gate=dict(approved=True,packet_sha256=original_sha,new_budget_user_approved=True,new_series_id=io.NEW_SERIES_ID,approved_new_budget_seconds=43200,budget_proposal_sha256=io.digest(folder/'new-budget-proposal.json'),root_technical_acceptance=True,fresh_sol_review='CPU',remarks_delivered_to_user=True,maximum_actual_fits=323)
        io.save(folder/'root-run-gate.json',gate)
        with patch.object(io,'CACHE',folder):
            budget=dict(series_id=io.NEW_SERIES_ID,started_unix=1.,absolute_deadline_unix=43201.,budget_seconds=43200,final_reserve_seconds=3600,maximum_actual_fits=363,automatic_extension=False,automatic_retry=False,authority=io.budget_authority())
            io.save(series/'budget.json',budget);raw=(series/'budget.json').read_bytes();budget_sha=io.digest(series/'budget.json')
            io.save(folder/'neutral-pre-review-packet.json',dict(new_technical_packet=True));gate['packet_sha256']=io.digest(folder/'neutral-pre-review-packet.json');io.save(folder/'root-run-gate.json',gate)
            lineage=dict(anchored_packet_sha256=original_sha,consumed_budget_sha256=budget_sha,core_proposal_sha256=io.CORE_PROPOSAL_SHA,new_code_hashes=io.code_hashes(),unchanged_scientific_method=True)
            io.save(series/'core-technical-lineage.json',lineage)
            rebind=dict(approved=True,packet_sha256=gate['packet_sha256'],lineage_sha256=io.digest(series/'core-technical-lineage.json'),consumed_budget_sha256=budget_sha,anchored_packet_sha256=original_sha,root_technical_acceptance=True,fresh_exact_code_PRE=True,remarks_delivered_to_user=True)
            with patch.object(io,'ANCHORED_PACKET_SHA',original_sha),patch.object(io,'CONSUMED_BUDGET_SHA',budget_sha):
                rejected(io.anchor_budget);io.save(folder/'root-technical-rebind-gate.json',rebind);assert io.anchor_budget()==budget and (series/'budget.json').read_bytes()==raw
                for key in rebind:
                    changed=copy.deepcopy(rebind);changed[key]=False if isinstance(changed[key],bool) else 'changed';io.save(folder/'root-technical-rebind-gate.json',changed);rejected(io.anchor_budget)
                io.save(folder/'root-technical-rebind-gate.json',rebind)
                lp=series/'core-technical-lineage.json';before=lp.read_bytes();lp.write_bytes(before+b' ');rejected(io.anchor_budget);lp.write_bytes(before)
                changed=copy.deepcopy(budget);changed['started_unix']+=3600;changed['absolute_deadline_unix']+=3600;io.save(series/'budget.json',changed);rejected(io.anchor_budget);(series/'budget.json').write_bytes(raw)
                assert io.anchor_budget()==budget and (series/'budget.json').read_bytes()==raw
                (series/'core-timeout-parent-delta.diff').write_text('CPU synthetic reviewed-base technical delta')
                io.save(series/'core-guard-tests.json',dict(status='synthetic_CPU_pass',scientific_fits=0))
                lineage['post_review_technical_delta']=dict(previous_packet_sha256=original_sha,parent_timeout_delta_sha256=io.digest(series/'core-timeout-parent-delta.diff'),integrated_actual_CPU_timeout_terminal_finalization_tests_sha256=io.digest(series/'core-guard-tests.json'))
                io.save(series/'core-technical-lineage.json',lineage)
                rebind.update(lineage_sha256=io.digest(series/'core-technical-lineage.json'),fresh_exact_code_PRE=False,root_accepted_tested_technical_delta=True,
                    fresh_reviewed_base_packet_sha256=original_sha,technical_delta_sha256=lineage['post_review_technical_delta']['parent_timeout_delta_sha256'],integrated_CPU_test_receipt_sha256=lineage['post_review_technical_delta']['integrated_actual_CPU_timeout_terminal_finalization_tests_sha256'])
                io.save(folder/'root-technical-rebind-gate.json',rebind);assert io.anchor_budget()==budget and (series/'budget.json').read_bytes()==raw
                changed=copy.deepcopy(rebind);changed['root_accepted_tested_technical_delta']=False;io.save(folder/'root-technical-rebind-gate.json',changed);rejected(io.anchor_budget)
                io.save(folder/'root-technical-rebind-gate.json',rebind);(series/'core-timeout-parent-delta.diff').write_text('replaced');rejected(io.anchor_budget)
            checks.append('positive_technical_rebind_preserves_consumed_budget_bytes_missing_gate_mutations_lineage_clock_reanchor_denied')
            checks.append('root_accepted_tested_delta_binds_reviewed_base_diff_CPU_receipt_without_claiming_exact_newhash_PRE')
        integration.append(integrated_owned_timeout(Path(temp)/'integrated-timeout'))
        integration.append(integrated_owned_timeout(Path(temp)/'existing-terminal',existing_terminal=True))
        checks.append('actual_owned_CPU_study_hard_timeout_parent_terminal_after_cleanup_partial_retained_STOP_finalization_stub_existing_and_legacy_terminal_preserved')
    return dict(status='passed',scientific_fits=0,real_GPU_operations=0,checks=checks,code_hashes=io.code_hashes(),test_source_sha256=io.digest(Path(__file__)),synthetic_resource_forecasts=forecasts,integrated_CPU_study_timeout_finalization=integration)

if __name__=='__main__':
    receipt=run();io.save(REAL/io.NEW_SERIES_ID/'core-guard-tests.json',receipt)
    print(json.dumps(dict(status=receipt['status'],checks=receipt['checks'],scientific_fits=0,real_GPU_operations=0)))
