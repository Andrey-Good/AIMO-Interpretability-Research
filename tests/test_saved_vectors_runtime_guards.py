"""Real Windows launcher/descendant CPU checks; no torch, CUDA or fitting."""
import copy,json,os,subprocess,sys,tempfile,time
from pathlib import Path
import psutil
from research import saved_vectors_support as io


def child(receipt_path,output_path,exit_launcher=False,hold=True):
    receipt=io.read(receipt_path)
    if exit_launcher:
        while io.windows_process_running(receipt['child_pid']):time.sleep(.01)
    packet_sha=receipt['packet_sha256'];checks={};proof=io.verify_runtime(receipt,receipt['hard_deadline_unix'],packet_sha)
    study=copy.deepcopy(receipt);study['stage']='study'
    io.verify_runtime(study,study['hard_deadline_unix'],packet_sha,stage='study');checks['same_owned_identity_study_stage']=True
    for name in ('packet','supervisor_creation','launcher_creation','ancestry','executable','job','deadline'):
        mutated=copy.deepcopy(receipt)
        if name=='packet':mutated['packet_sha256']='changed'
        elif name=='supervisor_creation':mutated['supervisor_creation_unix']-=5
        elif name=='launcher_creation':mutated['launcher_creation_unix']+=5
        elif name=='ancestry':mutated['child_pid']=receipt['supervisor_pid']
        elif name=='executable':mutated['expected_runtime_executable']=__file__
        elif name=='job':mutated['owned_job_name']='Local\\absent-AIMO-dummy'
        else:mutated['hard_deadline_unix']-=1
        try:io.verify_runtime(mutated,receipt['hard_deadline_unix'],packet_sha)
        except (RuntimeError,psutil.NoSuchProcess):checks[name]=True
        else:raise AssertionError('Identity mutation accepted: '+name)
    io.save(output_path,dict(proof=proof,checks=checks,sys_executable=sys.executable,actual_executable=psutil.Process().exe()))
    if hold:time.sleep(20)


def run():
    evidence={};runtime_script=Path(__file__).resolve()
    original_cache=io.CACHE
    sentinel=subprocess.Popen([sys._base_executable,'-c','import time;time.sleep(60)'],creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        with tempfile.TemporaryDirectory() as temporary:
            folder=Path(temporary)
            for name in ('actual_venv_shim','early_launcher_exit'):
                receipt_path=folder/(name+'-receipt.json');output=folder/(name+'-proof.json')
                job,job_name=io.named_owned_job();proc=None;assigned=False;deadline=time.time()+4
                try:
                    if name=='actual_venv_shim':
                        command=[sys.executable,str(runtime_script),'child',str(receipt_path),str(output)]
                        expected=sys.executable
                    else:
                        # Direct base-Python launcher exits while its owned child remains.
                        command=[sys._base_executable,'-c','import subprocess,sys;subprocess.Popen(sys.argv[1:])',sys._base_executable,str(runtime_script),'early-child',str(receipt_path),str(output)]
                        expected=sys._base_executable
                    env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join([str(io.ROOT),str(Path(sys.prefix)/'Lib/site-packages')])
                    log=(folder/(name+'-child.log')).open('w',encoding='utf-8')
                    proc=subprocess.Popen(command,cwd=io.ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|0x4)
                    receipt=io.runtime_receipt(proc,job_name,deadline,'dummy-packet',python_executable=expected)
                    io.save(receipt_path,receipt)
                    assignment=job.assign_and_resume(proc);assigned=True
                    stopped=io.wait_owned_stage(proc,deadline,job)
                    log.close()
                    assert output.exists(),name+' never verified runtime: '+(folder/(name+'-child.log')).read_text(encoding='utf-8')
                    proof=io.read(output)
                    assert stopped['status']=='hard_timeout' and stopped['owned_job_active_after_kill']==0
                    assert all(proof['checks'].values())
                    assert not psutil.pid_exists(proof['proof']['runtime_pid'])
                    if name=='actual_venv_shim':assert proof['proof']['runtime_pid']!=proc.pid
                    else:assert proof['proof']['launcher_alive'] is False and stopped['returncode']==0
                    evidence[name]=dict(receipt=receipt,assignment=assignment,proof=proof,deadline_cleanup=stopped)
                finally:io.cleanup_owned(proc,job,assigned)
                assert sentinel.poll() is None
            # Real suspended process assignment failure still cleans its launcher.
            job,job_name=io.named_owned_job();proc=subprocess.Popen([sys.executable,'-c','import time;time.sleep(20)'],creationflags=subprocess.CREATE_NO_WINDOW|0x4)
            io.cleanup_owned(proc,job,False);assert proc.poll() is not None
            evidence['unassigned_child_cleanup']=True
            io.CACHE=folder
            budget=dict(started_unix=time.time()-30000,absolute_deadline_unix=time.time()-1200,budget_seconds=28800)
            budget['absolute_deadline_unix']=budget['started_unix']+28800
            io.save(folder/'budget.json',budget);budget_bytes=(folder/'budget.json').read_bytes()
            assert io.anchor_budget()==budget
            try:io.reserve_pilot(budget,'dummy-packet',folder)
            except TimeoutError:pass
            else:raise AssertionError('Expired original budget reopened')
            assert (folder/'budget.json').read_bytes()==budget_bytes and not (folder/'pilot-launch.json').exists()
            (folder/'STOP').write_text('CPU dummy stop')
            try:io.Limit(time.time()+100).check()
            except RuntimeError:pass
            else:raise AssertionError('STOP ignored')
            (folder/'STOP').unlink()
            fresh=dict(started_unix=time.time(),absolute_deadline_unix=time.time()+28800,budget_seconds=28800)
            launch=io.reserve_pilot(fresh,'dummy-packet',folder)
            before=(folder/'pilot-launch.json').read_bytes()
            try:io.reserve_pilot(fresh,'dummy-packet',folder)
            except FileExistsError:pass
            else:raise AssertionError('Replay got new pilot')
            changed=copy.deepcopy(fresh);changed['started_unix']+=1;changed['absolute_deadline_unix']+=1
            try:io.load_pilot(changed,'dummy-packet',folder)
            except RuntimeError:pass
            else:raise AssertionError('Changed budget accepted')
            assert (folder/'pilot-launch.json').read_bytes()==before
            evidence['STOP_expired_budget_no_reanchor_pilot_replay_budget_mutation']=True
            evidence['explicit_new12h_activation']=activation_checks(folder/'activation')
    finally:
        io.CACHE=original_cache;sentinel_survived=sentinel.poll() is None
        sentinel.terminate();sentinel.wait(timeout=10)
    assert sentinel_survived
    return dict(status='passed',scientific_fits=0,real_GPU_operations=0,sentinel_untouched=True,checks=evidence,code_hashes=io.code_hashes(),test_sha256=io.digest(runtime_script))


def activation_checks(folder):
    from unittest.mock import patch
    folder.mkdir();old=dict(started_unix=time.time()-30000,absolute_deadline_unix=time.time()-1200,budget_seconds=28800)
    old['absolute_deadline_unix']=old['started_unix']+28800
    io.save(folder/'budget.json',old);io.save(folder/'pilot-launch.json',dict(budget=old));io.save(folder/'pilot-receipt.json',dict(actual_scientific_fits=0))
    io.save(folder/'preparation-receipt.json',dict(array_sha256={}))
    io.save(folder/'prior-checkpoint-audit.json',dict(prior_arrays_sha256={}))
    io.save(folder/'neutral-pre-review-packet.json',dict(dummy=True,code_hashes=io.code_hashes(),input_freeze_sha256=io.digest(io.FREEZE),
        preparation_receipt_sha256=io.digest(folder/'preparation-receipt.json'),prior_checkpoint_audit_sha256=io.digest(folder/'prior-checkpoint-audit.json'),plan_sha256=io.digest(io.STUDY/'PLAN_RU.md')))
    proposal=dict(approval=True,proposed_new_series=dict(total_wall_seconds=43200,maximum_actual_fits=363))
    io.save(folder/'new-budget-proposal.json',proposal)
    gate=dict(approved=True,allowed_stages=['pilot'],packet_sha256=io.digest(folder/'neutral-pre-review-packet.json'),new_budget_user_approved=True,new_series_id=io.NEW_SERIES_ID,
        approved_new_budget_seconds=43200,budget_proposal_sha256=io.digest(folder/'new-budget-proposal.json'),root_technical_acceptance=True,fresh_sol_review='synthetic-CPU-only',remarks_delivered_to_user=True,maximum_actual_fits=3)
    io.save(folder/'root-run-gate.json',gate)
    originals={name:io.digest(folder/name) for name in ('budget.json','pilot-launch.json','pilot-receipt.json')};checks=[]
    with patch.object(io,'CACHE',folder):
        for key,bad in [('approved',False),('packet_sha256','changed'),('new_budget_user_approved',False),('new_series_id','another'),('approved_new_budget_seconds',43201),('budget_proposal_sha256','changed'),('root_technical_acceptance',False),('fresh_sol_review',None),('remarks_delivered_to_user',False),('maximum_actual_fits',364)]:
            mutated=copy.deepcopy(gate);mutated[key]=bad;io.save(folder/'root-run-gate.json',mutated)
            try:io.reserve_new_series()
            except RuntimeError:checks.append(key)
            else:raise AssertionError('New series authority mutation accepted: '+key)
            assert not (folder/io.NEW_SERIES_ID/'budget.json').exists()
        io.save(folder/'root-run-gate.json',gate)
        start=time.time();budget=io.reserve_new_series();assert budget['started_unix']>=start
        assert budget['absolute_deadline_unix']-budget['started_unix']==43200
        assert io.anchor_budget()==budget
        window=io.reserve_pilot(budget,gate['packet_sha256'],folder)
        assert window['hard_deadline_unix']<=window['launched_unix']+3600 and window['hard_deadline_unix']<=budget['absolute_deadline_unix']-3600
        assert io.series_file('pilot-receipt.json')==folder/io.NEW_SERIES_ID/'pilot-receipt.json'
        budget_path=folder/io.NEW_SERIES_ID/'budget.json';before=budget_path.read_bytes()
        try:io.reserve_new_series()
        except FileExistsError:checks.append('newseries_replay_denied')
        else:raise AssertionError('New series replay obtained extra time')
        try:io.reserve_pilot(budget,gate['packet_sha256'],folder)
        except FileExistsError:checks.append('newpilot_replay_denied')
        else:raise AssertionError('New pilot replay obtained extra hour')
        changed=copy.deepcopy(budget);changed['started_unix']+=3600;changed['absolute_deadline_unix']+=3600;io.save(budget_path,changed)
        try:io.anchor_budget()
        except RuntimeError:checks.append('newbudget_shift_denied')
        else:raise AssertionError('New budget shifted after consumption')
        budget_path.write_bytes(before)
        gate['allowed_stages']=['pilot','study'];gate['maximum_actual_fits']=363;io.save(folder/'root-run-gate.json',gate)
        try:io.require_gate('study')
        except FileNotFoundError:checks.append('fullseries_denied_without_resource_gate')
        else:raise AssertionError('Full series admitted without measured resource gate')
        io.save(io.series_file('pilot-receipt.json'),dict(status='synthetic_CPU_complete'))
        io.save(io.series_file('resource-forecast.json'),dict(status='synthetic_CPU_forecast'))
        resource=dict(approved=True,packet_sha256=gate['packet_sha256'],pilot_receipt_sha256=io.digest(io.series_file('pilot-receipt.json')),
            forecast_sha256=io.digest(io.series_file('resource-forecast.json')),new_series_id=io.NEW_SERIES_ID,budget_sha256=io.digest(budget_path),absolute_deadline_unix=budget['absolute_deadline_unix'])
        io.save(folder/'root-resource-gate.json',resource)
        try:io.require_gate('study')
        except (RuntimeError,FileNotFoundError):checks.append('generic_resource_gate_denied_without_exact_core_scope')
        else:raise AssertionError('Generic resource gate admitted core training without exact scope')
        for key in ('approved','packet_sha256','pilot_receipt_sha256','forecast_sha256','new_series_id','budget_sha256','absolute_deadline_unix'):
            bad=copy.deepcopy(resource);bad[key]=False if key=='approved' else 'changed';io.save(folder/'root-resource-gate.json',bad)
            try:io.require_gate('study')
            except RuntimeError:checks.append('resource_'+key)
            else:raise AssertionError('Resource gate mutation accepted: '+key)
        io.save(folder/'root-resource-gate.json',resource)
        assert originals=={name:io.digest(folder/name) for name in originals}
    # Exercise the actual supervisor, replacing only the scientific child command
    # by this CPU identity checker; protected creation, resume, wait and cleanup
    # stay production code. A separate fresh toy series avoids replay.
    import shutil
    live=folder/'supervised-toy';live.mkdir()
    for name in ('budget.json','pilot-launch.json','pilot-receipt.json','preparation-receipt.json','prior-checkpoint-audit.json','neutral-pre-review-packet.json','new-budget-proposal.json','root-run-gate.json'):shutil.copy2(folder/name,live/name)
    gate['allowed_stages']=['pilot'];gate['maximum_actual_fits']=3;io.save(live/'root-run-gate.json',gate)
    real_popen=subprocess.Popen;proof_path=live/'CPU-runtime-proof.json'
    def cpu_child_command(command,**kwargs):
        assert (live/io.NEW_SERIES_ID/'budget.json').exists(),'Protected launcher preceded budget reservation'
        return real_popen([sys.executable,str(Path(__file__).resolve()),'quick-child',str(live/io.NEW_SERIES_ID/'supervisor.json'),str(proof_path)],**kwargs)
    with patch.object(io,'CACHE',live),patch.object(subprocess,'Popen',cpu_child_command):
        receipt=io.supervised(['CPU-dummy-never-a-fit'],'pilot')
    assert receipt['status']=='exited' and receipt['returncode']==0 and receipt['owned_job_cleanup_complete'] is True
    assert io.read(proof_path)['proof']['exact_named_job_membership']
    assert originals=={name:io.digest(live/name) for name in originals}
    checks.append('actual_supervisor_owned_CPU_dummy_budget_before_Popen_oldbytes_preserved')
    return dict(status='passed',authority_mutations_and_replay_checks=checks,new_wall_seconds=43200,pilot_wall_seconds=3600,final_reserve_seconds=3600,old_artifact_bytes_unchanged=True,real_GPU_operations=0)


if __name__=='__main__':
    if len(sys.argv)>1:child(sys.argv[2],sys.argv[3],sys.argv[1]=='early-child',sys.argv[1]!='quick-child')
    else:
        result=run();io.save(io.CACHE/'runtime-guard-tests.json',result)
        print(json.dumps(dict(status=result['status'],scientific_fits=0,real_GPU_operations=0,checks=list(result['checks']))))
