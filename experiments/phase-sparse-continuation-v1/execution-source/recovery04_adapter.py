"""Proposed one reviewed recovery. Scientific fit/predict/metric functions unchanged.

The six original scientific endpoints are unchanged. Completed sparse ALL and
the two accepted phase controls are transported without inference/rescoring.
Interrupted K1 is a separately recorded fresh attempt, never an RNG resume.
No command can train until a new exact PRE and ROOT approval bind this adapter.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path
R=Path(__file__).resolve().parent; D=R.parent; ROOT=D.parents[3]
sys.path.insert(0,str(ROOT));os.environ['PHASE_SPARSE_ATTEMPT']='plan03'
from research import phase_sparse__support as s
ATTEMPT='recovery04'; PREFIX='diagnostic-recovery04-'
def entry(path):return dict(path=str(path),sha256=s.digest(path),stamp=s.stamp(path))
def read(path):return s.read(path)
def save(name,value):s.save(R/name,value)
def forecast_pending(names):
    f=read(R/'resource-proposal.json')
    if len(names)!=len(set(names)) or any(n not in f['endpoint_seconds'] for n in names):raise RuntimeError('Unknown/duplicate pending endpoint')
    return sum(f['endpoint_seconds'][n] for n in names)+f['completion_tail_seconds']
def verify_fixed(packet):
    for x in packet['fixed_files']:
        if s.digest(x['path'])!=x['sha256'] or s.stamp(x['path'])!=x['stamp']:raise RuntimeError('Recovery fixed file drift: '+x['path'])
    if s.code_hashes()!=packet['original_scientific_source_hashes']:raise RuntimeError('Scientific source changed')
    b,be=s.stage_budget()
    if be['sha256']!=packet['current_budget_sha256'] or b['started_unix']!=1791376709.087612:raise RuntimeError('Budget changed/reanchored')
    return b
def gate():
    path=R/'neutral-recovery-PRE-packet.json';packet=read(path);sha=s.digest(path);b=verify_fixed(packet)
    approval=read(R/'ROOT-run-gate.json');review_path=R/'fresh-recovery-PRE-review.json'
    if not (approval.get('approved') is True and approval.get('packet_sha256')==sha and approval.get('remarks_delivered_to_user') is True
        and approval.get('review_sha256')==s.digest(review_path) and approval.get('allow_one_recovery') is True):raise RuntimeError('New ROOT exact review/remarks required')
    review=read(review_path)
    if review.get('packet_sha256')!=sha or review.get('verdict') not in ('APPROVE','APPROVE_WITH_LIMITS'):raise RuntimeError('New fresh PRE approval required')
    if forecast_pending(packet['new_endpoint_names'])>b['scientific_end_unix']-time.time():raise TimeoutError('Full remaining fixed schedule plus tail no longer fits')
    if (R/'STOP').exists() or (s.CACHE/'STOP').exists():raise RuntimeError('Explicit cancellation')
    if R.joinpath('launch-claim.json').exists():raise RuntimeError('Recovery already claimed; no replay')
    return packet,sha,b
def owned(packet_sha):
    try:
        identity=read(R/'worker-ownership.json');supervisor=read(R/'supervisor.json')
        return (identity['actual_worker_pid']==os.getpid() and identity['packet_sha256']==packet_sha
            and identity['created_process_pid']==supervisor['child_pid'] and identity['member_of_exact_private_Job'] is True
            and identity['owned_lineage_verified'] is True and supervisor['child_assigned_before_resume'] is True
            and os.environ.get('PHASE_SPARSE_SUPERVISED')==packet_sha)
    except (OSError,KeyError,ValueError):return False
class Guard(s.RuntimeGuard):
    def check_time(self):
        if (R/'STOP').exists():raise RuntimeError('Recovery STOP')
        super().check_time()
    def require_protected(self):
        if not owned(self.packet_sha):raise RuntimeError('Exact new native owned worker required')
        super().require_protected()
def load_results(packet):
    results={}
    for name,item in packet['retained_results'].items():
        row=read(item['prediction_path'])['family_result'];receipt=read(item['fit_path'])
        if row['receipt']!=receipt or receipt['status']!='complete' or row['config']!=item['config']:raise RuntimeError('Incomplete retained endpoint')
        results[name]=row
    return results
def validate_fit_scope(train,validation,c,name,max_epochs,fixed_epochs,lr_plan,seed,pilot,stage):
    from research import phase_sparse_experiment as e
    tr,va=e.populations();p=read(R/'neutral-recovery-PRE-packet.json')
    if (c['name'] not in p['new_endpoint_names'] or c!=p['configs'][c['name']] or train!=tr or validation!=va
        or name!=PREFIX+c['name'] or max_epochs!=48 or fixed_epochs is not None or lr_plan is not None
        or seed!=1143 or pilot or stage!='diagnostic'):raise RuntimeError('Unreviewed recovery fit/scope')
    if (R/'fits'/(name+'.json')).exists():raise RuntimeError('Recovery endpoint already attempted')
def fit_admission(c,train_cases,epochs,guard,name):
    guard.require_protected();p=read(R/'neutral-recovery-PRE-packet.json');pending=guard.pending_endpoints
    expected=p['new_endpoint_names'][p['new_endpoint_names'].index(c['name']):]
    if pending!=expected or train_cases!=249 or epochs!=48 or name!=PREFIX+c['name']:raise RuntimeError('Full unfinished schedule admission required')
    seconds=forecast_pending(pending);remaining=guard.deadline-time.time()
    save('fit-admission-'+c['name']+'.json',dict(pending_endpoints=pending,forecast_seconds=seconds,remaining_scientific_seconds=remaining,admitted=remaining>=seconds,checked_unix=time.time()))
    if remaining<seconds:raise TimeoutError('Unfinished schedule plus tail no longer fits')
def worker():
    packet=read(R/'neutral-recovery-PRE-packet.json');sha=s.digest(R/'neutral-recovery-PRE-packet.json');b=verify_fixed(packet)
    if os.environ.get('PHASE_SPARSE_SUPERVISED')!=sha:raise RuntimeError('Worker token mismatch')
    save('worker-identity-request-'+str(os.getpid())+'.json',dict(actual_worker_pid=os.getpid(),packet_sha256=sha))
    until=min(time.time()+15,b['scientific_end_unix'])
    while not owned(sha):
        if time.time()>=until or (R/'STOP').exists() or (s.CACHE/'STOP').exists():raise RuntimeError('Owned native handshake failed')
        time.sleep(.05)
    from research import phase_sparse_predictor as p, phase_sparse_experiment as e
    identity=entry(R/'worker-ownership.json');manifest=read(D/'stage-manifest.json')
    fixed=packet['fixed_files']+[entry(R/'neutral-recovery-PRE-packet.json'),entry(R/'ROOT-run-gate.json'),entry(R/'fresh-recovery-PRE-review.json'),identity]
    guard=Guard(manifest['files']+fixed,b['scientific_end_unix']);guard.runtime_boundaries=fixed;guard.packet_sha=sha;guard.protected_stage='diagnostic'
    # Storage and authorization only: original model/loss/scaler/checkpoint/metrics remain exact.
    p.CACHE=R;e.validate_fit_scope=validate_fit_scope;e.fit_admission=fit_admission
    tr,va=e.populations();results=load_results(packet);paired=[]
    try:
        for index,name in enumerate(packet['new_endpoint_names']):
            guard.pending_endpoints=packet['new_endpoint_names'][index:]
            model,scale,receipt=p.fit(tr,va,packet['configs'][name],'cuda',guard,PREFIX+name,seed=1143)
            probabilities=p.predict(model,scale,va,packet['configs'][name],'cuda',guard)
            metrics,ids,y,prob=p.scores(va,probabilities)
            row=dict(endpoint=name,config=packet['configs'][name],metrics=metrics,family_ids=ids,labels=y.tolist(),probabilities=prob.tolist(),receipt=receipt,
                scientific_post_review_accepted=False,fresh_POST_required=True,new_attempt=True,not_RNG_resume=True)
            save('predictions-'+name+'.json',dict(case_ids=[r['case_id'] for r in va],case_probabilities=probabilities.tolist(),family_result=row,outer_fold=1,inner_fold=1));results[name]=row
            pair=next(x for x in packet['comparisons'] if x['candidate']==name);a=results[pair['control']];candidate=results[name]
            if a['family_ids']!=candidate['family_ids'] or a['labels']!=candidate['labels']:raise RuntimeError('Paired units mismatch')
            paired.append(dict(comparison=pair,useful_signal=e.useful(a['metrics'],candidate['metrics']),paired_metrics_ci=e.paired_metrics_ci(a['labels'],candidate['probabilities'],a['probabilities'])))
            save('progress.json',dict(results=list(results.values()),comparisons=paired,scientific_post_review_accepted=False,useful_pause=False))
        guard.verify_bytes();save('receipt.json',dict(status='FIXED_RECOVERY_SCHEDULE_COMPLETE_POST_PENDING',results=list(results.values()),comparisons=paired,
            old_interrupted_attempt_preserved=True,restart_count=1,scientific_post_review_accepted=False,fresh_POST_required=True))
    except BaseException as error:
        save('failure.json',dict(error_type=type(error).__name__,error=str(error),scientific_post_review_accepted=False));raise
def supervise():
    packet,sha,b=gate();free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
    if free<2500:raise RuntimeError('Prelaunch reserve')
    # Exclusive claim precedes any child creation. Old plan03 claim/gates are never reused.
    with (R/'launch-claim.json').open('x',encoding='utf-8') as out:json.dump(dict(attempt=ATTEMPT,packet_sha256=sha,started_unix=time.time()),out)
    job=child=None;receipt=dict(stage='diagnostic',attempt=ATTEMPT,packet_sha256=sha,status='preflight',scientific_post_review_accepted=False)
    try:
        module=s.load_job(s.JOB_SOURCE.read_bytes());job=s.owned_job(module,R/'STOP',b['scientific_end_unix'])
        env=os.environ.copy();env['PHASE_SPARSE_SUPERVISED']=sha;env['PYTHONUTF8']='1'
        with (R/'worker.log').open('x',encoding='utf-8') as log:
            child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'_worker'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW|0x4)
            receipt.update(status='suspended',child_pid=child.pid,created_suspended=True,hard_deadline_unix=b['scientific_end_unix'],current_budget_sha256=packet['current_budget_sha256'])
            save('supervisor.json',receipt);receipt.update(job.assign_and_resume(child),status='running');save('supervisor.json',receipt)
            last_heartbeat=0
            while child.poll() is None:
                if time.time()>=b['scientific_end_unix'] or (R/'STOP').exists() or (s.CACHE/'STOP').exists():job.terminate();break
                if not (R/'worker-ownership.json').exists():
                    for path in R.glob('worker-identity-request-*.json'):
                        reject=path.with_name(path.stem+'-rejected.json')
                        if reject.exists():continue
                        try:save('worker-ownership.json',s.verify_job_worker(job,child,read(path),sha));break
                        except (OSError,RuntimeError,ValueError) as error:s.save(reject,dict(error=str(error),foreign_request_rejected=True))
                if time.time()-last_heartbeat>=15:save('live-heartbeat.json',dict(supervisor_pid=os.getpid(),child_pid=child.pid,packet_sha256=sha,observed_unix=time.time()));last_heartbeat=time.time()
                time.sleep(.1)
            child.wait(timeout=30);receipt.update(status='exited',returncode=child.returncode)
    except BaseException as error:
        receipt.update(status='error',error_type=type(error).__name__,error=str(error));raise
    finally:
        errors=[]
        if child is not None:
            try:
                if child.poll() is None:
                    try:
                        if job is not None:job.terminate()
                    finally:
                        if child.poll() is None:child.kill()
                child.wait(timeout=30)
            except BaseException as error:errors.append(str(error))
        if job is not None:
            try:job.close()
            except BaseException as error:errors.append(str(error))
        receipt.update(cleanup_complete=not errors and (child is None or child.poll() is not None),cleanup_errors=errors)
        save('supervisor.json',receipt)
        if errors:
            try:(R/'STOP').open('x',encoding='utf-8').write('Owned cleanup incomplete\n')
            except FileExistsError:pass
def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['supervise','_worker']);args=parser.parse_args()
    if args.command=='supervise':supervise()
    else:worker()
if __name__=='__main__':main()
