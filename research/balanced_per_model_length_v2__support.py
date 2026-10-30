"""Aggregate metrics, label-blind deterministic coin and private artifact helpers."""
import hashlib,json,os,secrets,subprocess,sys,time
from collections import Counter
from pathlib import Path
import numpy as np
from research.balanced_per_model_length_v2_features import weights,balanced_weights

QWEN='Qwen/Qwen3.5-4B'
SKYWORK='Skywork/Skywork-OR1-Math-7B'
KEPT=('allenai/Olmo-3-7B-Think','openai/gpt-oss-120b','deepseek-ai/DeepSeek-R1-0528-Qwen3-8B')
OLMO=KEPT[0]
GPT=KEPT[1]
DEEPSEEK=KEPT[2]
STUDY=(QWEN,OLMO,GPT)
COIN_DOMAIN=b'aimo-skywork-coin-v2;seed=20261006\x00'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,data):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def atomic_write(path,data):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    temporary=p.with_name(p.name+'.tmp')
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temporary,p)

def protected_identity(runtime,approved_sha):
    """Bind actual interpreter PID/parent/venv/nonce/anchor before any fit."""
    runtime=Path(runtime);end=time.monotonic()+5
    while True:
        try:receipt=json.loads((runtime/'launch-receipt.json').read_text(encoding='utf-8'))
        except (OSError,ValueError):receipt=None
        if receipt is not None and receipt.get('child_pid') is not None:break
        if time.monotonic()>=end:raise ValueError('Protected receipt PID not ready')
        time.sleep(.01)
    if receipt['status']!='RUNNING' or receipt['pre_packet_sha256']!=approved_sha:raise ValueError('Protected packet/status mismatch')
    if receipt['launch_nonce']!=os.environ.get('AIMO_BALANCED_V2_NONCE'):raise ValueError('Protected nonce mismatch')
    if receipt['anchor_utc']!=os.environ.get('AIMO_BALANCED_V2_SUPERVISOR_ANCHOR'):raise ValueError('Protected anchor mismatch')
    if receipt['child_pid']!=os.getpid() or receipt['supervisor_runtime_pid']!=os.getppid():raise ValueError('Protected PID/parent mismatch')
    if Path(sys.prefix).resolve()!=Path(receipt['venv_prefix']).resolve() or Path(sys._base_executable).resolve()!=Path(receipt['actual_interpreter']).resolve():raise ValueError('Protected interpreter/venv mismatch')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or any(os.environ.get(k)!='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')):raise ValueError('CPU-only environment required')
    identity={'runtime_pid':os.getpid(),'parent_pid':os.getppid(),'launch_nonce':receipt['launch_nonce'],'anchor_utc':receipt['anchor_utc'],'pre_packet_sha256':approved_sha,'actual_interpreter':sys._base_executable,'venv_prefix':sys.prefix,'binding':'PASS_BEFORE_FIT'}
    atomic_write(runtime/'runtime-identity-receipt.json',identity)
    return receipt

def start_protected_child(runtime,approved_sha,command,code_hashes,search_seconds,total_seconds,stdout,stderr,identity_override=None):
    """Resolved Windows interpreter preserves venv; override used only by no-op tests."""
    runtime=Path(runtime);receipt_path=runtime/'launch-receipt.json'
    if receipt_path.exists():raise ValueError('Attempt exists; no retry')
    actual=Path(sys._base_executable).resolve();venv=Path(sys.prefix).resolve();nonce=secrets.token_hex(32)
    if venv!=(Path(__file__).resolve().parents[1]/'.venv').resolve() or not actual.is_file():raise ValueError('Actual project venv interpreter required')
    from datetime import datetime,timezone
    start=time.monotonic();anchor=datetime.now(timezone.utc).isoformat()
    receipt={'anchor_utc':anchor,'monotonic_anchor':start,'child_pid':None,'supervisor_runtime_pid':os.getpid(),'project_executable':sys.executable,'actual_interpreter':str(actual),'venv_prefix':str(venv),'launch_nonce':nonce,'pre_packet_sha256':approved_sha,'code_sha256':code_hashes,'cpu_threads':1,'cuda_visible_devices':'','search_hard_seconds':search_seconds,'total_hard_seconds':total_seconds,'status':'STARTING'}
    atomic_write(receipt_path,receipt) # complete atomic request exists before child starts
    env=dict(os.environ,__PYVENV_LAUNCHER__=sys.executable,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',AIMO_BALANCED_V2_SUPERVISOR_ANCHOR=anchor,AIMO_BALANCED_V2_NONCE=nonce)
    process=subprocess.Popen([str(actual),*command],cwd=Path(__file__).resolve().parents[1],env=env,stdout=stdout,stderr=stderr)
    receipt.update(child_pid=process.pid,status='RUNNING')
    if identity_override=='pid':receipt['child_pid']=process.pid+1
    if identity_override=='nonce':receipt['launch_nonce']='forged-nonce-for-negative-test'
    atomic_write(receipt_path,receipt)
    return process,receipt

def verify_runtime_identity(runtime,receipt):
    identity=json.loads((Path(runtime)/'runtime-identity-receipt.json').read_text(encoding='utf-8'))
    expected={'runtime_pid':receipt['child_pid'],'parent_pid':receipt['supervisor_runtime_pid'],'launch_nonce':receipt['launch_nonce'],'anchor_utc':receipt['anchor_utc'],'pre_packet_sha256':receipt['pre_packet_sha256'],'actual_interpreter':receipt['actual_interpreter'],'venv_prefix':receipt['venv_prefix'],'binding':'PASS_BEFORE_FIT'}
    if identity!=expected:raise ValueError('Runtime identity receipt mismatch')
    return identity

def coin(model_id,reasoning_effort,problems):
    if model_id!='Skywork/Skywork-OR1-Math-7B':raise ValueError('Coin is only for exact Skywork ID')
    out=[]
    for problem in problems:
        if not isinstance(problem,str) or not problem.strip():raise ValueError('Problems must be nonempty strings')
        h=hashlib.sha256(b'aimo-skywork-coin-v2;seed=20261006\x00')
        for value in (model_id,reasoning_effort,problem):
            b=value.encode('utf-8');h.update(len(b).to_bytes(8,'big'));h.update(b)
        out.append(bool(h.digest()[0]&1))
    return out

def metrics(y,p,g):
    w=weights(g);correct=((p>=.5)==y);clipped=np.clip(p,1e-12,1-1e-12)
    loss=-(y*np.log(clipped)+(1-y)*np.log1p(-clipped))
    both=len(set(y))==2
    bw,_=balanced_weights(y,g) if both else (None,None)
    return {'row_accuracy':float(correct.mean()),'family_weighted_accuracy':float(np.sum(w*correct)),
            'row_balanced_accuracy':float(np.mean([correct[y==c].mean() for c in (0,1)])) if both else None,
            'family_weighted_balanced_accuracy':float(np.mean([np.average(correct[y==c],weights=w[y==c]) for c in (0,1)])) if both else None,
            'row_logloss':float(loss.mean()),'family_weighted_logloss':float(np.sum(w*loss)),
            'family_class_balanced_logloss':float(np.sum(bw*loss)) if both else None,
            'rows':len(y),'families':len(set(g)),'class_counts':dict(Counter(str(v) for v in y))}

def intervals(y,p,g):
    rng=np.random.default_rng(4242);unique=np.unique(g);stats=[]
    for _ in range(2000):
        sampled=rng.choice(unique,len(unique),replace=True)
        ids=np.concatenate([np.flatnonzero(g==v) for v in sampled])
        bootg=np.concatenate([np.full(np.sum(g==v),i) for i,v in enumerate(sampled)])
        stats.append(metrics(y[ids],p[ids],bootg))
    return {k:{'conditional_95pct':np.quantile([s[k] for s in stats if s[k] is not None],[.025,.975]).tolist(),'valid_replicates':sum(s[k] is not None for s in stats)} for k in ('family_weighted_accuracy','family_weighted_balanced_accuracy','family_weighted_logloss','family_class_balanced_logloss')}
