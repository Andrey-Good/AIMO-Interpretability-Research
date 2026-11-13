"""Real external1200s timeout for the one owned nativeCUDA head-fit process."""
from pathlib import Path
import json
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
PRIVATE=ROOT/'.runtime/phase-q-submission-v1'

def main():
    receipt=PRIVATE/'supervisor-receipt.json'
    if receipt.exists():raise RuntimeError('Supervisor attempt exists; inspect before any retry')
    start=time.time()
    with (PRIVATE/'fit-process.log').open('w',encoding='utf-8') as log:
        try:
            result=subprocess.run([sys.executable,str(ROOT/'research/phase_q_submission.py'),'train'],cwd=ROOT,
                                  stdout=log,stderr=subprocess.STDOUT,timeout=1200,
                                  creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=='win32' else 0)
            state=dict(status='exited',exit_code=result.returncode,started_unix=start,finished_unix=time.time(),external_timeout_seconds=1200)
        except subprocess.TimeoutExpired:
            # subprocess.run kills and reaps exactly its own child on timeout.
            state=dict(status='owned_fit_process_killed_on_timeout',started_unix=start,finished_unix=time.time(),external_timeout_seconds=1200)
    receipt.write_text(json.dumps(state,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(state))
    if state.get('exit_code',1)!=0:sys.exit(1)

if __name__=='__main__':main()
