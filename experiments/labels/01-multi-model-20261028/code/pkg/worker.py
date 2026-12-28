"""Notebook worker for the multi-model label runs (Qwen3.5-4B / Olmo-3-7B-Think / Skywork-OR1-Math-7B).

Started by the unchanged bootstrap cell: python worker.py --url U --worker W --token T  (or --token - --nonce N: pairing)
Outer process (notebook python): venv + model download, uploader and health threads, restarts the runner.
Runner (python worker.py --run ..., venv python): vLLM engine; leases jobs for the model assigned to this worker,
renders the native chat template (system = organizer solve prompt, thinking on), samples, writes answers/*.answer.json.
The runner exits when the assignment changes or no work is left; the outer loop then switches models or waits.
"""
import argparse
import collections
import datetime
import glob
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request

VLLM = "0.31.0"
PIP = ["vllm==0.31.0", "huggingface_hub", "accelerate", "nvidia-cuda-nvcc==13.0.88", "nvidia-cuda-crt==13.0.88", "nvidia-cuda-cccl==13.0.85"]


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(p):
    return json.loads(pathlib.Path(p).read_text())


def write(p, v):
    p = pathlib.Path(p)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(v, ensure_ascii=False, default=str))
    os.replace(tmp, p)


class Api:
    def __init__(self, url, worker, token):
        self.url, self.h = url.rstrip("/"), {"X-Worker": worker, "Authorization": "Bearer " + token}

    def req(self, method, path, body=None, extra=None, timeout=120):
        r = urllib.request.Request(self.url + path, data=body, method=method, headers={**self.h, **(extra or {})})
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.read()

    def lease(self, n, fresh=False):
        for k in range(30):
            try:
                return json.loads(self.req("GET", f"/lease?n={n}&fresh={int(fresh)}", timeout=60))
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if k == 29:
                    raise
                time.sleep(20)


def snapshot_dir(root, p):
    return root / "hf" / ("models--" + p["model_id"].replace("/", "--")) / "snapshots" / p["revision"]


# ----------------------------------------------------------------------------------------------- runner (venv)
def run(a):
    # flashinfer's JIT sampler fails to build on these Blackwell boxes (same setting as the DeepSeek runs)
    os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", HF_HUB_OFFLINE="1",
                      VLLM_USE_FLASHINFER_SAMPLER="0")
    os.environ["PATH"] = str(pathlib.Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    import vllm
    from transformers import AutoTokenizer
    from vllm import EngineArgs, LLMEngine, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    assert vllm.__version__ == VLLM
    root = pathlib.Path(a.root)
    api = Api(a.url, a.worker, (root / "token").read_text().strip())
    first = api.lease(0)
    if first["model"] != a.model:  # assignment changed before the engine was loaded
        write(root / "run-status.json", dict(model=a.model, finished="switch", at=now()))
        return
    model, p, psha = first["model"], first["protocol"], first["protocol_sha256"]
    snap = snapshot_dir(root, p)
    tok = AutoTokenizer.from_pretrained(str(snap))
    eos = set()
    for f in ("config.json", "generation_config.json"):
        if (snap / f).exists():
            d = read(snap / f)
            for x in [d.get("eos_token_id"), (d.get("text_config") or {}).get("eos_token_id")]:
                eos.update(x if isinstance(x, list) else [x] if x is not None else [])
    eos.add(tok.eos_token_id)
    eos = sorted(int(x) for x in eos if x is not None)
    conc, mml = p["concurrency"], p["max_model_len"]
    kw = dict(limit_mm_per_prompt={"image": 0, "video": 0}) if "Qwen3.5" in p["model_id"] else {}
    engine = LLMEngine.from_engine_args(EngineArgs(
        model=str(snap), tokenizer=str(snap), dtype="bfloat16", max_model_len=mml, max_num_seqs=conc,
        max_num_batched_tokens=8192, enable_prefix_caching=True, enable_chunked_prefill=True,
        gpu_memory_utilization=0.92, generation_config="vllm", trust_remote_code=False, **kw))
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    answers = root / "answers"
    answers.mkdir(exist_ok=True)

    def render(case):
        msgs = [{"role": "system", "content": p["system_prompt"]}, {"role": "user", "content": case["text"]}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        return text, tok(text, add_special_tokens=False)["input_ids"]

    pending, active = collections.deque(), {}
    stats = dict(model=model, completed=0, gen_tokens=0, started=time.time(), eos=eos, gpu=gpu, conc=conc)
    switch = exhausted = False
    for it in first["jobs"]:
        pending.append(it)
    last_lease = last_status = 0
    fresh = True
    while True:
        backlog = len(list(answers.glob("*.answer.json")))
        if not switch and not exhausted and len(pending) + len(active) < 2 * conc and backlog < 300 and time.time() - last_lease > 10:
            r = api.lease(2 * conc - len(pending) - len(active), fresh=fresh)
            fresh = False
            last_lease = time.time()
            if r["model"] != model:
                switch = True
            elif not r["jobs"]:
                exhausted = True
            pending.extend(r["jobs"] if r["model"] == model else [])
        while pending and len(active) < conc and not switch:
            it = pending.popleft()
            job, case = it["job"], it["case"]
            if (answers / f"{job['logical_id']}.answer.json").exists() or (root / "posted" / f"{job['logical_id']}.answer.json").exists():
                continue
            text, ids = render(case)
            cap = min(p["max_new_tokens"], mml - len(ids))
            sp = SamplingParams(**p["sampling"], seed=job["seed"], max_tokens=cap, stop_token_ids=eos, ignore_eos=False,
                                detokenize=False, output_kind=RequestOutputKind.FINAL_ONLY)
            rid = job["logical_id"]
            active[rid] = (job, case, text, ids, cap, time.time())
            engine.add_request(rid, {"prompt_token_ids": ids}, sp)
        if not active:
            if switch or (exhausted and not pending):
                break
            time.sleep(5)
            continue
        stats["decoded_approx"] = stats.get("decoded_approx", 0) + len(active)  # ~1 token per running request per step
        for out in engine.step():
            if not out.finished:
                continue
            job, case, text, ids, cap, t0 = active.pop(out.request_id)
            comp = out.outputs[0]
            gen = list(comp.token_ids)
            if gen and gen[-1] in eos:
                stop = "EOS"
            elif len(gen) >= cap:
                stop = "MAX_GENERATION_CAP" if cap == p["max_new_tokens"] else "MODEL_CONTEXT_CAP"
            else:
                stop = "OTHER_" + str(comp.finish_reason)
            v = dict(logical_id=job["logical_id"], job=job, case=case, model=model, model_id=p["model_id"], revision=p["revision"],
                     protocol_sha256=psha, rendered_prompt=text, n_prompt_tokens=len(ids),
                     output_text=tok.decode(gen, skip_special_tokens=False), answer_text=tok.decode(gen, skip_special_tokens=True),
                     n_generated_tokens=len(gen), stop_reason=stop, finish_reason=str(comp.finish_reason),
                     elapsed_s=time.time() - t0, completed_utc=now(), worker=a.worker, gpu=gpu, vllm=vllm.__version__,
                     technical_answer_complete=stop in ("EOS", "MAX_GENERATION_CAP", "MODEL_CONTEXT_CAP"))
            write(answers / f"{job['logical_id']}.answer.json", v)
            stats["completed"] += 1
            stats["gen_tokens"] += len(gen)
        if time.time() - last_status > 15:
            el = time.time() - stats["started"]
            write(root / "run-status.json", dict(stats, active=len(active), pending=len(pending), backlog=backlog,
                                                 tok_per_s=stats["gen_tokens"] / max(el, 1), decode_tok_per_s=stats["decoded_approx"] / max(el, 1),
                                                 elapsed_s=el, at=now()))
            last_status = time.time()
    write(root / "run-status.json", dict(stats, active=0, pending=len(pending), finished="switch" if switch else "exhausted", at=now()))


# ----------------------------------------------------------------------------------------------- outer (notebook)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--worker", required=True)
    ap.add_argument("--token", default="-")
    ap.add_argument("--nonce", default=None)
    ap.add_argument("--root", default=None)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    if a.run:
        return run(a)
    root = pathlib.Path(a.root or f"/tmp/aiml/{a.worker}")
    root.mkdir(parents=True, exist_ok=True)
    try:  # free the GPU from any older runner in a surviving container
        subprocess.run(["pkill", "-9", "-f", "fast-runner.py"])
        subprocess.run(["pkill", "-9", "-f", "worker.py --run"])
        for pid in subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).split():
            if pid.strip().isdigit() and int(pid) != os.getpid():
                os.kill(int(pid), 9)
        time.sleep(5)
    except Exception:
        pass
    if a.token == "-":  # pairing: the operator-approved receiver releases the token straight into this runtime
        while not (root / "token").exists():
            r = json.loads(urllib.request.urlopen(f"{a.url.rstrip('/')}/enroll?worker={a.worker}&nonce={a.nonce}", timeout=30).read())
            if r.get("approved"):
                (root / "token").write_text(r["token"])
            else:
                time.sleep(10)
    else:
        (root / "token").write_text(a.token)
    os.chmod(root / "token", 0o600)
    api = Api(a.url, a.worker, (root / "token").read_text().strip())
    me = pathlib.Path(__file__).resolve()
    shutil.copy(me, root / "worker.py")
    state = {"worker": a.worker, "phase": "starting", "pid": os.getpid(), "posted": 0, "rejected": 0}

    def health(**kw):
        state.update(kw, at_unix=time.time())
        if (root / "run-status.json").exists():
            try:
                state["run"] = read(root / "run-status.json")
            except Exception:
                pass
        try:
            api.req("POST", "/health", json.dumps(state, default=str).encode(), timeout=30)
        except Exception as e:
            state["health_error"] = type(e).__name__

    def uploader():
        (root / "posted").mkdir(exist_ok=True)
        (root / "rejected").mkdir(exist_ok=True)
        while True:
            try:
                for f in sorted((root / "answers").glob("*.answer.json")) if (root / "answers").exists() else []:
                    b = f.read_bytes()
                    try:
                        api.req("POST", "/answer", b, {"X-Sha256": hashlib.sha256(b).hexdigest()})
                        os.replace(f, root / "posted" / f.name)
                        state["posted"] += 1
                    except urllib.error.HTTPError as e:
                        if e.code == 422:
                            os.replace(f, root / "rejected" / f.name)
                            state["rejected"] += 1
                        else:
                            raise
                state.pop("upload_error", None)
            except Exception as e:
                state["upload_error"] = type(e).__name__
            health()
            time.sleep(10)

    try:
        venv = root / "venv"
        py = str(venv / "bin/python")
        if not (root / "venv-ready").exists():
            health(phase="installing_env")
            env = dict(os.environ, PIP_DISABLE_PIP_VERSION_CHECK="1", DO_NOT_TRACK="1")
            if not (venv / "bin/python").exists():
                subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "virtualenv"], check=True, env=env)
                subprocess.run([sys.executable, "-m", "virtualenv", str(venv)], check=True, env=env)
            subprocess.run([py, "-m", "pip", "install", "--quiet", "--no-cache-dir"] + PIP, check=True, env=env)
            (root / "venv-ready").write_text(now())
        threading.Thread(target=uploader, daemon=True).start()
        fails = 0
        while True:
            r = api.lease(0)
            if not r["model"] or r["remaining"] == 0:
                health(phase="idle", model=r["model"])
                time.sleep(60)
                continue
            p = r["protocol"]
            snap = snapshot_dir(root, p)
            if not (snap / "model.safetensors.index.json").exists() or not (root / f"ready-{r['model']}").exists():
                health(phase="downloading_model", model=r["model"])
                subprocess.run([py, "-c", "from huggingface_hub import snapshot_download as s; "
                                f"s(repo_id={p['model_id']!r}, revision={p['revision']!r}, cache_dir={str(root / 'hf')!r}, "
                                "allow_patterns=['*.json','*.jinja','*.safetensors','*.txt','*.model','*.py'])"], check=True)
                idx = read(snap / "model.safetensors.index.json")
                assert all((snap / s).is_file() for s in set(idx["weight_map"].values()))
                (root / f"ready-{r['model']}").write_text(now())
            try:  # always run the newest runner code from the server
                (root / "worker.py.part").write_bytes(api.req("GET", "/pkg/worker.py"))
                os.replace(root / "worker.py.part", root / "worker.py")
            except Exception:
                pass
            health(phase="running", model=r["model"])
            with open(root / "runner.log", "ab") as lf:
                rc = subprocess.run([py, str(root / "worker.py"), "--run", "--root", str(root), "--model", r["model"],
                                     "--url", a.url, "--worker", a.worker], stdout=lf, stderr=subprocess.STDOUT).returncode
            if rc != 0:
                fails += 1
                tail = (root / "runner.log").read_bytes()[-3000:].decode(errors="replace")
                health(phase="runner_failed", returncode=rc, fails=fails, log_tail=tail)
                time.sleep(min(30 * fails, 300))  # keep retrying: a fixed runner is fetched from the server next time
            else:
                fails = 0
                if read(root / "run-status.json").get("finished") == "exhausted":  # others still finish leased jobs
                    health(phase="idle", model=r["model"])
                    time.sleep(300)
    except Exception as e:
        health(phase="failed", error=type(e).__name__ + ": " + str(e)[:300], tb=traceback.format_exc()[-1500:])
        while True:  # keep the failure visible
            time.sleep(60)
            health()


if __name__ == "__main__":
    main()
