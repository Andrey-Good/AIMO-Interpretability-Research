"""Loopback job server for the multi-model label runs (exposed only through a cloudflared quick tunnel).

Jobs are leased dynamically: a worker asks for work for the model assigned to it in receiver-private.json
("assign": {"w2": "skywork", ...}; re-read on every request, so models can be switched without touching notebooks).

GET  /pkg/<file>            package file (bearer auth); /pkg/worker.py is the notebook worker
GET  /lease?n=K&fresh=0|1   -> {"model", "protocol", "jobs": [{"job", "case"}]}; fresh=1 first returns this worker's
                            unfinished leases (worker restarted); leases of workers silent for 20 min are released
POST /answer                body = answer JSON, header X-Sha256; stored idempotently as out/<model>/<worker>/<lid>.answer.json
POST /health                worker status JSON -> status/<worker>.json
GET  /published             -> {"published": n} answers stored from this worker (all models)
GET  /enroll?worker&nonce   pairing (same as the DeepSeek receiver)
"""
import hashlib
import hmac
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG_PATH = HERE / "receiver-private.json"
CFG = json.loads(CFG_PATH.read_text())  # {"port", "tokens": {w: token}, "assign": {w: model}}
OUT = HERE / "answers"
STATUS = HERE / "status"
PKG = HERE / "pkg"
LOCK = threading.Lock()
CONDS = {c["condition_id"]: c for c in json.loads((HERE / "conditions.json").read_text(encoding="utf-8"))}
JOBS, PROTO, DONE, LEASE = {}, {}, set(), {}  # model -> {lid: job}; model -> (sha, dict); lids answered; lid -> (worker, t)
LEASE_TTL = 20 * 60
OUT.mkdir(exist_ok=True)
STATUS.mkdir(exist_ok=True)
for f in OUT.glob("*/*/*.answer.json"):
    DONE.add(f.name[:-12])


def log(msg):
    with open(HERE / "receiver.log", "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%dT%H:%M:%S ") + msg + "\n")


def jobs(model):
    """Jobs of a model, reloaded when jobs-<model>.json changes (build.py add appends)."""
    p = HERE / f"jobs-{model}.json"
    m = p.stat().st_mtime
    if JOBS.get(model, (None,))[0] != m:
        lst = json.loads(p.read_text())
        JOBS[model] = (m, {j["logical_id"]: j for j in lst}, [j["logical_id"] for j in lst])
        b = (HERE / f"protocol-{model}.json").read_bytes()
        PROTO[model] = (hashlib.sha256(b).hexdigest(), json.loads(b))
    return JOBS[model]


def last_seen(w):
    p = STATUS / f"{w}.json"
    return p.stat().st_mtime if p.exists() else 0


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def worker(self):
        w = self.headers.get("X-Worker", "")
        tok = CFG["tokens"].get(w)
        if not tok or not hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + tok):
            self.reply(403, {"error": "auth"})
            return None
        return w

    def reply(self, code, obj=None, raw=None):
        body = raw if raw is not None else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/octet-stream" if raw is not None else "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def query(self):
        return dict(x.split("=", 1) for x in self.path.split("?", 1)[1].split("&") if "=" in x) if "?" in self.path else {}

    def enroll(self):
        q = self.query()
        w, nonce = q.get("worker", ""), q.get("nonce", "")
        if w not in CFG["tokens"] or not (16 <= len(nonce) <= 64) or not nonce.isalnum():
            return self.reply(400, {"error": "bad"})
        (HERE / "enroll-pending").mkdir(exist_ok=True)
        (HERE / "enroll-pending" / f"{w}.json").write_text(json.dumps({"worker": w, "nonce": nonce, "at": time.time()}))
        appr = HERE / "enroll-approved.json"
        if appr.exists() and json.loads(appr.read_text()).get(w) == nonce:
            log(f"ENROLL-RELEASE {w}")
            return self.reply(200, {"approved": True, "token": CFG["tokens"][w]})
        return self.reply(200, {"approved": False})

    def lease(self, w):
        q = self.query()
        n, fresh = min(int(q.get("n", "1")), 512), q.get("fresh") == "1"
        prio = json.loads(CFG_PATH.read_text()).get("assign", {}).get(w) or []
        prio = [prio] if isinstance(prio, str) else prio
        with LOCK:
            now = time.time()
            model = None  # first model in this worker's priority list that still has unleased work
            for m in prio:
                if any(lid not in DONE and (lid not in LEASE or now - last_seen(LEASE[lid][0]) > LEASE_TTL or LEASE[lid][0] == w)
                       for lid in jobs(m)[2]):
                    model = m
                    break
            if model is None:
                return self.reply(200, {"model": None, "jobs": [], "remaining": 0})
            _, byid, order = jobs(model)
            for lid, (ow, t) in list(LEASE.items()):  # release leases of silent workers and of this worker's old model
                if lid in DONE or (ow != w and now - last_seen(ow) > LEASE_TTL) or (ow == w and lid not in byid):
                    del LEASE[lid]
            out = [lid for lid, (ow, _) in LEASE.items() if fresh and ow == w]
            for lid in order:
                if len(out) >= n:
                    break
                if lid not in DONE and lid not in LEASE:
                    out.append(lid)
            for lid in out:
                LEASE[lid] = (w, now)
            remaining = sum(1 for lid in order if lid not in DONE)
        log(f"LEASE {w} {model} {len(out)} remaining={remaining}")
        self.reply(200, {"model": model, "protocol": PROTO[model][1], "protocol_sha256": PROTO[model][0], "remaining": remaining,
                         "jobs": [{"job": byid[l], "case": CONDS[byid[l]["condition_id"]]} for l in out]})

    def do_GET(self):
        if self.path.startswith("/enroll?"):
            return self.enroll()
        if self.path == "/bootstrap/worker.py":
            return self.reply(200, raw=(PKG / "worker.py").read_bytes())
        w = self.worker()
        if not w:
            return
        if self.path.startswith("/pkg/"):
            name = self.path[5:]
            p = PKG / name
            if "/" in name or "\\" in name or not p.is_file():
                return self.reply(404, {"error": "nofile"})
            return self.reply(200, raw=p.read_bytes())
        if self.path.startswith("/lease"):
            return self.lease(w)
        if self.path == "/published":
            return self.reply(200, {"published": sum(1 for _ in OUT.glob(f"*/{w}/*.answer.json"))})
        self.reply(404, {"error": "path"})

    def do_POST(self):
        w = self.worker()
        if not w:
            return
        n = int(self.headers.get("Content-Length", "0"))
        if n > 64 << 20:
            return self.reply(413, {"error": "size"})
        body = self.rfile.read(n)
        if self.path == "/health":
            try:
                st = json.loads(body)
            except ValueError:
                return self.reply(400, {"error": "json"})
            st["_received_unix"] = time.time()
            (STATUS / f"{w}.json").write_text(json.dumps(st))
            return self.reply(200, {"ok": True})
        if self.path == "/answer":
            if hashlib.sha256(body).hexdigest() != self.headers.get("X-Sha256"):
                return self.reply(400, {"error": "sha"})
            try:
                v = json.loads(body)
                model, lid = v["job"]["model"], v["logical_id"]
                with LOCK:
                    _, byid, _ = jobs(model)
            except (ValueError, KeyError, FileNotFoundError):
                return self.reply(400, {"error": "json"})
            if byid.get(lid) != v["job"] or v.get("protocol_sha256") != PROTO[model][0] or v.get("technical_answer_complete") is not True:
                log(f"REJECT {w} {lid[:12]}")
                return self.reply(422, {"error": "not_allowed"})
            d = OUT / model / w
            d.mkdir(parents=True, exist_ok=True)
            with LOCK:
                if lid in DONE:  # duplicate (re-leased after a restart): keep the first copy
                    return self.reply(200, {"ok": True, "duplicate": True})
                tmp = d / f"{lid}.tmp"
                tmp.write_bytes(body)
                os.replace(tmp, d / f"{lid}.answer.json")
                DONE.add(lid)
                LEASE.pop(lid, None)
            log(f"ACCEPT {w} {model} {lid[:12]} {v.get('stop_reason')} {v.get('n_generated_tokens')}")
            return self.reply(200, {"ok": True})
        self.reply(404, {"error": "path"})


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", CFG["port"]), H)
    log(f"START port={CFG['port']} pid={os.getpid()}")
    print("listening", CFG["port"], flush=True)
    srv.serve_forever()
