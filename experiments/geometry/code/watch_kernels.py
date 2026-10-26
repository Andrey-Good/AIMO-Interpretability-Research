"""Detached watcher: poll x7k-geom-k01..k08, download finished outputs into A:/Datasets/AIMO/x7k-geom,
re-push a kernel that ended in ERROR (at most 2 retries). Status -> A:/Datasets/AIMO/x7k-geom-kernels/watch.json"""
import glob, json, os, shutil, subprocess, time

K = r"A:\Datasets\AIMO\x7k-geom-kernels"; G = r"A:\Datasets\AIMO\x7k-geom"
KS = [f"{k:02d}" for k in range(1, 9)]
state = {k: dict(status="?", retries=0, fetched=False) for k in KS}
for k in ("02",):
    state[k]["fetched"] = True


def kag(*args, cwd=None, timeout=1800):
    r = subprocess.run(["uvx", "kaggle", *args], capture_output=True, text=True, cwd=cwd or os.path.expanduser("~"), timeout=timeout)
    return (r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout + r.stderr).strip() else ""


while True:
    for k in KS:
        s = state[k]
        if s["fetched"]:
            continue
        try:
            st = kag("kernels", "status", f"urakovandrey/x7k-geom-k{k}", timeout=120)
        except Exception as e:
            st = repr(e)
        s["status"] = st
        if "COMPLETE" in st:
            d = os.path.join(K, f"k{k}out")
            shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
            try:
                kag("kernels", "output", f"urakovandrey/x7k-geom-k{k}", "-p", d, timeout=3600)
            except Exception as e:
                s["status"] = "download failed " + repr(e); continue
            fs = glob.glob(os.path.join(d, "out", "g*.npz"))
            for f in fs:
                shutil.copy2(f, G)
            s["fetched"] = True; s["n_files"] = len(fs)
        elif "ERROR" in st and s["retries"] < 2:
            s["retries"] += 1
            s["push"] = kag("kernels", "push", "-p", ".", cwd=os.path.join(K, f"k{k}"), timeout=600)
    json.dump(dict(time=time.ctime(), state=state, n_tasks=len(glob.glob(os.path.join(G, "g*.npz")))),
              open(os.path.join(K, "watch.json"), "w"), indent=1)
    if all(state[k]["fetched"] or ("ERROR" in state[k]["status"] and state[k]["retries"] >= 2) for k in KS):
        break
    time.sleep(120)
