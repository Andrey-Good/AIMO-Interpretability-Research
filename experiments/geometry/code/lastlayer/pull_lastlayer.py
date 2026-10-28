"""Copy finished last-layer files from the Google Drive mount (G:) to the local disk, several files at a time, and keep doing it
while the Colab extraction is still writing new ones. Resumable: a file is copied again only if its size differs.
usage: pull_lastlayer.py <src_root> <dst_root> [models=qwen,skywork,olmo] [workers=4] [max_hours=6]"""
import os, shutil, sys, time
from concurrent.futures import ThreadPoolExecutor

src, dst = sys.argv[1], sys.argv[2]
models = (sys.argv[3] if len(sys.argv) > 3 else "qwen,skywork,olmo").split(",")
workers = int(sys.argv[4]) if len(sys.argv) > 4 else 4
max_hours = float(sys.argv[5]) if len(sys.argv) > 5 else 6
EXPECTED = {"qwen": 207, "skywork": 209, "olmo": 209}


def copy(a, b):
    """resumable: an internet drop or a DriveFS hiccup (Errno 22 on G:) mid-file continues from the bytes already copied"""
    size = os.path.getsize(a); part = b + ".part"
    for attempt in range(30):
        try:
            done = os.path.getsize(part) if os.path.exists(part) else 0
            with open(a, "rb") as fi, open(part, "ab") as fo:
                fi.seek(done)
                while True:
                    buf = fi.read(16 << 20)
                    if not buf:
                        break
                    fo.write(buf)
            if os.path.getsize(part) == size:
                os.replace(part, b)
                return size
            raise OSError("size mismatch %d != %d" % (os.path.getsize(part), size))
        except OSError as e:
            print(time.strftime("%H:%M:%S"), "retry", os.path.basename(a), attempt, e, flush=True)
            if "mismatch" in str(e):
                os.remove(part)
            time.sleep(min(10 * (attempt + 1), 120))
    return 0                                  # left for the next pass of the outer loop


t0 = time.time(); total = 0
while True:
    todo = []
    try:
        for m in models:
            os.makedirs(os.path.join(dst, m), exist_ok=True)
            for f in os.listdir(os.path.join(src, m)) if os.path.isdir(os.path.join(src, m)) else []:
                if not f.endswith(".npz") or " (" in f:      # Drive duplicates "x (1).npz" when two workers wrote one task
                    continue
                a, b = os.path.join(src, m, f), os.path.join(dst, m, f)
                if not os.path.exists(b) or os.path.getsize(b) != os.path.getsize(a):
                    todo.append((a, b))
    except OSError as e:                      # Drive not reachable right now: try again later
        print(time.strftime("%H:%M:%S"), "listing failed, waiting:", e, flush=True); time.sleep(60); continue
    if todo:
        t1 = time.time()
        with ThreadPoolExecutor(workers) as ex:
            got = sum(ex.map(lambda ab: copy(*ab), todo))
        total += got
        print(time.strftime("%H:%M:%S"), "copied %d files %.2f GB in %.0fs (%.1f MB/s) | total %.1f GB" %
              (len(todo), got / 1e9, time.time() - t1, got / 1e6 / max(time.time() - t1, 1e-3), total / 1e9), flush=True)
    have = {m: len([f for f in os.listdir(os.path.join(dst, m)) if f.endswith(".npz") and " (" not in f]) for m in models}
    print(time.strftime("%H:%M:%S"), "local:", have, flush=True)
    if all(have[m] >= EXPECTED[m] for m in models) or time.time() - t0 > max_hours * 3600:
        break
    time.sleep(120)
print("DONE", have, "%.1f GB" % (total / 1e9))
