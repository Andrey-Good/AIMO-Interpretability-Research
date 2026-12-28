"""Exp 41, submission: what the feature scripts take from the whole training corpus, fixed once from the 209 training tasks of a
network, so that the server computes the features of new tasks against the same reference -> solutions/geometry-final/corpus/<net>/:
  stats.npz   corpus mean / sd of the last-layer coordinates (project_last.py; DeepSeek: mu_ref / sd_ref of x7k-geom-aux)
  types6.npy  token types of the vocabulary (features.py AIMO_T6)
  calib.json  RQA thresholds and tube q95 of build_table.py (f209_calib.json of the training tables)
  axes.npz    slow axes of feats10.py (generalised eigenvectors of the corpus slow / total covariance)
  km.npz      centres of the k-means of graph14.py over the steps of all training tasks (K = 12 / 50 / 100 / 200)
  columns.json  for every raw column of the final models: the table file it is read from (first file, as screen19.load_tables)
usage: corpus41.py <net> [out_root]      (olmo / skywork / qwen: everything; deepseek: aux only)
       corpus41.py <net> columns          only columns.json again (after a new model version of the net in final_models.json; the
                                          union of the columns of all its versions, so that swapping the pkl needs nothing else)"""
import os, sys, json, glob, shutil, csv, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
B = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "lastlayer")
HUB = os.path.expanduser(r"~\.cache\huggingface\hub")
MID = {"olmo": "allenai/Olmo-3-7B-Think", "skywork": "Skywork/Skywork-OR1-Math-7B", "qwen": "Qwen/Qwen3.5-4B",
       "deepseek": "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"}


def tok_json(net):
    return glob.glob(os.path.join(HUB, "models--" + MID[net].replace("/", "--"), "snapshots", "*", "tokenizer.json"))[0]


def env_of(net):
    e = dict(os.environ, AIMO_INDEX=os.path.join(B, net + "-geom", "index.json"), AIMO_T6=os.path.join(B, net + "-types6.npy"),
             AIMO_TOK_JSON=tok_json(net), AIMO_LAYERS="36", AIMO_FINAL_FALLBACK="1", OMP_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
    return e


AXES = r'''
import sys, glob, os, numpy as np
sys.path.insert(0, sys.argv[1]); from multiprocessing import Pool
import feats10 as F
from scipy.linalg import eigh
if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(sys.argv[2], "g*.npz")))
    with Pool(8) as pool:
        mm = pool.map(F.mats, files)
    A = sum(cs / np.trace(ct) for ct, cs in mm) / len(mm); Bm = sum(ct / np.trace(ct) for ct, _ in mm) / len(mm)
    lam, V = eigh(A, Bm); lam, V = lam[::-1], V[:, ::-1]
    np.savez(sys.argv[3], lam=lam, V=V); print("axes", len(files), "tasks, slowest", np.round(lam[:3], 2))
'''

KM = r'''
import sys, glob, os, numpy as np
sys.path.insert(0, sys.argv[1])
import graph14 as G
from sklearn.cluster import MiniBatchKMeans
from joblib import Parallel, delayed
files = sorted(glob.glob(os.path.join(sys.argv[2], "g*.npz"))); R = G.rproj(np.load(files[0])["steps36"].shape[1])
data = Parallel(n_jobs=6)(delayed(G.load_steps)(f, R) for f in files); X = np.concatenate([d[0] for d in data])
out = {}
for K in G.KS:
    out["K%d" % K] = MiniBatchKMeans(K, batch_size=8192, n_init=3, random_state=0).fit(X).cluster_centers_
np.savez(sys.argv[3], **out); print("km", len(X), "steps")
'''


def columns(net):
    """raw column -> table file, as screen19.load_tables reads the training tables (sorted files, the first file wins)"""
    sys.path.insert(0, HERE); import screen19 as S19
    s = json.load(open(os.path.join(ROOT, "experiments", "geometry", "final-models", "final_models.json"), encoding="utf-8"))
    need = sorted({c for r in s[net].values() for c in r["raw_columns"] if not c.startswith("T: ")})
    where = {}
    for path in sorted(glob.glob(os.path.join(B, net + "-tab", "*.csv"))):
        table = os.path.basename(path)[:-4]
        if table not in S19.FILES:
            continue
        for c in next(csv.reader(open(path, encoding="utf-8"))):
            if c in need and c not in where and not S19.SKIP.search(c):
                where[c] = table + ".csv"
    miss = [c for c in need if c not in where]; assert not miss, miss
    return where


def main(net, out_root=os.path.join(ROOT, "solutions", "geometry-final", "corpus")):
    out = os.path.join(out_root, net); os.makedirs(out, exist_ok=True)
    if net == "deepseek":
        a = np.load(os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-geom-aux", "aux.npz"))
        np.savez(os.path.join(out, "stats.npz"), mu=a["mu_ref"].astype(np.float32), sd=a["sd_ref"].astype(np.float32))
        shutil.copy(os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-logits-top20", "types6.npy"), os.path.join(out, "types6.npy"))
        print("deepseek aux, types6"); return
    a = np.load(os.path.join(B, net + "-proj", "aux.npz")); np.savez(os.path.join(out, "stats.npz"), mu=a["mu"], sd=a["sd"])
    shutil.copy(os.path.join(B, net + "-types6.npy"), os.path.join(out, "types6.npy"))
    shutil.copy(os.path.join(B, net + "-tab", "f209_calib.json"), os.path.join(out, "calib.json"))
    G = os.path.join(B, net + "-geom"); py = sys.executable
    for code, name in ((AXES, "axes.npz"), (KM, "km.npz")):
        r = subprocess.run([py, "-c", code, HERE, G, os.path.join(out, name)], env=env_of(net), capture_output=True, text=True, encoding="utf-8")
        print(r.stdout.strip(), r.stderr.strip()[-500:])
    json.dump(columns(net), open(os.path.join(out, "columns.json"), "w"), indent=0)
    print(net, "->", out, sorted(os.listdir(out)))


if __name__ == "__main__":
    if sys.argv[2:3] == ["columns"]:
        f = os.path.join(ROOT, "solutions", "geometry-final", "corpus", sys.argv[1], "columns.json")
        json.dump(columns(sys.argv[1]), open(f, "w"), indent=0); print(sys.argv[1], "->", f)
    else:
        main(*sys.argv[1:])
