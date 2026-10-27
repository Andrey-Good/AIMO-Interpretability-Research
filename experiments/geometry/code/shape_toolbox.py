"""Exp 05 prep: few-number shape descriptors of a slow path, shown on synthetic paths; phase-surrogate check that R8 ignores shape.
usage: shape_toolbox.py <out_png> <real_npz>"""
import sys, os, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import _slow_ratio

rng = np.random.default_rng(0)
T, D, W, K = 16384, 256, 256, 8   # tokens, dims, block size of the slow path, kept slow directions


def smooth_noise(n, m=4):
    t = np.linspace(0, 1, n)
    return sum(rng.normal() * np.sin(np.pi * (j + 1) * t + rng.uniform(0, 2 * np.pi)) / (j + 1) for j in range(m))


def embed(X, slow_var=0.17, sigma=1 / 16):
    """Put a low-dim slow path into D dims (random rotation) and add fast token jitter."""
    X = X - X.mean(0); X = X * np.sqrt(slow_var / X.var(0).sum())
    Q = np.linalg.qr(rng.normal(size=(D, X.shape[1])))[0]
    return X @ Q.T + sigma * rng.normal(size=(T, D))


def phase_surrogate(P):
    """Same power spectrum in every coordinate (hence the same R_w), random phases -> shape destroyed."""
    F = np.fft.rfft(P - P.mean(0), axis=0)
    ph = np.exp(2j * np.pi * rng.uniform(size=F.shape)); ph[0] = 1
    return np.fft.irfft(F * ph, n=len(P), axis=0) + P.mean(0)


def describe(P):
    f = dict(R8=_slow_ratio(P, 8))
    B = len(P) // W; S = P[:B * W].reshape(B, W, -1).mean(1); S = S - S.mean(0)
    _, s, Vt = np.linalg.svd(S, full_matrices=False); ev = s ** 2
    f["pc1"] = ev[0] / ev.sum(); f["dims"] = ev.sum() ** 2 / (ev ** 2).sum()
    Z = S @ Vt[:K].T                                   # slow path in its top-K directions
    d = np.diff(Z, axis=0); L = np.linalg.norm(d, axis=1)
    f["straight"] = np.linalg.norm(Z[-1] - Z[0]) / L.sum()
    X0 = Z[:-1] - Z[0]; A = 0.5 * (X0.T @ d - d.T @ X0)  # Levy area: signed area swept in every plane
    ua, sa, _ = np.linalg.svd(A)
    f["turns"] = sa[0] / (np.pi * Z.var(0).sum())       # circle traversed n times -> n
    p2 = d @ ua[:, :2]; dth = np.diff(np.unwrap(np.arctan2(p2[:, 1], p2[:, 0])))
    f["coherence"] = abs(dth.sum()) / np.abs(dth).sum()  # 1 = always turning the same way, 0 = back and forth
    c = np.sum(d[1:] * d[:-1], 1) / (L[1:] * L[:-1]); f["turn_deg"] = float(np.degrees(np.mean(np.arccos(np.clip(c, -1, 1)))))
    vac = np.array([np.mean(np.sum(d[l:] * d[:-l], 1) / (L[l:] * L[:-l])) for l in range(1, min(16, len(d) - 2))])
    f["vacf"] = vac; f["vacf_zero"] = int(np.argmax(vac < 0) + 1) if (vac < 0).any() else None  # in blocks
    f["vacf_min"] = float(vac.min())
    n3 = len(Z) // 3; f["shrink"] = float(np.sqrt(Z[-n3:].var(0).sum() / Z[:n3].var(0).sum()))
    f["Z"] = Z; f["cumturn"] = np.r_[0, np.cumsum(dth)] / (2 * np.pi)
    return f


t = np.linspace(0, 1, T)
r = 1 - .85 * t; ph = 2 * np.pi * 5 * t
ou = np.zeros((T, 3))
for i in range(1, T):
    ou[i] = ou[i - 1] * (1 - 1 / 150) + rng.normal(size=3)
shapes = {"почти прямая": np.c_[t, .12 * smooth_noise(T), .08 * smooth_noise(T)],
          "спираль внутрь": np.c_[r * np.cos(ph), r * np.sin(ph), .15 * t],
          "метание туда-сюда": ou,
          "случайное блуждание (чистый шум\nво всех 256 измерениях) — тоже «дуга»": np.cumsum(rng.normal(size=(T, D)), 0)}
F = {k: describe(embed(X)) for k, X in shapes.items()}
for nm in ("почти прямая", "спираль внутрь"):
    F[nm + ": суррогат"] = describe(phase_surrogate(embed(shapes[nm])))
keys = ("R8", "straight", "dims", "pc1", "turns", "coherence", "turn_deg", "vacf_zero", "vacf_min", "shrink")
# real task (robust, g000): R8 before/after phase randomisation
z = np.load(sys.argv[2]); Pr = z["proj36"].astype(np.float32)[z["keep36"]]
F["реальная задача g000"] = describe(Pr); F["g000: суррогат (тот же R₈)"] = describe(phase_surrogate(Pr))
tab = {k.replace("\n", " "): {q: (round(float(v[q]), 3) if v[q] is not None else None) for q in keys} for k, v in F.items()}
for k, v in tab.items():
    print(f"{k:45s}", v)
json.dump(tab, open(os.path.splitext(sys.argv[1])[0] + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(2, 4, figsize=(17, 8.6), gridspec_kw=dict(hspace=.42, wspace=.28))
names = list(F)
for j, k in enumerate(names[:4]):
    Z = F[k]["Z"]; a = ax[0, j]
    a.plot(Z[:, 0], Z[:, 1], color="#bbb", lw=.8, zorder=1)
    a.scatter(Z[:, 0], Z[:, 1], c=np.arange(len(Z)), cmap="viridis", s=12, zorder=2)
    a.scatter(*Z[0, :2], marker="s", color="k", s=30, zorder=3); a.scatter(*Z[-1, :2], marker="*", color="#d0443e", s=120, zorder=3)
    f = F[k]; a.set_title(f"{k}\nR₈={f['R8']:.2f} прямота {f['straight']:.2f} обороты {f['turns']:.1f}\nсогласованность поворотов {f['coherence']:.2f} сжатие к концу {f['shrink']:.2f}", fontsize=9, loc="left")
    a.set_xticks([]); a.set_yticks([]); a.set_xlabel("главное направление 1"); a.set_ylabel("главное направление 2")
for j, k in enumerate(("реальная задача g000", "g000: суррогат (тот же R₈)")):
    Z = F[k]["Z"]; a = ax[1, j]; f = F[k]
    a.plot(Z[:, 0], Z[:, 1], color="#bbb", lw=.8); a.scatter(Z[:, 0], Z[:, 1], c=np.arange(len(Z)), cmap="viridis", s=12)
    a.scatter(*Z[0, :2], marker="s", color="k", s=30, zorder=3); a.scatter(*Z[-1, :2], marker="*", color="#d0443e", s=120, zorder=3)
    a.set_title(f"{k}\nR₈={f['R8']:.3f} размерность {f['dims']:.0f} обороты {f['turns']:.1f}\nсогласованность поворотов {f['coherence']:.2f} сжатие к концу {f['shrink']:.2f}", fontsize=9, loc="left")
    a.set_xticks([]); a.set_yticks([])
cols = {"почти прямая": "#3b7dd8", "спираль внутрь": "#d0443e", "метание туда-сюда": "#e0a030", names[3]: "#777", "реальная задача g000": "k"}
for k, cc in cols.items():
    ax[1, 2].plot(np.arange(1, len(F[k]["vacf"]) + 1), F[k]["vacf"], color=cc, label=k.split("\n")[0].split(" (")[0])
    ax[1, 3].plot(np.linspace(0, 1, len(F[k]["cumturn"])), F[k]["cumturn"], color=cc)
ax[1, 2].axhline(0, color="k", lw=.6); ax[1, 2].set_xlabel("через сколько блоков (по 256 токенов)"); ax[1, 2].set_title("«помнит ли путь, куда шёл»: сходство\nнаправления шага сейчас и через L блоков", fontsize=9, loc="left")
ax[1, 2].legend(fontsize=8, frameon=False)
ax[1, 3].axhline(0, color="k", lw=.6); ax[1, 3].set_xlabel("доля ответа"); ax[1, 3].set_ylabel("оборотов (со знаком)")
ax[1, 3].set_title("накопленный поворот в главной плоскости:\nспираль копит обороты, метание топчется у нуля", fontsize=9, loc="left")
fig.savefig(sys.argv[1], dpi=130, bbox_inches="tight"); print("saved")
