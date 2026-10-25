import time
import numpy as np
rng = np.random.default_rng(0)
D = 4096
def cos_lag(X, s):
    a = X[2*s:] - X[s:-s]
    b = X[s:-s] - X[:-2*s]
    return float(np.mean(np.sum(a*b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))))

def msd(X, s):
    return float(np.mean(np.sum((X[s:] - X[:-s])**2, 1)))

def straightness(X):
    return float(np.linalg.norm(X[-1] - X[0]) / np.sum(np.linalg.norm(np.diff(X, axis=0), axis=1)))

def smooth_curve(T, D, speed, rng, k=6):
    # smooth random curve: random directions blended with slow sinusoids
    U = np.linalg.qr(rng.standard_normal((D, k)))[0]
    t = np.arange(T)[:, None]
    freqs = rng.uniform(0.2, 1.5, k) * 2*np.pi / T
    phases = rng.uniform(0, 2*np.pi, k)
    coords = np.sin(t*freqs + phases) / freqs  # integral-like, smooth
    c = coords @ U.T
    step = np.linalg.norm(np.diff(c, axis=0), axis=1).mean()
    return c * (speed / step)

T = 4000
models = {
    "jitter (iid around a point)": rng.standard_normal((T, D)),
    "random walk": np.cumsum(rng.standard_normal((T, D)), 0),
    "smooth directed curve": smooth_curve(T, D, 1.0, rng),
    "curve + jitter (tube)": smooth_curve(T, D, 1.0, rng) + 0.05*rng.standard_normal((T, D)),
}
lags = (1, 4, 16, 64, 256)
print("\n=== (b) mean cos between consecutive displacements at lag s (d=4096) ===")
print("model".ljust(30), " ".join(f"s={s:<5d}" for s in lags))
for name, X in models.items():
    print(name.ljust(30), " ".join(f"{cos_lag(X, s):+.2f}  " for s in lags))

print("\n=== (c) MSD exponent alpha = dlog MSD / dlog s ===")
pairs = ((1, 4), (16, 64), (256, 1024))
print("model".ljust(30), " ".join(f"{a}->{b}".ljust(9) for a, b in pairs))
for name, X in models.items():
    al = [np.log(msd(X, b)/msd(X, a))/np.log(b/a) for a, b in pairs]
    print(name.ljust(30), " ".join(f"{x:+.2f}".ljust(9) for x in al))

print("\n=== (d) straightness S = |end-start| / path length vs number of steps K ===")
for name, gen in (("random walk", lambda K: np.cumsum(rng.standard_normal((K, 512)), 0)),
                  ("jitter around point", lambda K: rng.standard_normal((K, 512))),
                  ("curve + jitter", lambda K: smooth_curve(K, 512, 1.0, rng) + 0.05*rng.standard_normal((K, 512)))):
    print(name.ljust(22), "  ".join(f"K={K}: {straightness(gen(K)):.4f}" for K in (1000, 6000, 20000)))

print("\n=== (e) effective dimension of the SAME process vs number of points T ===")
lam = 1.0 / np.arange(1, D + 1)  # power-law spectrum like real representations
for T in (128, 512, 2048, 4096):
    X = rng.standard_normal((T, D)) * np.sqrt(lam)
    X = X - X.mean(0)
    s = np.linalg.svd(X, compute_uv=False)**2
    cum = np.cumsum(s) / s.sum()
    d95 = int(np.searchsorted(cum, 0.95) + 1)
    pr = s.sum()**2 / np.sum(s**2)
    print(f"T={T:5d}: d_0.95 = {d95:5d}   participation ratio = {pr:6.1f}")
