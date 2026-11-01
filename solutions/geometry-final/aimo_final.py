"""The final models of exp 41 as plain objects: raw feature values of new tasks -> P(nonrobust) -> True (robust) / False.
Standalone (numpy, scipy, scikit-learn), so that it can sit next to solution.py in a submission ZIP; the pickles in this folder
refer to these classes as aimo_final.*.

Raw features: a dict {column name: array over tasks}; a missing column or a nan value is treated as in training (median for the
logistic regression of Qwen, normal score 0 for the sums and for the parts of Skywork's sum3, the boosting's own missing branch for
DeepSeek).
Answer: False (nonrobust) when the calibrated P(nonrobust) > prior, the share of .20 nonrobust among the training tasks; this is the
balanced decision (the 'platt' rule of exp 41): right for a test that is about half robust, half nonrobust."""
import warnings
import numpy as np
from scipy.stats import norm


def midq(ref, x):
    """mid-rank quantile of x among the sorted training values ref (= rankdata / (n + 1) on the training tasks); nan stays nan"""
    x = np.asarray(x, float); lo = np.searchsorted(ref, x, "left"); hi = np.searchsorted(ref, x, "right")
    return np.where(np.isfinite(x), (lo + (hi - lo + 1) / 2.0) / (len(ref) + 1), np.nan)


def nsc(ref, x):
    return norm.ppf(midq(ref, x))


class Input:
    """one candidate of the pool as a function of raw columns: R single, E U-shape, C group mean, T problem / answer text
    (the same transforms as olmo32.candidates: normal scores against the 209 training tasks, missing = 0)"""
    def __init__(self, name, kind, cols, signs, raw):
        self.name, self.kind, self.cols, self.signs = name, kind, list(cols), np.asarray(signs, float)
        fin = lambda v: np.sort(v[np.isfinite(v)])
        self.ref = [fin(np.asarray(r, float)) for r in raw]
        if kind == "E":
            self.refE = fin(np.abs(midq(self.ref[0], raw[0]) - 0.5))
        if kind == "C":
            self.refC = fin(self._cmean(raw))

    def _cmean(self, raw):
        Z = np.vstack([nsc(r, v) for r, v in zip(self.ref, raw)]) * self.signs[:, None]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.nanmean(Z, 0)

    def __call__(self, raw):
        if self.kind == "E":
            z = nsc(self.refE, np.abs(midq(self.ref[0], raw[0]) - 0.5))
        elif self.kind == "C":
            z = nsc(self.refC, self._cmean(raw))
        else:
            z = nsc(self.ref[0], raw[0])
        return np.nan_to_num(z)


class SumCore:
    """Olmo / Skywork: a weighted sum of standardised parts; a part = intercept + sum of coef x normal score of an input"""
    def __init__(self, inputs, parts):
        self.inputs, self.parts = inputs, parts           # parts: [dict(key, weight, terms [(input, coef)], b, mu, sd)]

    def raw_columns(self):
        return sorted({c for p in self.parts for nm, _ in p["terms"] for c in self.inputs[nm].cols})

    def part_values(self, raw):
        n = len(next(iter(raw.values())))
        used = {nm for p in self.parts for nm, _ in p["terms"]}
        Z = {nm: self.inputs[nm]([np.asarray(raw.get(c, np.full(n, np.nan)), float) for c in self.inputs[nm].cols]) for nm in used}
        return {p["key"]: p["b"] + sum(c * Z[nm] for nm, c in p["terms"]) for p in self.parts}

    def score(self, raw):
        v = self.part_values(raw)
        return sum(p["weight"] * (v[p["key"]] - p["mu"]) / p["sd"] for p in self.parts)


class BoostCore:
    """DeepSeek: 8 boostings of depth 2, one per offset of R8, each on [R8 at its offset, moment]; score = logit of the mean"""
    def __init__(self, models, r8_cols, moment_col):
        self.models, self.r8_cols, self.moment_col = models, list(r8_cols), moment_col

    def raw_columns(self):
        return self.r8_cols + [self.moment_col]

    def score(self, raw):
        n = len(next(iter(raw.values()))); g = lambda c: np.asarray(raw.get(c, np.full(n, np.nan)), float)
        p = np.mean([m.predict_proba(np.c_[g(c), g(self.moment_col)])[:, 1] for c, m in zip(self.r8_cols, self.models)], 0)
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))


class LRCore:
    """Qwen: median imputation, quantile normal scores (clipped at 4), L2 logistic regression (qwen_model.Model)"""
    def __init__(self, cols):
        self.cols = list(cols)

    def fit(self, X, y, w=None):
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import QuantileTransformer
        from sklearn.linear_model import LogisticRegression
        w = np.ones(len(y)) if w is None else w
        self.imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(X)
        self.qt = QuantileTransformer(n_quantiles=min(100, len(X)), output_distribution="normal").fit(self.imp.transform(X))
        Z = self._z(X); n = len(Z)
        self.lr = LogisticRegression(C=1.0, max_iter=5000).fit(np.vstack([Z, Z]), np.r_[np.ones(n), np.zeros(n)], sample_weight=np.r_[y * w, (1 - y) * w])
        return self

    def _z(self, X):
        return np.clip(self.qt.transform(self.imp.transform(X)), -4, 4)

    def raw_columns(self):
        return list(self.cols)

    def score(self, raw):
        n = len(next(iter(raw.values())))
        X = np.column_stack([np.asarray(raw.get(c, np.full(n, np.nan)), float) for c in self.cols])
        p = np.clip(self.lr.predict_proba(self._z(X))[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))


class ModelSumCore:
    """Skywork sum3 (exp 42): a weighted sum of standardised scores of small models; every model reads normal scores of the network's
    own raw columns (Input), the models were fitted on other networks' rows. A part: dict(key, kind, inputs [input names], weight, mu, sd)
      boost  models: one boosting per input but the last, each on [that input, the last input]; score = logit of the mean probability
      lr     model: a fitted LogisticRegression on the inputs; score = its decision function
      zsum   coef, zmu, zsd (one per input); score = sum of coef x (normal score - zmu) / zsd"""
    def __init__(self, inputs, parts):
        self.inputs, self.parts = inputs, parts

    def raw_columns(self):
        return sorted({c for p in self.parts for nm in p["inputs"] for c in self.inputs[nm].cols})

    def part_values(self, raw):
        n = len(next(iter(raw.values())))
        used = {nm for p in self.parts for nm in p["inputs"]}
        Z = {nm: self.inputs[nm]([np.asarray(raw.get(c, np.full(n, np.nan)), float) for c in self.inputs[nm].cols]) for nm in used}
        out = {}
        for p in self.parts:
            X = np.column_stack([Z[nm] for nm in p["inputs"]])
            if p["kind"] == "boost":
                q = np.mean([m.predict_proba(np.c_[X[:, s], X[:, -1]])[:, 1] for s, m in enumerate(p["models"])], 0)
                out[p["key"]] = np.log(np.clip(q, 1e-6, 1) / np.clip(1 - q, 1e-6, 1))
            elif p["kind"] == "lr":
                out[p["key"]] = p["model"].decision_function(X)
            else:
                out[p["key"]] = sum(c * (X[:, j] - m) / s for j, (c, m, s) in enumerate(zip(p["coef"], p["zmu"], p["zsd"])))
        return out

    def score(self, raw):
        v = self.part_values(raw)
        return sum(p["weight"] * (v[p["key"]] - p["mu"]) / p["sd"] for p in self.parts)


class Final:
    """core score -> z over the training tasks -> 1-D logistic calibration on the .20 labels -> P(nonrobust) -> answer"""
    def __init__(self, network, model_id, version, core, zmu, zsd, calib, prior, info=None):
        self.network, self.model_id, self.version, self.core = network, model_id, version, core
        self.zmu, self.zsd, self.calib, self.prior, self.info = zmu, zsd, calib, prior, info or {}

    def raw_columns(self):
        return self.core.raw_columns()

    def z(self, raw):
        return (self.core.score(raw) - self.zmu) / self.zsd

    def proba(self, raw):
        a, b = self.calib
        return 1 / (1 + np.exp(-(a + b * self.z(raw))))

    def is_robust(self, raw, prior=None):
        """True = robust; prior: another threshold on P(nonrobust) (default: the training share of .20 nonrobust)"""
        return [bool(v) for v in self.proba(raw) <= (self.prior if prior is None else prior)]
