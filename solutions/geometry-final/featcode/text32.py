"""Exp 32, new label-free features: what kind of problem and what kind of answer (none of them were in exps 19-31).
Why: 10 of the 12 Olmo-fragile tasks (.20) are easy MATH-style problems, five of them about decimals or money (adding or converting
decimals, currencies), and the organizers' perturbations include
'domain' (the same numbers become kg / m / scores) and 'distract'. So the form of the problem and of the answer may decide how
easily a variant breaks the grading. The idea came from looking at Olmo's own fragile tasks, so it is checked first on the other
models' fragile tasks that are NOT Olmo-fragile (and not copies of them), see text32_check.json.
Problem (same text for every model, texts of the original problems):
  pq_n_decimal / pq_has_decimal - numbers with a decimal point; pq_asks_decimal - the word 'decimal'; pq_money - dollars, cents,
  lire, euros, price, cost, pay, money, bank, $<digit>; pq_units - kg, g, m, km, cm, mile, hour, minute, second, inch, foot, pound,
  ...; pq_percent; pq_fraction - \\frac or a/b; pq_express - 'express' / 'write ... as' / 'in simplest' / 'common fraction' /
  'nearest' / 'round'; pq_howmany - 'how many'; pq_words - letters share of the characters (words vs formulas); pq_sent - sentences.
Answer (each model's own final answer, last \\boxed{} or the fallback of feats10.final_of):
  pa_found; pa_int - an integer; pa_dot - a decimal point; pa_frac - a fraction; pa_neg; pa_latex - other LaTeX (sqrt, pi, ...);
  pa_text - letters in the answer (units, words); pa_len - characters; pa_nboxed - how many \\boxed{}; pa_boxed_distinct.
usage: text32.py <out_dir>    -> text32_<model>.csv for olmo, deepseek, qwen, skywork"""
import os
os.environ.setdefault("AIMO_FINAL_FALLBACK", "1")
import csv, glob, json, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feats10 import boxed_all, final_of, norm

TEXTS = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "lastlayer", "texts.json")
LOGITS = {"olmo": os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "lastlayer", "olmo-logits"), "qwen": os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "lastlayer", "qwen-logits"),
          "skywork": os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "lastlayer", "skywork-logits"), "deepseek": os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-logits-top20")}
DEC = re.compile(r"(?<![\d.])\d+\.\d+(?![\d.])")
MONEY = re.compile(r"\b(dollars?|cents?|lire|liras?|euros?|pounds sterling|yen|price|prices|cost|costs|pay|paid|money|bank|"
                   r"budget|wage|salary|profit|discount|tax)\b|\\?\$\s?\d", re.I)
UNITS = re.compile(r"\b(kg|kilograms?|grams?|g|m|meters?|metres?|km|kilometers?|cm|mm|miles?|hours?|minutes?|seconds?|inch(es)?|"
                   r"feet|foot|ft|pounds?|lbs?|ounces?|oz|liters?|litres?|gallons?|mph|degrees?|yards?)\b", re.I)
EXPRESS = re.compile(r"\bexpress\b|\bwrite\b[^.?]{0,40}\bas\b|\bin simplest\b|\bcommon fraction\b|\bnearest\b|\bround(ed)?\b|"
                     r"\bin terms of\b|\bradical form\b", re.I)


def problem_feats(p):
    f = {}
    nd = len(DEC.findall(p)); f["pq_n_decimal"] = nd; f["pq_has_decimal"] = int(nd > 0)
    f["pq_asks_decimal"] = int(bool(re.search(r"\bdecimal", p, re.I)))
    f["pq_money"] = int(bool(MONEY.search(p))); f["pq_units"] = int(bool(UNITS.search(re.sub(r"\$[^$]*\$", " ", p))))
    f["pq_percent"] = int("%" in p or bool(re.search(r"\bpercent", p, re.I)))
    f["pq_fraction"] = int("\\frac" in p or bool(re.search(r"\d\s*/\s*\d", p)))
    f["pq_express"] = int(bool(EXPRESS.search(p))); f["pq_howmany"] = int(bool(re.search(r"\bhow many\b", p, re.I)))
    f["pq_words"] = sum(ch.isalpha() for ch in re.sub(r"\\[a-zA-Z]+", "", p)) / max(len(p), 1)
    f["pq_sent"] = len(re.findall(r"[.?!](\s|$)", p))
    return f


def answer_feats(text):
    f = {}; fin = final_of(text or ""); bx = boxed_all(text or "")
    f["pa_found"] = int(bool(fin)); a = fin or ""
    f["pa_int"] = int(bool(re.fullmatch(r"-?\d+", a.replace(",", "")))) if fin else np.nan
    f["pa_dot"] = int(bool(re.search(r"\d\.\d", a))) if fin else np.nan
    f["pa_frac"] = int("\\frac" in a or bool(re.search(r"\d/\d", a))) if fin else np.nan
    f["pa_neg"] = int(a.startswith("-")) if fin else np.nan
    rest = re.sub(r"\\(frac|dfrac|tfrac|left|right|cdot|times)", "", a)
    f["pa_latex"] = int("\\" in rest) if fin else np.nan
    f["pa_text"] = int(bool(re.search(r"[a-zA-Z]{2,}", re.sub(r"\\[a-zA-Z]+", "", a)))) if fin else np.nan
    f["pa_len"] = len(a) if fin else np.nan
    f["pa_nboxed"] = len(bx); f["pa_boxed_distinct"] = len(set(norm(b[1]) for b in bx))
    return f


def main(out):
    os.makedirs(out, exist_ok=True); T = json.load(open(TEXTS, encoding="utf-8"))
    for m, d in LOGITS.items():
        rows = {}
        for p in sorted(glob.glob(os.path.join(d, "t*.npz"))):
            meta = json.loads(str(np.load(p, allow_pickle=True)["meta"])); tid = meta["task_id"]
            if tid not in T:
                continue
            r = {"task_id": tid}; r.update(problem_feats(T[tid])); r.update(answer_feats(meta.get("generated_text", "")))
            rows[tid] = r
        keys = list(next(iter(rows.values())))
        with open(os.path.join(out, "text32_%s.csv" % m), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows[t] for t in sorted(rows))
        A = {k: np.nanmean([float(r[k]) for r in rows.values()]) for k in keys[1:]}
        print(m, len(rows), "tasks;", " ".join("%s %.2f" % (k, v) for k, v in A.items()), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
