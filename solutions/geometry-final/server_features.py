"""Raw features of new problems for the final models. NOT IMPLEMENTED: every problem is returned as missing (the solution answers False).

What it has to do for each network, to give the features the models were trained on (experiments/geometry/final-models/README.md):
  1. generate the reasoning as in the training corpus and keep the output of the last decoder block (before the final norm) of every
     generated token:
       DeepSeek  x7k: sampling, temperature 1.0, top_k 40, top_p 0.95, up to 100 000 new tokens (docs/X7K_ACTIVATIONS_RU.md);
       Olmo, Skywork  the Molab run of 07.10 (sampled with a fixed seed; settings in its case-final json, not in this repository);
       Qwen  the teammate's collector (records with generated_text);
  2. z = (x - corpus mu) / sd over the generated tokens, proj = z @ randn(H, 256, generator seed 12345) / 16, keep = norm <= 10 x the
     task's median norm (geom_lib.py, lastlayer/project_last.py; mu, sd from each corpus' aux.npz);
  3. the feature scripts of the tables (lastlayer/to_geom.py -> g npz -> the f*.py scripts and feats_other.py) for model.raw_columns().
The whole prediction run has 3600 s for all networks and problems (one RTX PRO 6000, 96 GB; transformers 5.13, no vLLM)."""
import numpy as np


def extract(net, model_id, problems, columns, deadline):
    """-> ({column: values over the problems, nan where missing}, [True where the problem's features were computed])"""
    n = len(problems)
    return {c: np.full(n, np.nan) for c in columns}, [False] * n
