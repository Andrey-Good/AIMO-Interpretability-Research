# Fragility to Rewording from a Single Run

Code, labels and result tables for the paper **"Fragility to Rewording from a Single Run: What the State Path of a
Reasoning Model Shows"** (M. Gordeev, A. Chesnokov, A. Urakov, I. Lyaptsev, S. Levashov), written for the
[AIMO Interpretability Challenge](https://github.com/aimo-interp/getting-started).

A reasoning model may solve a math problem as stated and fail on an equivalent rewording. We call such a problem
*fragile* and ask whether fragility is visible in one run of the model on the original problem. We test this on 209
problems and four open models: DeepSeek-R1-0528-Qwen3-8B, Qwen3.5-4B, Skywork-OR1-Math-7B and Olmo-3-7B-Think.

The paper is in [`docs/paper`](docs/paper): `main_en.tex` (English) and `main.tex` (Russian).

## Main results

- **DeepSeek has a signal.** The slow-variance ratio R₈ of the last-layer state path gives AUC 0.897, against 0.708
  for answer length (p = 0.0005 after correction for the search over 550 features).
- **The answer moment separates fragile problems among those with high R₈** (AUC 0.87 on 44 problems). It is the
  relative position at which the final answer first appears in the reasoning.
- **The final DeepSeek model** reaches leave-one-out AUC 0.928, but its inputs were chosen on the same problems.
  Repeating the search inside every step gives 0.842 [0.753; 0.923].
- **Transfer is not established.** On the other three models the answer moment points in the same direction (AUC 0.83,
  0.73 and 0.68), but no p-value is below 0.05 after Holm correction. R₈ computed on their own states does not work.
- **With 5 to 10 fragile problems per model, feature search cannot be told apart from noise**: the same search on
  permuted labels does as well.

There is no independent test on new problems, and all results are correlational.

## Check the numbers

This needs only Python and numpy, and no GPU, model weights or downloads:

```bash
pip install numpy
python reproduce.py
```

The script compares 41 numbers with the paper. It recomputes most of them from the per-problem tables in this
repository, and marks as `stored` those it only reads from the saved result of a longer run.

## Where each result comes from

Folders are in [`experiments/geometry`](experiments/geometry) unless stated otherwise; shared scripts are in
[`experiments/geometry/code`](experiments/geometry/code). Each folder has a `README.md` with the protocol and results.

| Paper | Experiments |
|---|---|
| Section 2, App. A: labels and variant audit | [`experiments/labels`](experiments/labels), `34`, `35`, `55` |
| Section 3, App. B: five feature families, R₈ | `01`, `03`, `53`, `54` |
| Section 3, App. B: risk zone and answer moment | `10`, `11`, `13`, `53`, `57` |
| Section 3, App. B: what did not work | [`experiments/logits`](experiments/logits), `05`, `07`, `08`, `09`, `14`, `17`, `54` |
| App. B: token choice, model types, block shifts | `12`, `15`, `16`, `54` |
| App. B: prediction from the first K tokens | `46` |
| Section 4, App. C: other models | `19`–`23`, `26`–`28`, `30`–`34`, `42`–`45`, `55` |
| Section 5, App. D: noise ceiling and nested search | `37`–`40`, `42` |
| Table 5: final models | `41`, `56`, [`solutions/geometry-final`](solutions/geometry-final) |
| Figures 1 and 4 | `57`; Figures 2 and 3: `58` |

Not used in the paper but kept: `48` and `56` compare our labels with the official labels of the competition.

## Run the full pipeline

```bash
uv sync
export AIMO_DATA=/path/to/data
```

Scripts look for activations and feature tables under `AIMO_DATA` (default `./aimo-data`). The main steps are:

1. **Activations.** Those of DeepSeek on all 209 problems are public on Kaggle (30 parts, 2.33 TB). The format is
   described in [`docs/X7K_ACTIVATIONS_RU.md`](docs/X7K_ACTIVATIONS_RU.md) (in Russian), the reader is
   [`scripts/x7k.py`](scripts/x7k.py). For the other models, `code/lastlayer/extract_last.py` extracts the last layer.
2. **Projection.** `code/make_kernel.py` (DeepSeek) or `code/lastlayer/project_last.py` normalizes the states, drops
   outlier tokens and projects them to 256 dimensions.
3. **Features.** `code/lastlayer/run_wave1.sh` builds all feature tables.
4. **Experiments.** Run the script named in the README of the experiment.

The figure scripts also need `matplotlib`. We did not rerun this pipeline end to end after cleaning the
repository.

## What is not here

- **The 5225 rewordings** behind the labels, the raw answers to them, the prompts that generated them, the name of the
  judge model and the generation seeds. The labels computed from them are in `experiments/labels`.
- **The full feature tables and activations of Qwen, Skywork and Olmo.** The noise ceiling (Fig. 2) and the permutation
  tests therefore cannot be rerun from this repository alone; their saved results are included.
- **Experiments and logs outside the paper.** They remain in the tag
  [`full-research-archive`](https://github.com/Andrey-Good/AIMO-Interpretability-Research/tree/full-research-archive).

Experiment notes and some code comments are in Russian. Numbers in early notes may differ from the paper because they
used fewer problems or an earlier version of the labels; experiments `53`–`57` hold the final ones.
