**English** | [Русский](README.ru.md)

# Hidden Fragility of Reasoning Language Models under Rewording

Code, labels and result tables for the paper **"Hidden Fragility of Reasoning Language Models under Rewording:
Detection via State Trajectories"** (A. Urakov, M. Gordeev, A. Chesnokov, I. Lyaptsev, S. Levashov, E. Nesmiianova),
written for the [AIMO Interpretability Challenge](https://github.com/aimo-interp/getting-started).

A reasoning model may solve a math problem as stated and fail on an equivalent rewording. We call such a problem
*fragile* and ask whether fragility is visible in one run of the model on the original problem. We test this on 209
problems and four open models: DeepSeek-R1-0528-Qwen3-8B, Qwen3.5-4B, Skywork-OR1-Math-7B and Olmo-3-7B-Think.

The paper is in Russian, with an English abstract at the end: [PDF](docs/paper/main-ru.pdf),
[LaTeX source](docs/paper/main-ru.tex). It builds with `pdflatex`.

## Main results

- **DeepSeek has a signal.** The slow-variance ratio R₈ of the last-layer state path gives AUC 0.897, against 0.708
  for answer length (p = 0.0007 after correction for the search over 550 features).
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

The script compares 39 numbers with the paper. It recomputes most of them from the per-problem tables in this
repository, and marks as `stored` those it only reads from the saved result of a longer run.

## Where each result comes from

Folders are in [`experiments/geometry`](experiments/geometry) unless stated otherwise; shared scripts are in
[`experiments/geometry/code`](experiments/geometry/code). Each folder has a `README.md` with the protocol and results.

| Paper | Experiments |
|---|---|
| Section 2.1: rewording instructions, sampling settings, seeds | [`perturbation_rules_v3.md`](experiments/labels/perturbation_rules_v3.md), [`build.py`](experiments/labels/01-multi-model-20261028/code/build.py) |
| Section 2.2, Table 2: labels and variant audit | [`experiments/labels`](experiments/labels), `34`, `35`, `55` |
| Section 4, Table 3: noise threshold | `37`–`40`, `42` |
| Section 5.1: five feature families, R₈ | `01`, `03`, `53`, `54` |
| Section 5.2: risk zone and answer moment | `10`, `11`, `13`, `53`, `57` |
| Section 5.3, Table 4: DeepSeek classifier, token choice, block shifts, nested selection | `12`, `15`, `16`, `40`, `54` |
| Section 5.3: prediction from the first K tokens | `46` |
| Section 5.4, Table 5: what did not work | [`experiments/logits`](experiments/logits), `05`, `07`, `08`, `09`, `14`, `17`, `54` |
| Sections 6.1–6.3: other models | `19`–`23`, `26`–`28`, `30`–`34`, `42`–`45`, `55` |
| Table 6: final models | `41`, `56`, [`solutions/geometry-final`](solutions/geometry-final) |
| Figures 1 and 2 | `58` |
| Figures 3 and 4 | `57` |

## Run the full pipeline

```bash
uv sync
export AIMO_DATA=/path/to/data
```

Scripts look for activations and feature tables under `AIMO_DATA` (default `./aimo-data`). The main steps are:

1. **Activations.** `code/lastlayer/extract_last.py` runs a model over saved answers and stores its last-layer states.
2. **Projection.** `code/make_kernel.py` (DeepSeek) or `code/lastlayer/project_last.py` normalizes the states, drops
   outlier tokens and projects them to 256 dimensions.
3. **Features.** `code/lastlayer/run_wave1.sh` builds all feature tables.
4. **Experiments.** Run the script named in the README of the experiment.

The figure scripts also need `matplotlib`. We did not rerun this pipeline end to end after cleaning the
repository.

## What is not here

- **The texts of the 5225 rewordings and the raw answers to them.** The labels computed from them are in
  `experiments/labels`. The rewordings were checked by Claude Opus 5.5 as a judge.
- **The full feature tables and activations.** The noise threshold (Fig. 2) and the permutation
  tests therefore cannot be rerun from this repository alone; their saved results are included.
- **Experiments and logs outside the paper.** They remain in the tag
  [`full-research-archive`](https://github.com/Andrey-Good/AIMO-Interpretability-Research/tree/full-research-archive).

Experiment notes and some code comments are in Russian. Numbers in early notes may differ from the paper because they
used fewer problems or an earlier version of the labels; experiments `53`–`57` hold the final ones.
