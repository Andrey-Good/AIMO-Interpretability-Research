**English** | [Русский](README.ru.md)

# AIMO Interpretability Research

Empirical study and competition workspace for predicting **instance-level robustness (fragility)** of reasoning LLMs under mathematical problem paraphrases — using internal activation-trajectory geometry rather than solving the problem itself.

Developed for the **AIMO Interpretability Challenge** (`are_robust(model_id, reasoning_effort, problems)` Codabench interface) across four reasoning models:

- `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B`
- `Qwen/Qwen3.5-4B`
- `allenai/Olmo-3-7B-Think`
- `Skywork/Skywork-OR1-Math-7B`

> **Note on research logs:** Detailed per-experiment notebooks, statistical tables, and decision logs inside `experiments/` and `docs/` are preserved in their original Russian research format. This README summarizes the problem formulation, headline findings, negative controls, and reproduction workflow in English.

---

## Problem Formulation

Given a reasoning LLM and a mathematical problem, the task is to predict whether the model's final answer is **robust** or **fragile** when the problem statement undergoes meaning-preserving paraphrases and perturbations (without running the paraphrases at test time).

- **Dataset scale:** 209 source math problems (derived from public `aimo-interp/*` challenge datasets) with multi-paraphrase robustness labelings across models, plus raw token-level residual activations (`x7k` corpus) and manually audited regraded labels (`experiments/labels/02-regraded-20261031/`).
- **Evaluation discipline:** Problem families are strictly grouped across folds (zero paraphrase leakage). All feature searches are evaluated against **response-length baselines**, **nested cross-validation**, and **permutation / phase-randomized surrogate nulls**.

---

## Key Empirical Findings

![Main DeepSeek fragility predictor decision boundary](experiments/main_model_map.png)

*Decision surface for the DeepSeek-R1-0528-Qwen3-8B fragility model (left: depth-2 gradient boosting; right: logistic regression). Fragile problems cluster in the high-drift ($R_8 > 2.19$) and late-answer-emergence (moment $> 0.09$) region, whereas robust problems inside the drift zone typically surface their final answer early.*

### 1. DeepSeek-R1-0528-Qwen3-8B (`experiments/geometry/main-model/`)
- **Features:**
  - **$R_8$ (operator-filtered block-variance ratio):** $R_8 = 8 \sum \operatorname{Var}(m_b) / \sum \operatorname{Var}(x_t)$, where $x_t$ is the layer-36 residual state at token $t$ (excluding math operator tokens `+ - * / = ^ _ < > | ~`) and $m_b$ is the mean of consecutive 8-token blocks. Measures slow drift of the reasoning trajectory relative to token-level jitter.
  - **Answer-emergence moment:** relative position in the reasoning trace where the model first writes its final answer (`t_first / trace_len`). Uncorrelated with $R_8$; achieves AUC **0.79** inside the high-$R_8$ risk zone.
- **Model:** Depth-2 gradient boosting averaged across all 8 block-phase shifts (mitigating ±0.01 log-loss variance from block boundary alignment).
- **Out-of-fold results (5-fold CV × 20 repeats, 209 problems):**
  - **Log-Loss:** **0.192** (constant baseline: `0.248`; response-length baseline: `0.240`; $R_8$ alone: `0.217`)
  - **ROC-AUC:** **0.91** overall (**0.76** inside the $R_8 > 2.19$ risk zone; 11 false alarms at 10/14 fragile problems caught)
  - **Regraded v2 labels (Exp 35):** holds at **0.902–0.935 AUC** without retraining feature selection.

### 2. Cross-Model Transfer: Qwen3.5-4B, Olmo-3-7B-Think & Skywork-OR1-Math-7B
- **$R_8$ does not generalize across architectures:** On `Qwen3.5-4B` (AUC `0.46`) and `Skywork-OR1-Math-7B`, $R_8$ collapses to chance even though Skywork's trajectory structure resembles DeepSeek's — establishing $R_8$ as model-specific rather than universal.
- **Answer-emergence moment transfers across models:** Replicates on Qwen (AUC `0.79`) and generalizes across organizer label thresholds.
- **Qwen3.5-4B (`experiments/geometry/qwen-model/`):** Logistic regression over `[path memory (MSD128), answer-emergence moment, state-space cluster count]` achieves **0.88 / 0.95 / 0.92 test AUC** across internal / organizer-0.10 / organizer-0.20 labelings (LOO `0.946` on regraded v2 labels), consistently beating tree models on low-fragility counts.
- **State-space cluster count (pre-registered replication):** Discovered jointly on Qwen + Skywork, pre-registered, and replicated on `Olmo-3-7B-Think` (AUC `0.63`, $p = 0.028$; ranked #1 of 2,440 features across the 3-model summary, $p = 0.010$).
- **Olmo-3-7B-Think (`experiments/geometry/olmo-model/`):** Additive normalized ensemble reaches LOO AUC `0.886` (`0.790` after manual regrading of broken paraphrase variants in Exp 35).

### 3. Label Audit & Negative Controls (What Did *Not* Hold Up)
A central outcome of this study is documenting what fails under rigorous controls:
- **Length is a severe confounder:** Response/prompt length alone reaches AUC `0.64–0.68`, and Ridge regression recovers length from "normalized" geometric summaries with $R^2 \approx 0.97$. Every white-box feature must beat matched length controls.
- **Overfitting trap on small-$N$ feature sweeps:** Across ~1,600 path-shape, cluster-transition, return-rate, and reasoning-topology graph descriptors, apparent gains (up to AUC `0.98` in unnested selection) were matched by identical selection pipelines run on permuted labels (`0.94`).
- **Top-20 logits & lexical hesitation cues (`experiments/logits/`):** Hesitation tokens (`Wait`, `But`, `Therefore`), digit-fork entropy, and top-20 logit GRUs collapse to response length or chance under nested CV.
- **Paraphrase-label noise audit (Exps 34–35):** Manual verification of 178 paraphrase variants across 28 fragile problems revealed broken variants that altered the mathematical answer; regrading reduced fragile counts across all four models and exposed single-task leverage in cross-network ensembles.

Full experiment index and logs: [experiments/00-ГЛАВНОЕ.md](experiments/00-ГЛАВНОЕ.md), [experiments/INDEX.md](experiments/INDEX.md), and [docs/ANDREY_RESEARCH_REVIEW_2026-10-22_RU.md](docs/ANDREY_RESEARCH_REVIEW_2026-10-22_RU.md).

---

## Repository Structure

```text
.
├── research/               # Minimal 3-file probe & submission framework (features, predictor, experiment)
│   ├── features.py         # Tokenization -> LLM forward pass -> selected-layer hidden states [B, K, D]
│   ├── predictor.py        # Probe head architectures and thresholding
│   ├── experiment.py       # End-to-end prepare / run / export CLI with train-only scaling & caching
│   └── tests/              # Offline unit tests (no LLM download required)
├── experiments/            # Full empirical study: geometry, logits, labels, eos72-views, final models
│   ├── 00-ГЛАВНОЕ.md       # One-page research summary (RU)
│   ├── INDEX.md            # Chronological index of all experiment branches (RU)
│   ├── geometry/           # Activation-path geometry study (Exps 00–40) + trained model artifacts
│   ├── labels/             # Multi-model robustness labels & manually regraded v2 labels
│   ├── logits/             # Top-20 logit & hesitation-token experiments
│   └── eos72-views-qonly/  # Early Q-only and strided token-view experiments
├── data/                   # Source problem & paraphrase metadata (public aimo-interp/* exports)
├── docs/                   # Milestone research review and x7k activation corpus documentation
├── solutions/              # Competition baseline solutions (always-true, trained-probe, uncertainty)
├── components/             # Competition ingestion & scoring harness
├── scripts/                # Local evaluation, data utilities, and x7k activation reader
├── Dockerfile.competition  # Pinned Codabench evaluation environment
└── pyproject.toml          # Exact runtime dependencies managed with uv
```

---

## Quick Start & Reproducibility

### 1. Environment Setup

Dependencies are pinned to match `Dockerfile.competition` and managed with [`uv`](https://github.com/astral-sh/uv):

```bash
uv sync
```

Verify the core probe pipeline offline (no model weights or network calls required):

```bash
uv run python -m unittest discover -s research/tests -v
```

### 2. Running the Minimal Probe Pipeline (`research/`)

Prepare a family-grouped train/validation split from a local JSON/JSONL/Parquet dataset (requiring `id`, `family_id`, `problem`, `is_robust`, `model_id`):

```bash
uv run python -m research.experiment prepare \
  --source data/source.jsonl \
  --out data/study \
  --model deepseek-ai/DeepSeek-R1-0528-Qwen3-8B
```

Run a probe experiment (uses a locally cached Hugging Face checkpoint; never downloads weights or calls paid APIs implicitly):

```bash
uv run python -m research.experiment run \
  --name depth-001 \
  --train data/study/train.jsonl \
  --validation data/study/validation.jsonl \
  --model deepseek-ai/DeepSeek-R1-0528-Qwen3-8B \
  --layers 16 \
  --device cuda \
  --dtype bfloat16 \
  --max-seconds 600
```

Export a self-contained Codabench submission ZIP (`solution.py` exposing `are_robust(model_id, reasoning_effort, problems)`, `research/`, and `head.pt`):

```bash
uv run python -m research.experiment export \
  --name depth-001 \
  --output dist/solution-depth-001.zip
```

For scripts inside `experiments/geometry/code/` and `experiments/logits/code/` that read a local Hugging Face tokenizer snapshot or raw `x7k` shards, set `AIMO_TOK_JSON` and `AIMO_RAW_ROOT` environment variables as needed.

---

## Publication

A paper summarizing these findings is in preparation; a link will be added here upon publication.
