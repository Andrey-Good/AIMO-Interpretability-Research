# Independent POST review: Codabench 963021

**Decision: ACCEPT with limits.** Accept the submission as a completed remote execution with evidence that the learned DeepSeek path ran on three EOS-complete cases. Hold all claims of DeepSeek accuracy, reliable generalization, improvement, or comparability with the historical family AUROC. No new fit, predictor evaluation, GPU use, metric recomputation, browser mutation, or publication was performed in this review. Previous PRE-review conclusions were not read.

## Evidence and identity

- Branch: `research/deepseek-submission`; reviewed HEAD: `bfd919c5e167661442465eeb21b15bf18b5dee52`.
- Actual local ZIP: `.runtime/deepseek-submission/deepseek-raw-h-small.zip`, 42,244,588 bytes, independently recomputed SHA256 `500a6adf5f0a33ec00a1fc3fb674c8990162f13e3b582f4766655f4bf551950e`.
- ZIP has exactly the 15 allowlisted files, no duplicates, valid CRCs, and every member is byte-identical to the corresponding current `solutions/deepseek-phase-raw-h` file. Its ten fold NPZ hashes match the export receipt. All 100 contained numeric arrays are finite; scaling arrays are positive; there are no object arrays.
- `submission-receipt.json` records this SHA, submission ID 963021, selected task 36241 and Small Model Track. This is an upload receipt with `Submitted`/`results_verified: false`, not the later terminal result. No server-side ZIP was downloaded for independent remote-byte verification.
- The later terminal page text capture, `codabench-963021-terminal-logs.txt`, reports row 963021 as `Finished` with displayed score `0.57`. The terminal screenshot supports the ingestion-log evidence, but its open log panel obscures much of the result row. No prediction or scoring output was available to this reviewer.

## What the ingestion logs establish

| Model ID | Observed cases | Learned path | Fixed fallback |
|---|---:|---:|---:|
| `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` | 3 | 3 | 0 |
| `Qwen/Qwen3.5-4B` | 5 | 0 | 5 |
| `Skywork/Skywork-OR1-Math-7B` | 3 | 0 | 3 |
| `allenai/Olmo-3-7B-Think` | 3 | 0 | 3 |

The three DeepSeek case logs report `learned: true`, `stop: eos`, `phase_status: confirmed`, and generated-token counts 17,444 / 19,975 / 20,336 (prompt counts 90 / 59 / 128). In the actual submitted code, `learned` is incremented only after ensemble probability computation returns, and `confirmed` means exactly one detected closing think marker. These fields describe completion and use of the learned path; they do not mean a correct answer. Unsupported models return literal `False` without backbone loading. There are 14 observed ingestion cases in total, but their correspondence to the scorer's label denominator and their number of independent families are unverified.

## Actual method and provenance

The submitted method is frozen inference: ten existing `raw_h_mlp` outer-refit heads, each with its own training-only scaler, arithmetic mean of ten case probabilities, then threshold `>= 0.5`. It is not a new full-data refit and does not train remotely. Current source checkpoint and transform hashes independently match all ten export records; the source fit receipts say `completed`, identify outer folds 1–10, and match the recorded configuration. Their training sizes are 378–388 cases and they have no validation cases during outer refit. The existing CPU export receipt records exact tensor export and 20 serialization/arithmetic parity rows with maximum error `5.960464477539063e-08`; this review did not repeat predictor calls.

Feature ordering, signed-log transform, missing-phase handling, 14 count covariates, clipping, block pooling, and head architecture match the inspected historical raw-h implementation. Runtime collects pre-final-norm block outputs from 36 blocks of width 4096, requires native FP16 states, and accumulates FP32 sequential Welford moments. Prompt features use fully contained question tokens; generated service/marker and whitespace tokens are excluded from phase moments. Non-EOS traces are not passed to the learned heads.

The offline loader guards the exact DeepSeek model ID/revision and tokenizer hash, checks the pinned RoPE configuration, explicitly uses effective rotary attention scale 1.0, and checks context 131,072. Inference is greedy and retains the trained prompt; the observed effort is `default`, with no effort-specific calibration. All three observed traces fit below 32,768 total tokens, so they do not validate the extended-context regime. Internal time/context/prompt limits and fixed fallbacks remain part of the method.

## Metrics, units, and unresolved gaps

Historical `experiments/phase-summary-study-v1/result.json` records 426 cases / 72 families and `raw_h_mlp.pooled_family.AUROC = 0.6967592592592593`. Inspected code averages case probabilities within each family, then computes pooled family OOF metrics using each held-out fold's model. Remote submission instead averages ten model probabilities per case and emits a boolean. Thus historical AUROC is neither accuracy nor an evaluation of this ten-head ensemble.

The local scorer defines accuracy as correct valid case predictions divided by **all reference labels**, with invalid/missing predictions contributing no correct answers; it does not aggregate families. However, the local ingestion component uses an older two-argument interface, whereas the submitted entry point and observed remote logs use three arguments including reasoning effort. Therefore local component files cannot establish the exact deployed remote scorer, validity flags, denominator, or aggregation. Treat `0.57` only as the displayed aggregate submission score. Do not convert it into an exact correct count or infer DeepSeek accuracy from it: 11/14 observed cases use fixed fallback, and model-specific labels/correctness are absent. Even three confirmed DeepSeek cases would be insufficient for a scientifically reliable accuracy claim, and their family independence is unknown.

The precise gap for a per-model descriptive score is the official scoring definition plus actual prediction/scoring output with model mapping, validity, and label denominator. Those were unavailable; no repeated download loop was attempted. A reliable generalization claim additionally needs an adequate independent-family evaluation under an authorized protocol.

## Privacy and preserved evidence

The ZIP contains only inference source, the track marker, aggregate scalers, learned weights, and sanitized metadata. No problem text, labels, family/case IDs, activations, raw logs, private predictions, credentials, packages, or backbone weights are members. Submitted logging emits model IDs and counts/statuses, not inputs, labels, IDs, hidden states, or probabilities. This is a content/allowlist check, not a proof against information extraction from learned weights.

The existing private historical prediction file remains outside the ZIP and contains 426 probability records with fold IDs and 72 family IDs, sufficient to preserve the prior OOF mapping. Remote case IDs/predictions were not obtained, so a local remote-output mapping cannot be verified or reconstructed. Private H5 data, labels, predictions, and logs were preserved; none were added to Git or copied into this report. The only review mutation is this document.

**Permitted final statement:** Submission 963021 finished with displayed overall score 0.57; ingestion logs show three EOS-complete DeepSeek cases used the frozen learned ensemble and eleven unsupported-model cases used fixed False fallback. DeepSeek-specific accuracy and scientific predictive quality remain unverified.
