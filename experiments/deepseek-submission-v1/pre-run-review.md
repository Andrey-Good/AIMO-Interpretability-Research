# Independent PRE review — DeepSeek submission

Date: 2026-10-05. Decision: **APPROVE the planned remote Small Model Track evaluation of the frozen ZIP**. No material static defect was found. This is approval to measure the submission, not confirmation of its runtime feasibility, learned coverage, or accuracy. Required code fixes: none.

Review scope: a fresh neutral packet, actual submission source, the named canonical collector, frozen artifacts and CPU receipts. No previous reviews or conclusions were read. No training, language-model execution, CUDA calls, downloads or upload were performed. The packet's authorization sentence is stale; it is not used to establish permission. The coordinator must apply the current user authorization. The review itself remained CPU/read-only except this report.

## Frozen identity and evidence

- Packet SHA256: `892bf0e008fe7162e833953785b7bdd9c9f3c5f0e000e5b1de6781777c8e0d9c`.
- ZIP SHA256: `500a6adf5f0a33ec00a1fc3fb674c8990162f13e3b582f4766655f4bf551950e`; 42,244,588 bytes.
- All seven submission/script hashes, four canonical-reference hashes, and three CPU-receipt hashes matched the packet. Every ZIP member matched its actual source bytes; ZIP CRC verification passed.
- Independent read-only CPU inspection verified all ten original checkpoint/transform hashes, completed source receipts, config and fitted-case counts, unchanged input-freeze identity and empty refit validation lists. Exported scalers equal source scalers exactly; scales are positive. NPZ files contain only the four numeric scaler arrays and six numeric head tensors, all finite, with expected scaler shapes. The complete archive has exactly the 15 allowlisted members.
- Existing CPU export receipt establishes exact reconstruction of all model tensors and 20 saved OOF probability comparisons, maximum absolute error `5.960464477539063e-08`. The unchanged, hash-verified toy-contract receipt covers marker/whitespace masks, absent/ambiguous segmentation, EOS censoring, real Python booleans, deterministic head evaluation, unsupported and expired-budget fallbacks. These receipts were inspected, not rerun for ceremony.

## Contract and privacy

The actual signature is `are_robust(model_id, reasoning_effort, problems) -> list[bool]`. The current official ingestion detects the named `reasoning_effort` parameter and invokes it by keyword, matching this function. It batches by model and effort and validates list length and real booleans. The root `solution.py`, helper modules, pretrained artifacts and root `small.txt` satisfy Small Model Track packaging. The old two-argument local repository ingestion is stale; it is not evidence of incompatibility with the current remote harness. [Official ingestion](https://github.com/aimo-interp/getting-started/blob/main/components/ingestion_program/ingestion.py).

The archive contains no examples, labels, fold/case/family IDs, raw activations, raw output logs, credentials, installed packages or backbone weights. Metadata contains method/configuration and artifact hashes. Predictions preserve input order. Unsupported models return fixed False, as accepted in the review task. Formal coverage can therefore be complete even when learned coverage is zero. [Submission and environment contract](https://github.com/aimo-interp/getting-started/blob/main/README.md).

## Method consistency

Static comparison against the named canonical collector found matching h-summary semantics: all 36 decoder block outputs, before final norm; 4096 coordinates; native FP16 rows; sequential CPU FP32 Welford updates in token order. The single user message, generation prompt, rendered/template ID equality and fully-contained question-offset mask match. Generated tokens are forwarded after selection, including EOS; greedy argmax and cache replay use the same alignment. Closing-marker tokens, EOS and whitespace-only decoded pieces are excluded. One closing marker gives R/A; zero or multiple markers reset R/A and put generated content into G. Non-EOS traces are never scored.

Preprocessing matches `phase_summary_features.py` and `phase_summary_predictor.py`: per-block phase-major mean followed by M2, empty phases marked missing, FP64 signed log1p, frozen scalers, missing values replaced by zero after normalization, clipping to ±20, and the same 14 covariates. The head architecture, projected-block mean pooling and arithmetic mean of ten sigmoid probabilities at threshold 0.5 match the frozen ensemble description. This is ten existing outer refits, not a new full-data refit.

Revision, tokenizer digest, raw YaRN policy, context length and effective rotary attention scale are checked before inference. All `from_pretrained` calls use `local_files_only=True` and disable remote code. Reasoning effort is accepted while leaving the trained prompt/greedy policy unchanged; calibration across efforts is unverified.

## Remaining uncertainty and interpretation gate

1. No actual Docker/backbone/GPU execution was reviewed. The server documents the model cache and compatible runtime, but it does not establish that the exact pinned snapshot is cached. A missing revision, tokenizer/config mismatch or load failure returns fixed False with an error type. This is an unverified availability condition, not a demonstrated code error.
2. The shared 3450-second deadline covers all calls after module imports; 150 seconds are reserved for surrounding work. Current-batch cases get a dynamic equal share. Later effort groups may receive little time. Forward/kernel/model-load operations are cooperative and cannot be preempted internally; the external 3600-second limit remains authoritative. Performance and EOS coverage are unmeasured. Per-token CPU transfers and long greedy traces may leave most cases on fixed False.
3. Operational success requires the completed remote run, real-bool coverage/invalid-prediction metrics, and separate learned/fallback/stop counts from logs. A valid accuracy with `learned=0` measures the fallback baseline, not the learned heads. Report DeepSeek's per-case accuracy and effort coverage without equating it to historic family-aggregated OOF AUROC `.696759`; that number is a different metric, unit and estimator. Do not generalize this ensemble's result to the other fixed-False models.

These limitations are explicit in the frozen plan and do not require another local GPU run before an exploratory remote measurement. The coordinator should present them before submission and request a new independent POST review of the actual output before accepting performance claims.

Branch reviewed: `research/deepseek-submission`; packet source commit: `d7833e5`. This review changes only this report.
