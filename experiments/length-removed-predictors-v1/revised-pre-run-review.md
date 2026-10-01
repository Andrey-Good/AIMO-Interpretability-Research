# Independent revised pre-run review

**Decision: APPROVE_WITH_LIMITS — bounded pilot only.**

Reviewed on 2026-10-01. This is a fresh, one-shot review of the actual neutral packet and current implementation; previous reviews, history and prior conclusions were not read. No scientific predictor fitting or scientific evaluation was performed by this reviewer. Code was not edited.

Packet SHA256: `127da6746ca4149201177d8e797b2f414c8453d8ae97533a2ec17694badfba9a`.

## Evidence checked

- Read all four `research/length_removed_*.py` modules and the actual imported Windows job implementation in `research/geometry_gru_support.py`.
- Recomputed all five code hashes; they match the packet. Recomputed frozen-input, prepared-NPZ, preparation-receipt and technical-checks hashes; all match.
- Independently checked every prepared array for finite values and its declared shape; both checks pass.
- Confirmed 426 unique cases, 72 families, consistent row/family labels, ten complete train/validation/test family partitions, disjoint outer test membership, and exactly one outer test occurrence per family.
- Recomputed every prespecified outer and inner matching membership from frozen rows; it exactly matches the packet.
- Current scientific fit-attempt count is zero. The supplied technical checks concern synthetic predictions, minmax axes, matching populations, resource gating and owned-process supervision; their packet/file identities match. Existing synthetic checks were not repeated merely for ceremony.
- The metadata-only pilot selector chooses 249 training cases and 129 validation cases, 1,671,437 training tokens, and includes the 36,979-token longest sequence. Current minimum length is 415, so no case invokes the repeated-position/empty-bin short-sequence rule.

## Scientific assessment

1. **No critical train/test leakage found.** Learned scaling uses training families only. Inner folds keep families together. Hyperparameters are selected on inner predictions and refit without outer test families. The per-response minmax and shape transformations use each response's unlabelled complete sequence. Such retrospective full-trace prediction is the stated estimand; it does not support early-token prediction.

2. **The statistical unit is appropriate.** Family probabilities are arithmetic means of case probabilities, with one family label and equal-family weighting of training cases. Primary metrics and bootstrap operate on families. Row metrics are explicitly secondary. Report the 72-family denominator, never 426 cases or tokens as independent observations.

3. **The four controls restrict shortcuts; they do not prove length removal.** Relative resampling, bin moments and summaries preserve length-related content/distribution changes. GRUs on original full sequences retain the number of recurrent steps. Per-response per-coordinate minmax removes a response's absolute offset/range in signed-log geometry or original output coordinates, while retaining temporal shape, extrema positions and length-related composition. The additional train-only z-scaling is a separate transformation. Low Ridge decodeability cannot exclude nonlinear or sequence-aware length decoding. The constant-input invariant is a useful technical shape check, not a scientific negative control proving invariance of predictions.

4. **Matched comparisons have a coherent but restricted target.** Opposite-label matching is frozen, based on family mean log generated length and caliper 0.35. Outer matching uses labels to define a retrospective balanced evaluation subset; it must not be presented as an unlabeled deployment procedure. Only 36 of 72 families survive: outer fold counts are 4,2,2,6,2,4,2,4,4,6. All four methods share those same outer families, and best-method comparison shares the same prespecified inner matched families. Candidate hyperparameters retain their declared full/matched selection populations. This supports comparison of these declared procedures, not identification of an isolated causal effect of matching or removal of every length statistic. Very small per-fold matched subsets preclude reliable foldwise effect claims.

5. **Conditional selection avoids outer-result tuning.** The base method winner is chosen by pooled inner family logloss on common matched membership. Normalization success is selected on full inner family predictions against a fresh raw full-sequence comparator with the same head/grid. All normalization-plus-method and combined arms are computed independently of outer results. The combined method rule uses the sum of the two separate groups' inner matched losses; it is not a search for the best outer combined arm. The 0.55 AUROC/0.01 logloss rules are noisy training-only decisions, not tests of statistical significance or demonstrated generalization. The selected-procedure outer predictions and explicit constant-0.5 fallback give a legitimate exploratory procedure estimate.

6. **Metrics and intervals are useful within their stated limits.** AUROC, AP, logloss, Brier and fixed-threshold balanced accuracy are computed from family probabilities. Paired comparisons reuse case/family membership and shared bootstrap draws. The stratified family bootstrap conditions on already fitted OOF predictions, class counts and matched membership; it does not rerun fitting, tuning, matching or the conditional gates. It also does not capture dependence from overlapping CV training sets. Interpret intervals as descriptive conditional uncertainty, with no confirmatory significance or posthoc best-arm claim. The historically reused outer test is exploratory. The separately supplied main length baseline has not been reviewed here; compare it only if its unit, aggregation and exact family membership agree. The new matched length baseline does use the same matched target and training procedure.

## Required reporting correction

`research/length_removed_experiment.py:241` currently sets `primary=true` for every group's fixed/bins/summary all-family result, including `combined`. The protocol explicitly declares combined arms secondary. Correct that designation in the final accepted report/result before recognizing scientific completion; also explicitly describe normalization and selected procedures as prespecified secondary/conditional analyses. This is a reporting defect, not a blocker for the bounded timing pilot. If executable code is changed before fitting, invalidate the current packet/gate and obtain review of the new exact identity.

## Resource and execution assessment

The deterministic worst grid has 860 GPU trajectories and at most 21,480 GPU epochs: 700 fixed/bin trajectories at 30 epochs plus 160 full trajectories at 3 epochs. The separate summary/matched and matched-length searches total at most 1,100 logistic fits; 150 fixed/bin/summary Ridge probes are also planned. These counts do not establish an 8-hour runtime guarantee.

The pilot is limited to four full-sequence trajectories with checkpoints 1/3, combined fixed/bin trajectories with checkpoints 10/30, and one combined summary logistic fit: six GPU fits, one CPU fit, at most 72 GPU epochs. Its longest-sequence-heavy valid inner train is a reasonable conservative timing/memory probe. The 1,200-second owned-process deadline bounds failed or unexpectedly slow fitting; a timeout is a stop, not evidence for extending the series.

The supervisor creates an original wall-budget anchor before the pilot, so pilot fitting, validation/hash IO, waiting and subsequent work consume the same at-most-eight-hour deadline. Full launch is blocked until a separate resource gate binds the actual completed pilot receipt SHA and the same packet SHA. A fresh remaining-time check is performed at launch. No automatic pilot restart, full auto-launch or blind resume is implemented. Windows job ownership is established while the child is suspended; assignment failure kills only that child, and timeout/cleanup terminates the owned job. Supplied technical receipts document normal exit, timeout and assignment failure with no live owned members after cleanup.

CUDA allocation is capped from initial free memory while leaving 2,500 MiB and never killing another process. This is a process allocation policy based on an initial observation, not a guarantee against later allocations by other processes or all non-PyTorch driver allocations. A real longest-sequence fit may still fail; such failure must remain a terminal attempt. The fit wrapper saves immutable identities, start/completion/failure receipts and checkpoint predictions, refusing silent retry of an incomplete identity. Supervisor failure preserves partial status and does not claim a completed study.

The forecast uses measured per-token full-sequence rates, a combined-arm proxy for fixed/bin heads, worst selected epochs, train/refit sizes, a CPU summary proxy, setup allowance and a 1.3 multiplier. This is a reasonable pilot forecast, not a validated upper bound. Full and short-head memory/throughput have not yet been measured; logistic/Ridge and bootstrap times are still proxied. Full-series completion must not be promised from the historical epoch heuristic or the nominal 5–7-hour estimate.

## Concrete limits and gates

1. Deliver this review's remarks to the user before any scientific fit. Bind the root pilot gate to the exact packet/code/input/prepared identities reviewed above.
2. Permit only `supervise-pilot` on the specified RTX 3060 Ti, with an at-most-eight-hour original anchor and at-most-1,200-second pilot child deadline. Preserve all seven fit receipts; stop after writing the pilot receipt/forecast. No full series is authorized by this review alone.
3. On pilot failure, timeout, nonfinite data/loss, memory failure or unexpected interference, stop and preserve terminal/partial evidence. Do not overwrite receipts, relax reserve/caliper, change scientific settings, silently retry or enlarge the original budget.
4. Before the separate root full-series gate, inspect the actual seven completed fit identities, train/evaluation token counts, checkpoint predictions, measured seconds, peak allocation/reservation, owned-job cleanup and original remaining budget. Confirm reuse of the six scientific GPU/one CPU fits by exact identity. Current source-array bytes must pass the implemented manifest hash verification before training; this reviewer did not redundantly reread all raw sequence-array bytes.
5. Require the actual forecast plus the explicit 600-second margin to fit the freshly measured remaining original budget. Judge proxy quality and observed GPU availability; a passing arithmetic flag is necessary, not a guarantee. If it does not fit, hold the full series and request a scope/budget decision rather than silently dropping arms.
6. Keep all 24 arms, the matched-length baseline, OOF predictions, fold IDs, matching IDs/pairs, inner predictions/candidates and conditional gate decisions private and complete. Disclose partial/not-run arms if interrupted. Do not publish raw traces/activations or private conditions.
7. Correct the secondary-arm reporting designation before accepting results. Use a different fresh reviewer for the factual post-run review and deliver that review before claiming the scientific result. Conclusions must stay predictive/exploratory and cannot claim causal explanation, proven length independence, a pristine-test replication or absence of effect from a null result.

**Overall:** the current exact identity is scientifically coherent enough for the bounded supervised pilot. There is no authorization or verified runtime basis yet for the full series; that decision belongs to the separate measured root resource gate.
