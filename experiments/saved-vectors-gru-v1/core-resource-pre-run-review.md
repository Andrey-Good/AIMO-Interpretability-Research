# Independent PRE: fixed core resource scope

**Decision: HOLD for launch. Scientifically acceptable conditional plan; two focused enforcement fixes required.**

This is a fresh independent review of the neutral packets, referenced actual source, prepared inputs, frozen folds/checkpoints, pilot curves/receipts and technical test evidence. No earlier review conclusions, chat history or outer outcome metrics were read. No training, CUDA operations or child processes were launched. The only persistent write from this reviewer is this report.

## Exact reviewed inputs

- `neutral-pre-review-packet.json`: `f2992216ec902c639ae39399470bd8dad24ade8e91fbcd4d12598ebaf1007d2a`.
- `resume-20261005/neutral-resource-packet.json`: `d27360830e2a8591da22d62ef5932eccc154bffe22218e7965a9afc10d5c83b5`.
- `resume-20261005/core8-resource-proposal.json`: `737411192f44f4ce1d758aadc576cf7e292d7303b2c1133675d6b17f9b81c03a`.
- Frozen cohort SHA: `ed4210a78f6ca455dea1807b7eb828bf3dee4306db5646538a08f6907e4c7475`.
- Pilot receipt SHA bound by proposal: `bd1df5ed0ddfe47479cc4716defac588e20b9efd3b58d83e363788c4170947f7`.
- Forecast SHA bound by proposal: `117cc793d6e8db7df09da97f5c6e6c574b8dc7e397c4f9a10fc2fd07f87fef01`.
- Consumed immutable budget SHA: `8434ba1ce6271f630e02c144ab9f803dd0ac7dbcebb2247ecfe0355ba5da699c`.

Actual source hashes equal the neutral packet:

| Source | SHA256 |
| --- | --- |
| `research/saved_vectors_features.py` | `7ef252a4d0b95fdddd2c35b4311b6968d59d59a6a813579df2708fcd2886fadd` |
| `research/saved_vectors_predictor.py` | `ff173d5aaa38a3bd8eb03ba49380f671d7acfb1f5b8757b2f631eacef6934181` |
| `research/saved_vectors_experiment.py` | `de4fb20c745a89df85094ca7ce161147bcd5be3c11c61ad0f6ced334964cc9f0` |
| `research/saved_vectors_support.py` | `5d1864a214bacdaefd6e3f8d2c499430e49b064955b842d86356232208c141de` |
| `research/phase_summary_features.py` | `1a866062f02ea114f83241491e048867914622db19bcbc02e41d379470b51692` |
| `research/phase_summary_predictor.py` | `fdc613571d8bbbfdff02faa442b5a8abfdc003581aad7e88c88c594f470b79fa` |
| `research/length_removed_predictor.py` | `e379d4b550ed2216c72295e1d8aa36f235830908caa2dc3854d7ec2c890dfa11` |
| `research/geometry_gru_support.py` | `2e5f746ad7a49fa16a506e5a792cd77c60ac6cb88b813e4846aba108bb681784` |

## Scientific acceptance and limits

The concrete workload is eight fixed configurations, three inner fits and one outer refit for each of ten outer folds: 240 new inner fits + 80 new outer refits, at most 323 actual fits including the three already consumed pilot fits. Adaptive inner and outer stages are omitted. Prespecified order is metadata_alone, metadata_plus_phase, anchors_alone, anchors_plus_phase, sparse_alone, sparse_plus_phase, both_alone, both_plus_phase. This control-first order must remain fixed before outer quality is inspected.

A best-effort partial SERIES consisting only of completed ten-fold endpoints is scientifically defensible. Every reported endpoint retains the same 426 cases, 72 families and ten frozen outer folds. Availability is determined by prespecified order and train-only resource evidence. It is not a full eight-endpoint experiment if the budget stops it early. An interrupted endpoint's fits/checkpoints may be retained privately, but its partial predictions must not receive complete OOF metrics. Runtime-based availability can depend indirectly on inner optimization behavior; conclusions therefore remain exploratory, conditional on the reported completed scope, and cannot establish superiority of an omitted model or a quality-selected winner.

Actual code retains train-only family-balanced normalization, family-disjoint inner splits, fixed seeds, minimum 80 diagnostic inner epochs, maximum 400, patience 50, warmup 10, ReduceLROnPlateau patience 20, restored inner best weights. Best epochs are eligible from epoch 1. The outer refit is exactly median three inner best epochs with pointwise median inner LR traces. A nine-epoch or eighty-epoch refit in a forecast is not an authorized fixed refit cap. No hidden epoch shortening was found.

Each phase feature extractor uses a frozen raw_h_mlp checkpoint whose ordered train case IDs exactly match the current inner or outer train set. Its weights and transform hashes are checked; frozen hidden features and original logit feed a learned residual added to that logit. Prepared vectors remain all 4096 native FP16 coordinates, with real stored positions/masks; no PCA, truncation or vector averaging was introduced. Metadata controls retain masks, positions and counts, so a vector gain is assessed against the matching metadata control and prior length/count models, not interpreted as length-free or causal information.

The analysis unit is the family: case probabilities are arithmetically averaged within each family; primary logloss pools all 72 families. Case, pooled-family and mean-fold metrics remain separate. Paired comparisons match the same family IDs and labels. Bootstrap intervals are conditional on fixed OOF, unadjusted for multiple comparisons. The historic cohort and posthoc descriptive prior winner limit generalization.

## Resource evidence

Immutable anchor is `1791227031.4746203`; absolute total deadline is `1791270231.4746203`; scientific external deadline is `1791266631.4746203`, preserving the final 3600 seconds. No renewed anchor or automatic extension is justified by this review.

Actual pilot receipt/history checks reproduced:

| Pilot | Fit seconds | Epochs | Inner best epoch | p90 epoch seconds including IO |
| --- | ---: | ---: | ---: | ---: |
| anchors_alone | 35.4312 | 80 | 9 | 0.4237821 |
| sparse_alone | 46.6828 | 80 | 5 | 0.5373331 |
| both_plus_phase | 63.0090 | 80 | 2 | 0.7794791 |

Three fits on one split support runtime extrapolation only. Metadata/other phase variants are explicit proxies, not measured arms. The outer case scaling maximum 388/249 = 1.5582 is a heuristic; inference/setup/checkpoint variation and longer inner optimization remain uncertain. The proposal's 8.606-hour scenario assumes every inner fit stops at 80 and each refit at 9; 41.562 hours for all 400/400 caps exceeds the unchanged 12-hour budget. Both include 50% allowance, 30-minute coordination and one-hour final reserve. The former is not a guarantee; the latter prevents unconditional approval of all eight. Recompute admission against actual current time rather than proposal-generation remaining time.

The external owned Windows Job and cooperative batch/epoch checks enforce the scientific cutoff and preserve checkpoint histories. Existing recorded runtime tests exercise exact named Job ownership, launcher ancestry and identity, descendant survival after launcher exit, STOP, immutable budgets and deadline termination. I inspected their source/receipts; did not rerun tests that create child processes. These safeguards limit overrun but do not implement predictive resource admission.

## Required focused fixes before launch

1. **Implement the advertised resource admission/stop boundary.** `study()` currently calls only `limit.check()` before each endpoint; `fit()` checks only STOP and whether the final reserve is reached. There is no comparison of remaining wall time to estimated remaining work at endpoint or fit boundaries. Thus the resource proposal's promise to reserve the remaining work and stop on a resource/uncertainty breach is absent from the actual source. Add a train-runtime-only admission policy with explicit estimator, allowance and remaining-endpoint accounting, recorded decisions and stop status. It must refuse a new endpoint/fit when its approved estimated completion cannot fit before `1791266631.4746203`, or stop an already admitted endpoint when updated resource evidence invalidates admission. Do not change training/epoch selection to make the estimate fit. Preserve partial fits and mark an interrupted endpoint incomplete. Synthetic CPU tests should cover admission with adequate time, refusal with insufficient time, slower observed costs triggering a stop, fixed order and no outer-quality inputs. Hard deadline remains the backstop; empirical admission remains an estimate rather than a guaranteed upper bound.

2. **Bind and enforce the exact core-only scope.** `require_gate('study')` currently verifies the original packet, pilot, forecast, series, budget and deadline, but does not require the core proposal SHA, candidate_names, exact fixed configs/order, adaptive_authorized=False or the 323-fit scope. `require_fit()` enforces an extra adaptive reservation only for `stage='adaptive'`; `adaptive_outer_refit` is accepted under the generic study gate. `supervise --child-stage adaptive-outer` also maps to the generic study stage. The absence of fold adaptive gates blocks the usual adaptive inner path, but is not a strict core-only authorization boundary. Reject adaptive and adaptive-outer dispatch and fits for this resource scope, reject unlisted or modified configurations, bind the proposal and prespecified ordered candidate list, and enforce maximum_actual_fits=323 including consumed pilots. Avoid creating adaptive packets as a purported next stage for a core-only scope. Add CPU no-fit tests for absent/mutated proposal scope, changed config/order, both adaptive paths and fit ceiling.

Production functions were exercised with only in-memory mocks, no fitting or children: `require_gate('study')` accepted a synthetic otherwise-valid resource gate lacking candidate_names/proposal SHA/adaptive scope; `require_fit(stage='adaptive_outer_refit', cfg={'name':'unapproved','max_epochs':800})` accepted an otherwise mocked live study context. These confirm the scope gap rather than merely infer it from text.

If a repair changes any bound source/packet hash, update the exact technical approval lineage explicitly while preserving the already consumed budget bytes, anchor, deadlines and old artifacts. `anchor_budget()` currently compares the stored authority to `budget_authority()` derived from the current packet; silently replacing the packet/gate would otherwise invalidate that identity. A technical rebind must not become a renewed time window. A focused fresh exact-code PRE/technical acceptance is sufficient for guard-only repair; any scientific method/config/selection change needs a new scientific PRE.

## Verification performed and remaining conditions

Read-only CPU checks passed for all prepared array SHA256 values, finite decoded vectors, source freeze uniqueness, family labels, full ten-fold outer test coverage, train/test family disjointness, all three inner validation partitions per outer fold, all 40 prior checkpoint/transform/receipt hashes and exact ordered train membership, prior array hashes, source packet hashes, pilot receipt/history identity and 80-epoch timing, candidate equality, median refit epoch/LR derivation and rejection of incomplete OOF aggregation. Prior scientific CPU and guard test receipts record passed status; they are supporting evidence, not a new training run.

Current aggregation guards reject incomplete/duplicate OOF cohorts and verify labels/fold membership. Endpoint receipts are written only after all 426 unique case predictions. Completed endpoint metrics can therefore be reported after parameter choices are closed and a different fresh POST reviewer has inspected actual results. The report must enumerate completed, incomplete and omitted endpoints, disclose omitted adaptive scope, and retain actual fit statuses. No predictive performance or convergence conclusion is approved by this PRE.

**Launch remains HOLD until the two focused fixes and their CPU no-fit tests are accepted, exact repair lineage is bound, remarks are delivered to the user and the root explicitly admits the resource scope against the unchanged deadline.** Once those conditions hold, approve best-effort completed-endpoint-major execution only; do not assert that all eight will finish.
