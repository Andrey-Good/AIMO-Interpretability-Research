# Independent narrow CPU PRE technical check

Verdict: **HOLD** for one material recovery gap. This is a fresh, one-shot source/receipt inspection. No old review conclusions, outer metrics, scientific fits, CUDA operations, or runtime child tests were read/run. No full cohort or scientific audit was repeated.

## Exact inspected identity

- Neutral packet SHA256: `ae3838990e39f253799b5773b1b6dd2d6332243e11c03e5688ad15d0e5062f90`.
- Ready receipt SHA256: `b22c1ca64981c2e3eea15e48e03e8827961c6b3cf879d975bcc8de0711c2e42b`.
- Experiment source SHA256: `073bd330c380e40bff2e7d984eb0af9b6c21a3196aef4f5016f7c7a008d9bfcf`.
- Support source SHA256: `910f96c41f5135e3dc9c155420c6fba4c6d2d5f8c65e134722b77885286da358`.
- Source diff SHA256: `570840b6312b4fb0ba909daf0af0f64a0b85151a97058a423c342cadd6329af7`.
- Lineage SHA256: `c6b7eccdc5977ef9c62c88f67048a98dcbb829b57e7367054c060d23da7662cf`.
- Consumed budget SHA256: `8434ba1ce6271f630e02c144ab9f803dd0ac7dbcebb2247ecfe0355ba5da699c`.
- Fixed proposal: `737411192f44f4ce1d758aadc576cf7e292d7303b2c1133675d6b17f9b81c03a`.

All listed hashes were recomputed from current files and matched the supplied identities.

## Material blocker

`saved_vectors_support.supervised()` handles a study `hard_timeout` by marking started fit receipts interrupted, then cleaning up the owned Job. It does **not** create `core-terminal.json` if the study child was killed before its cooperative exception handler wrote that file. `saved_vectors_experiment.close_and_summarize()` unconditionally reads `core-terminal.json`. Therefore, the external scientific deadline can preserve completed endpoint receipts and the 3600-second final reserve but leave finalization unable to produce the honest completed-prefix result.

This race is reachable if the child is in checkpoint/file IO or another operation at the external cutoff. The supplied tests separately establish owned Job timeout and cooperative graceful stop; they do not exercise the parent study-timeout to terminal to finalize integration.

Minimal repair: after study timeout and owned cleanup, if no terminal exists, parent writes an exclusive terminal receipt using only completed endpoint statuses and current incomplete endpoint identity. Preserve an existing child terminal. Use the same recovery for failed/interrupted study children where necessary, without authorizing retry or changing budget/gates. Add a CPU synthetic integration check for an absent child terminal, an already-written terminal race, checkpoint preservation, and finalization eligibility.

## Confirmed safeguards

Actual source invokes live cost admission before each endpoint and before each newly started fit. It forecasts remaining work for the current complete ten-fold endpoint, updates from completed fit runtime tails and known refit epochs, records all remaining endpoints and cap sensitivity separately, and declares the empirical estimate not an upper bound. It reads no outer quality for scheduling. The supplied forecast admits the first endpoint (~7933 seconds) and explicitly gives ~45439 seconds for all remaining endpoints and ~147904 seconds cap sensitivity; this supports only the approved best-effort prefix, never an all-eight completion promise.

The consumed anchor is exactly `1791227031.4746203`; total deadline `1791270231.4746203`; scientific cutoff `1791266631.4746203`. Budget byte binding, original anchored packet, positive technical rebind, unchanged authority and no automatic extension/retry are enforced. Scientific cooperative checks retain 3600 seconds; owned Job uses the same scientific cutoff. Finalize alone may use the reserve, respects the total deadline, and bypasses STOP appropriately.

Strict proposal/config/order checking, exact 323-fit ceiling including the three consumed pilots, allowed study/finalize dispatch, adaptive prohibition, gate mutation detection after consumption, fixed endpoint prefix, and incomplete fit replay rejection are present. CLI, dispatcher and fit stages reject adaptive and adaptive outer refits. No additional obvious scope bypass for new scientific fits was found.

Features and predictor byte equality against preserved pre-repair sources were independently checked. AST equality was independently checked for `candidates`, `indices`, `aggregation`, `evaluate`, and `endpoint`; all match. No scientific-function changes were found in this narrow comparison.

## Receipt coverage and limits

Recomputed receipt hashes match: core guards `6ebffb4a03357d74e883123a925d1220a82bc98ac024c00761821855ab507dc9`; runtime guards `928e94d90f7f4320a6406e34344b54fd9aef77c1de3b1c8ab7c887eb5b37175a`; technical guards `7dc7876e94ab678446ec73f9df9249f21dab628b7598d8998281b5b3409df856`. Their reported code hashes match inspected sources. Test source covers proposal/gate/config/order/fit ceiling mutations, duplicate fits, adaptive paths, low-time admission, live long tails, partial-fit preservation, prefix order, cooperative resource stop, missing rebind and rebind/lineage/clock mutations. Runtime receipt covers exact Job/runtime identity, early launcher exit, and timeout cleanup. Exclusive core launch creation prevents two normal supervisors from both consuming the same launch. These are sufficient for the covered scopes, but do not resolve the study hard-timeout terminal race above.

This check does not approve scientific launch or claim actual positive launch gates are installed. Root acceptance, exact PRE and gate rebind remain prerequisites. HOLD is scoped to recovery/finalization reliability, not the unchanged scientific method.
