# DeepSeek-R1-0528-Qwen3-8B answers on 209 AIMO robustness problems

42 251 full generations (reasoning + final answer), already graded against gold answers.

## Files
| file | rows | what |
|---|---|---|
| `problems.json` | 209 | per problem: original text, gold answer + provenance, all perturbation variants (master / v2 / v3), our robustness labels |
| `labels.csv` | 209 | final robustness labels (`robust_score` in [0,1]); see the README shipped with the labels |
| `repeat20_nosys.jsonl.gz` | 24 975 | 20 repeats of every original and of the 5 "master" variants per problem, **no system prompt** |
| `extra_r40_nosys.jsonl.gz` | 3 276 | extra repeats of the same prompts for uncertain problems, **no system prompt** |
| `v2_nosys.jsonl.gz` | 1 060 | first run of our v2 variants, **no system prompt** (stopped early) |
| `sys_pilots_v3_v4_v5.jsonl.gz` | 3 293 | pilots **with the organizer system prompt**: organizer variants (`org`, 9 problems), our v2 and v3 on the same problems |
| `sys_v3_all_passes.jsonl.gz` | 9 647 | main labelling run **with system prompt**: v3 variants for all 209 problems, adaptive passes (5 → 10 → 20 answers per type) |
| `system_prompt_organizers.txt` | | the organizer system prompt used in the `sys_*` files |
| `perturbation_rules_v3.md` | | instructions used to generate the v3 variants |

## Row format (`*.jsonl.gz`, one JSON per line)
`series`, `system_prompt` (bool), `task_id`, `is_original`, `variant_set` (`master` / `v2` / `v3` / `org`, null for originals),
`perturbation_type` (typos / rename / rephrase / distract / domain), `variant_id`, `prompt_text` (exact user message),
`seed`, `repeat_index`, `stop_reason`, `n_generated_tokens`, `answer_text` (full output incl. `<think>…</think>`),
`extracted_answer`, `gold_answer`, `correct` (bool).

Read with: `pandas.read_json("sys_v3_all_passes.jsonl.gz", lines=True)`.

## Generation protocol (identical in every file)
- Model `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B`, revision `6e8885a6ff5c1dc5201574c8fd700323f23c25fa`, vLLM 0.31, bf16,
  YaRN rope ×4 (131k context), max 100 000 new tokens.
- Sampling: temperature 1.0, top_p 0.95, top_k 40, no penalties; every generation has its own seed.
- Prompt = native chat template: `<｜begin▁of▁sentence｜>` + [system prompt] + `<｜User｜>` + prompt_text + `<｜Assistant｜>`.

## Grading
- `extracted_answer`: last `ANSWER:` line after `</think>`, else the last `\boxed{…}` after `</think>`.
- `correct`: normalized / symbolic match with `gold_answer`.
- Gold answers: 183 come from public sources (MATH, AIMO2 reference, AIME 2025); 26 were solved by us
  (blind reviewer + DeepSeek majority + manual checks). See `gold_origin` / `gold_source` in `problems.json`.

## Notes
- "master" variants: the organizer-style five-variant set we started from (one variant per problem per slot; type counts are not perfectly balanced).
- v2 and v3 are our own organizer-style variants, 5 per type per problem, all LLM-checked to keep the same answer; v3 is the stronger set used for labels.
- Four problems appear twice under different ids (`src_…` / `text_…`): keep them in the same split.
- The official organizer variants for the training problems were not published; `org` rows cover only the 9 public sample problems.
