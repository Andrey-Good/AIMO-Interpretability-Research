# The 209 problems

- `209_tasks_836_paraphrases.json`: the 209 original problems (`original_text`) with their `task_id`, and four
  AI-generated paraphrases of each. The original texts are byte-exact copies from the public `aimo-interp/*`
  datasets on Hugging Face. The `task_id` is the key of every table in `experiments/`.
- `task_metadata.json`: the source datasets with revisions and SHA-256, groups of duplicate problems
  (`split_group_id`), and the official labels where they exist.

**These 836 paraphrases are not the variants used in the paper.** The labels in the paper come from 5225 other
variants (five of each of five types per problem), whose texts are not in this repository. The equivalence of the
836 paraphrases was not checked in full.

The problem texts belong to their original authors; see the source datasets for their terms.
