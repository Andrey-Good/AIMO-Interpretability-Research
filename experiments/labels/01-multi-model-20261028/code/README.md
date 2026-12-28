# Answer generation and labeling code (Qwen, Skywork, Olmo)

| File | What it does |
|---|---|
| `build.py` | model revisions, sampling settings and job queues; assigns every job its seed (`SEED0` of the model + job number) |
| `receiver.py`, `pkg/worker.py` | job server and the vLLM worker that generates answers |
| `auto.py` | the adaptive passes that collect more answers for uncertain problems |
| `labels.py` | soft labels of one model (Empirical Bayes) |
| `export_org.py` | labels by the competition's rule at thresholds 0.10 / 0.20 / 0.30 |

The scripts ran next to their data. The texts of the variants, the raw answers, the grades and the job queues are not in
the repository, so the code documents the protocol but does not run as is. The final labels are in
[`02-regraded-20261031`](../../02-regraded-20261031/README.md).
