Organizer rule (recovered from aimo-interp/baselines data/math-robust-*.csv and HF aimo-interp/val-sample):
robust = no errors at all (base and every perturbed answer correct); nonrobust = some type's absolute drop >= threshold;
everything in between is excluded. The organizers use threshold .50; here .10 / .20 / .30.

Per threshold: org_hard_<thr> in {robust, nonrobust, excluded} from the observed answers, and org_score_<thr> =
P(drop < thr) under the same Empirical-Bayes posterior as our labels (labels.py, kappa from labels-<model>.json).
Our own labels (labels-<model>.csv, DeepSeek labels_final.csv) are not touched.

Columns: task_id, max_drop (observed base - worst type), no_errors, base_n, min_type_n, org_hard_<thr>, org_score_<thr> (soft P(robust) at that threshold; meaningful mainly for non-excluded tasks).

| model | tasks | 0.10 robust / nonrobust / excluded | 0.20 robust / nonrobust / excluded | 0.30 robust / nonrobust / excluded |
|---|---|---|---|---|
| deepseek | 209 | 155 / 31 / 23 | 155 / 18 / 36 | 155 / 9 / 45 |
| qwen | 209 | 174 / 16 / 19 | 174 / 7 / 28 | 174 / 5 / 30 |
| skywork | 209 | 149 / 29 / 31 | 149 / 14 / 46 | 149 / 2 / 58 |
| olmo | 209 | 120 / 46 / 43 | 120 / 12 / 77 | 120 / 5 / 84 |
