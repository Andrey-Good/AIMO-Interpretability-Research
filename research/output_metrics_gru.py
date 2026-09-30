"""GRU для локального EOS-корпуса: один токен ответа — один шаг сети.

До независимой проверки запускайте только --synthetic-smoke. Планируемые опыты:
  .venv/Scripts/python.exe research/output_metrics_gru.py --mode fixed --device cuda
  .venv/Scripts/python.exe research/output_metrics_gru.py --mode sweep --device cuda

Карта: 1 загрузка H5; 2 последовательности и нормировка; 3 family splits;
4 GRU; 5 обучение; 6 метрики и приватная запись OOF. Настройки — ниже.
"""

import argparse
import csv
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data/eos-corpus"
CSV = CORPUS / "ready.csv"
SEED = 42
OUTER_FOLDS = 10
INNER_VALIDATION_FRACTION = 0.12  # 8 семей из 64–65 вне теста
FIXED_HIDDEN = 8
FIXED_LR = 0.001
FIXED_EPOCHS = 3
HIDDEN_GRID = (8, 16, 32)
LR_GRID = (0.0003, 0.001, 0.003)
EPOCH_CHECKPOINTS = (3, 5, 7)
BOOTSTRAP_REPEATS = 1000


def device_from_arg(requested):
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but this PyTorch build cannot use CUDA")
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


# 1. Только ready.csv и соответствующие локальные H5; метка историческая.
def load_rows():
    with CSV.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    families = defaultdict(list)
    for row in rows:
        if row["historical_robust"] not in {"True", "False"}:
            raise ValueError("Некорректная historical_robust")
        families[row["family_id"]].append(row)
    if len(rows) != 417 or len(families) != 72:
        raise ValueError("Состав локального EOS-корпуса изменился; проверьте опыт до запуска")
    if len({row["case_id"] for row in rows}) != len(rows):
        raise ValueError("Повторный case_id")
    for family, variants in families.items():
        if not family or len({r["historical_robust"] for r in variants}) != 1:
            raise ValueError("Пустой family_id или разные метки внутри семьи")
    if Counter(v[0]["historical_robust"] for v in families.values()) != Counter({"True": 36, "False": 36}):
        raise ValueError("Баланс исторических семейных меток изменился")
    return rows, families


# 2. output_metrics[t] соответствует generated_ids[t], без обрезания времени.
def load_sequences(rows):
    sequences = {}
    for row in rows:
        path = (CORPUS / row["h5_path"]).resolve()
        if not path.is_relative_to(CORPUS.resolve()):
            raise ValueError("Путь H5 выходит за пределы корпуса")
        with h5py.File(path, "r") as h5:
            values = h5["output_metrics"][:]
            steps = len(h5["generated_ids"])
        if values.shape != (int(row["generated_tokens"]), 4) or steps != len(values):
            raise ValueError("Форма output_metrics не совпала с числом токенов")
        if not len(values) or not np.isfinite(values).all():
            raise ValueError("Пустая последовательность или NaN/Inf")
        # Четвёртый канал — policy log probability: при greedy выборе log(1)=0.
        # Проверяем предпосылку, но подаём сети только информативные [0,1,2].
        if not np.all(values[:, 3] == 0):
            raise ValueError("output_metrics[3] не равен нулю: нужен иной метод")
        sequences[row["case_id"]] = values[:, :3].astype(np.float32, copy=False)
    return sequences


def train_normalization(train_rows, sequences):
    # Каждый токен train участвует в оценке среднего и масштаба; val/test — нет.
    count = sum(len(sequences[r["case_id"]]) for r in train_rows)
    mean = sum((sequences[r["case_id"]].astype(np.float64).sum(axis=0)
                for r in train_rows), np.zeros(3)) / count
    variance = sum((((sequences[r["case_id"]] - mean) ** 2).sum(axis=0)
                    for r in train_rows), np.zeros(3)) / count
    std = np.maximum(np.sqrt(variance), 1e-6)
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("Некорректная train-only нормировка")
    return mean, std


# 3. Ровно те же внешние folds и внутренние 8 семей, что в опыте LSTM.
def family_folds(families):
    ids = sorted(families)
    labels = np.asarray([int(families[f][0]["historical_robust"] == "True") for f in ids])
    splitter = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)
    for fold, (outer_train, outer_test) in enumerate(splitter.split(ids, labels), start=1):
        eligible = [ids[i] for i in outer_train]
        train_ids, val_ids = train_test_split(
            eligible, test_size=INNER_VALIDATION_FRACTION,
            stratify=labels[outer_train], random_state=SEED + fold)
        test_ids = [ids[i] for i in outer_test]
        if set(train_ids) & set(val_ids) or set(train_ids) & set(test_ids) or set(val_ids) & set(test_ids):
            raise AssertionError("family_id попал в две части")
        yield fold, train_ids, val_ids, test_ids


def rows_for(families, ids):
    return [row for family in ids for row in families[family]]


# 4. В GRU только h: [слои=1, ответы=1, hidden_size]; состояния c здесь нет.
# Последний h после ВСЕХ токенов идёт в линейную голову с одним logit.
class SmallGRU(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.gru = nn.GRU(input_size=3, hidden_size=hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, steps):
        _, last_h = self.gru(steps.unsqueeze(0))
        return self.head(last_h[-1]).squeeze()


# 5. Один полный ответ — одно обновление Adam, без разрезания времени.
def as_tensor(row, sequences, mean, std, device):
    values = ((sequences[row["case_id"]] - mean) / std).astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("NaN/Inf после train-only нормировки")
    return torch.from_numpy(values).to(device)


def train_epoch(model, optimizer, rows, sequences, mean, std, device, rng):
    order = rows[:]
    rng.shuffle(order)
    model.train()
    losses = []
    for row in order:
        x = as_tensor(row, sequences, mean, std, device)
        y = torch.tensor(float(row["historical_robust"] == "True"), device=device)
        optimizer.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(model(x), y)
        if not torch.isfinite(loss):
            raise ValueError("NaN/Inf loss: опыт остановлен")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def predict(model, rows, sequences, mean, std, device):
    model.eval()
    with torch.no_grad():
        return np.asarray([float(torch.sigmoid(model(as_tensor(r, sequences, mean, std, device)))
                                 .detach().cpu()) for r in rows])


def family_points(rows, scores):
    grouped = defaultdict(list)
    for row, score in zip(rows, scores):
        grouped[row["family_id"]].append((int(row["historical_robust"] == "True"), float(score)))
    ids = list(grouped)
    labels = np.asarray([grouped[f][0][0] for f in ids])
    means = np.asarray([np.mean([score for _, score in grouped[f]]) for f in ids])
    return ids, labels, means


def family_log_loss(rows, scores):
    _, labels, means = family_points(rows, scores)
    p = np.clip(means, 1e-7, 1 - 1e-7)
    return float(np.mean(-labels * np.log(p) - (1 - labels) * np.log(1 - p)))


def fit_fixed(train, sequences, mean, std, device, fold):
    torch.manual_seed(SEED + fold)
    model = SmallGRU(FIXED_HIDDEN).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=FIXED_LR)
    rng = random.Random(SEED + fold)
    history = []
    for epoch in range(1, FIXED_EPOCHS + 1):
        loss = train_epoch(model, optimizer, train, sequences, mean, std, device, rng)
        history.append({"epoch": epoch, "train_loss": loss})
    return model, {"hidden": FIXED_HIDDEN, "lr": FIXED_LR, "epoch": FIXED_EPOCHS}, history, []


def fit_sweep(train, val, sequences, mean, std, device, fold):
    # Каждая пара проходит до эпохи 7 один раз; checkpoint 3/5/7 выбирает
    # ТОЛЬКО внутренний family log loss. Внешний test здесь не используется.
    candidates = []
    best_key = best_weights = best_setting = None
    for hidden in HIDDEN_GRID:
        for lr in LR_GRID:
            torch.manual_seed(SEED + fold)
            model = SmallGRU(hidden).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            rng = random.Random(SEED + fold)
            for epoch in range(1, max(EPOCH_CHECKPOINTS) + 1):
                loss = train_epoch(model, optimizer, train, sequences, mean, std, device, rng)
                if epoch not in EPOCH_CHECKPOINTS:
                    continue
                val_scores = predict(model, val, sequences, mean, std, device)
                family_loss = family_log_loss(val, val_scores)
                _, family_y, family_p = family_points(val, val_scores)
                family_auc = float(roc_auc_score(family_y, family_p))
                if not math.isfinite(family_loss):
                    raise ValueError("NaN/Inf inner family log loss")
                candidates.append({"hidden": hidden, "lr": lr, "epoch": epoch,
                                   "train_loss": loss, "inner_family_log_loss": family_loss,
                                   "inner_family_auroc": family_auc})
                key = (family_loss, -family_auc, hidden, lr, epoch)
                if best_key is None or key < best_key:
                    best_key = key
                    best_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    best_setting = {"hidden": hidden, "lr": lr, "epoch": epoch}
    selected = SmallGRU(best_setting["hidden"]).to(device)
    selected.load_state_dict(best_weights)
    return selected, best_setting, [], candidates


def length_scores(train, test, sequences):
    feature = lambda rows: np.asarray([[np.log1p(len(sequences[r["case_id"]]))] for r in rows])
    labels = np.asarray([int(r["historical_robust"] == "True") for r in train])
    model = LogisticRegression().fit(feature(train), labels)
    return model.predict_proba(feature(test))[:, 1]


# 6. Главное сравнение с LSTM: средняя AUROC по тем же внешним folds и СТРОКАМ.
# Семья — независимая единица; её отдельную fold и pooled оценку также сохраняем.
def binary_metrics(labels, scores):
    predictions = scores >= 0.5  # фиксированный порог, без подбора по восьми val-семьям
    return {"auroc": float(roc_auc_score(labels, scores)),
            "pr_auc": float(average_precision_score(labels, scores)),
            "accuracy": float(accuracy_score(labels, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(labels, predictions))}


def summarize_folds(folds, unit):
    summary = {}
    for model in ("gru", "length_only"):
        summary[model] = {}
        for metric in ("auroc", "pr_auc", "accuracy", "balanced_accuracy"):
            values = [f["test"][unit][model][metric] for f in folds]
            summary[model][metric] = {"fold_mean": float(np.mean(values)),
                                      "fold_sd": float(np.std(values, ddof=1)),
                                      "fold_values": values}
    summary["gru_minus_length_only"] = {}
    for metric in ("auroc", "pr_auc", "accuracy", "balanced_accuracy"):
        values = np.asarray(summary["gru"][metric]["fold_values"]) - np.asarray(
            summary["length_only"][metric]["fold_values"])
        summary["gru_minus_length_only"][metric] = {"fold_mean": float(np.mean(values)),
                                                       "fold_sd": float(np.std(values, ddof=1)),
                                                       "fold_values": values.tolist()}
    return summary


def pooled_family_summary(oof, seed=SEED):
    families = [r for r in oof if r["unit"] == "family"]
    if len(families) != 72 or len({r["family_id"] for r in families}) != 72:
        raise ValueError("OOF должен содержать ровно одну запись на каждую из 72 семей")
    y = np.asarray([r["label"] for r in families])
    if Counter(y) != Counter({0: 36, 1: 36}):
        raise ValueError("Некорректный баланс OOF семей")
    scores = {model: np.asarray([r[model + "_score"] for r in families])
              for model in ("gru", "length_only")}
    observed = {model: binary_metrics(y, value) for model, value in scores.items()}
    keys = ("auroc", "pr_auc", "accuracy", "balanced_accuracy")
    observed["gru_minus_length_only"] = {k: observed["gru"][k] - observed["length_only"][k]
                                           for k in keys}
    rng = np.random.default_rng(seed)
    by_label = {label: np.flatnonzero(y == label) for label in (0, 1)}
    draws = {name: defaultdict(list) for name in observed}
    for _ in range(BOOTSTRAP_REPEATS):
        sample = np.concatenate([rng.choice(by_label[label], len(by_label[label]), replace=True)
                                 for label in (0, 1)])
        sampled = {model: binary_metrics(y[sample], score[sample])
                   for model, score in scores.items()}
        for key in keys:
            for model in scores:
                draws[model][key].append(sampled[model][key])
            draws["gru_minus_length_only"][key].append(
                sampled["gru"][key] - sampled["length_only"][key])
    return {name: {"metrics": observed[name],
                   "paired_family_bootstrap_95pct": {
                       key: [float(np.quantile(draws[name][key], .025)),
                             float(np.quantile(draws[name][key], .975))]
                       for key in keys}} for name in observed}


def compare_lstm_row_folds(gru_folds, mode):
    """Сравниваем только одноимённую row AUROC на тех же внешних folds."""
    path = ROOT / "experiments/output-metrics-lstm-more-folds-v1/result.json"
    reference = json.loads(path.read_text(encoding="utf-8"))
    if reference["settings"]["seed"] != SEED or reference["settings"]["folds"] != OUTER_FOLDS:
        raise ValueError("Ссылка LSTM использует другое число folds или seed")
    old_folds = reference["folds"]
    if len(gru_folds) != OUTER_FOLDS or len(old_folds) != OUTER_FOLDS:
        raise ValueError("Не все внешние folds присутствуют в сравнении")
    for gru, lstm in zip(gru_folds, old_folds):
        if (gru["fold"] != lstm["fold"] or
                gru["families"]["train"] != lstm["split"]["train_families"] or
                gru["families"]["validation"] != lstm["split"]["val_families"] or
                gru["families"]["test"] != lstm["split"]["test_families"] or
                gru["rows"]["test"] != lstm["split"]["test_rows"]):
            raise ValueError("Размеры folds GRU и LSTM различаются")
    old = np.asarray(reference["fold_summary_rows"]["lstm"]["auroc"]["fold_values"])
    new = np.asarray([fold["test"]["row"]["gru"]["auroc"] for fold in gru_folds])
    delta = new - old
    selection_note = ("LSTM selected hyperparameters on inner validation; fixed GRU did not. "
                      if mode == "fixed" else
                      "Both models selected hyperparameters on inner validation. ")
    return {"source": str(path.relative_to(ROOT)),
            "unit": "row AUROC inside each outer family fold",
            "aggregation": "arithmetic mean of the same 10 folds",
            "caveat": selection_note + "Old split family IDs and family-fold OOF scores were not saved; "
                      "matching split code and aggregate counts support but cannot prove exact identity.",
            "lstm_fold_values": old.tolist(), "gru_fold_values": new.tolist(),
            "paired_gru_minus_lstm_fold_values": delta.tolist(),
            "paired_delta_mean": float(np.mean(delta)),
            "paired_delta_sd": float(np.std(delta, ddof=1))}


def run_fold(fold, train_ids, val_ids, test_ids, families, sequences, mode, device):
    train = rows_for(families, train_ids)
    val = rows_for(families, val_ids)
    test = rows_for(families, test_ids)
    mean, std = train_normalization(train, sequences)
    started = time.perf_counter()
    if mode == "fixed":
        model, selected, history, candidates = fit_fixed(train, sequences, mean, std, device, fold)
    else:
        model, selected, history, candidates = fit_sweep(train, val, sequences, mean, std, device, fold)
    # Первый доступ к внешнему test для модели — здесь, после fixed fit / inner choice.
    gru_scores = predict(model, test, sequences, mean, std, device)
    baseline_scores = length_scores(train, test, sequences)
    row_labels = np.asarray([int(r["historical_robust"] == "True") for r in test])
    gru_ids, family_labels, family_gru = family_points(test, gru_scores)
    length_ids, _, family_length = family_points(test, baseline_scores)
    assert gru_ids == length_ids
    private = [{"unit": "row", "fold": fold, "case_id": r["case_id"],
                "family_id": r["family_id"], "label": int(label),
                "gru_score": float(g), "length_only_score": float(b)}
               for r, label, g, b in zip(test, row_labels, gru_scores, baseline_scores)]
    private += [{"unit": "family", "fold": fold, "family_id": family,
                 "label": int(label), "gru_score": float(g), "length_only_score": float(b)}
                for family, label, g, b in zip(gru_ids, family_labels, family_gru, family_length)]
    public = {"fold": fold,
              "families": {"train": len(train_ids), "validation": len(val_ids),
                           "test": len(test_ids),
                           "test_positive": int(family_labels.sum())},
              "rows": {"train": len(train), "validation": len(val), "test": len(test)},
              "normalization": {"train_mean": mean.tolist(), "train_std": std.tolist()},
              "selected": selected, "train_history": history, "inner_candidates": candidates,
              "test": {"row": {"gru": binary_metrics(row_labels, gru_scores),
                               "length_only": binary_metrics(row_labels, baseline_scores)},
                       "family": {"gru": binary_metrics(family_labels, family_gru),
                                  "length_only": binary_metrics(family_labels, family_length)}},
              "wall_seconds": round(time.perf_counter() - started, 3)}
    return public, private


def write_private_oof(path, records):
    # .runtime исключён Git; JSONL содержит индивидуальные метки и вероятности.
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".pending")
    with pending.open("w", encoding="utf-8") as file:
        for item in records:
            file.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
    pending.replace(path)


def synthetic_smoke(mode, device):
    """Только искусственные числа: ни CSV, ни H5 здесь не открываются."""
    rng = np.random.default_rng(17)
    rows = [{"case_id": str(i), "family_id": str(i),
             "historical_robust": str(bool(i % 2))}
            for i in range(6)]
    sequences = {str(i): rng.normal(size=(3 + i, 3)).astype(np.float32) for i in range(6)}
    train, val = rows[:4], rows[4:]
    mean, std = train_normalization(train, sequences)
    if mode == "fixed":
        model, selected, history, candidates = fit_fixed(train, sequences, mean, std, device, fold=0)
    else:
        model, selected, history, candidates = fit_sweep(train, val, sequences, mean, std, device, fold=0)
    scores = predict(model, val, sequences, mean, std, device)
    assert len(scores) == 2 and np.isfinite(scores).all()
    print(json.dumps({"synthetic_only": True, "mode": mode, "device": device,
                      "input_size": model.gru.input_size,
                      "hidden_size": model.gru.hidden_size,
                      "selected": selected, "epochs": len(history),
                      "inner_candidates": len(candidates), "scores_shape": list(scores.shape)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fixed", "sweep"), required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--synthetic-smoke", action="store_true")
    args = parser.parse_args()
    device = device_from_arg(args.device)
    torch.set_num_threads(1)
    if args.synthetic_smoke:
        synthetic_smoke(args.mode, device)
        return
    rows, families = load_rows()
    sequences = load_sequences(rows)
    started = time.perf_counter()
    result = {"status": "completed", "mode": args.mode,
              "question": "output_metrics[0:3] full token sequence -> historical_robust",
              "settings": {"seed": SEED, "outer_folds": OUTER_FOLDS,
                           "inner_validation_fraction": INNER_VALIDATION_FRACTION,
                           "fixed": {"hidden": FIXED_HIDDEN, "lr": FIXED_LR,
                                     "epochs": FIXED_EPOCHS} if args.mode == "fixed" else None,
                           "sweep": {"hidden": list(HIDDEN_GRID), "lr": list(LR_GRID),
                                     "epoch_checkpoints": list(EPOCH_CHECKPOINTS),
                                     "selection": "minimum inner family log loss"}
                           if args.mode == "sweep" else None,
                           "requested_device": args.device, "actual_device": device,
                           "torch_version": torch.__version__,
                           "torch_build_cuda": torch.version.cuda,
                           "device_name": torch.cuda.get_device_name(0) if device == "cuda" else None,
                           "input_size": 3},
              "corpus": {"rows": len(rows), "families": len(families),
                         "positive_families": 36, "negative_families": 36,
                         "tokens": sum(map(len, sequences.values()))},
              "protocol": "same 10 StratifiedKFold family splits and seed as LSTM more-folds; "
                          "same inner eight families withheld from training; "
                          "fixed mode does not tune on inner validation; outer test used after fit/selection",
              "limitations": ["EOS-only selected corpus; historical label is not causal",
                              "only eight inner validation families for sweep selection",
                              "pooled OOF probabilities from different models may have different calibration",
                              "older LSTM run lacks private family-fold scores, so family-fold AUROC "
                              "cannot be directly paired without recovering predictions or rerunning",
                              "CUDA execution may not be bitwise identical across runs",
                              "previous work inspected this corpus and outer folds: exploratory evidence"],
              "folds": []}
    private = []
    for fold, train_ids, val_ids, test_ids in family_folds(families):
        print(f"fold {fold}/{OUTER_FOLDS}: train={len(train_ids)} val={len(val_ids)} "
              f"test={len(test_ids)} families", flush=True)
        public_fold, private_fold = run_fold(fold, train_ids, val_ids, test_ids,
                                             families, sequences, args.mode, device)
        result["folds"].append(public_fold)
        private.extend(private_fold)
    if len([r for r in private if r["unit"] == "row"]) != 417:
        raise ValueError("OOF не охватывает все 417 ответов")
    result["fold_mean_row"] = summarize_folds(result["folds"], "row")
    result["fold_mean_family"] = summarize_folds(result["folds"], "family")
    result["pooled_oof_family"] = pooled_family_summary(private)
    result["lstm_row_fold_reference"] = compare_lstm_row_folds(result["folds"], args.mode)
    result["total_wall_seconds"] = round(time.perf_counter() - started, 3)
    experiment = "output-metrics-gru-fixed-v1" if args.mode == "fixed" else "output-metrics-gru-sweep-v1"
    public_path = ROOT / "experiments" / experiment / "result.json"
    private_path = ROOT / ".runtime" / experiment / "oof.jsonl"
    # Сначала приватный OOF: без него публичный aggregate нельзя независимо пересчитать.
    write_private_oof(private_path, private)
    public_path.parent.mkdir(parents=True, exist_ok=True)
    public_path.write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                      allow_nan=False) + "\n", encoding="utf-8")
    print(f"aggregate: {public_path}; private OOF: {private_path}")


if __name__ == "__main__":
    main()
