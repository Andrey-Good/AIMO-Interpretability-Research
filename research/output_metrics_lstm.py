"""Проверка связи метрик выхода с исторической меткой семьи.

Запуск: .venv/Scripts/python.exe research/output_metrics_lstm.py --more-folds --device auto
Без --more-folds и --sweep повторяется исходная модель hidden=8, lr=0.001.
Быстрая проверка кода: добавьте --smoke (её метрики не научный результат).
CUDA wheel в этой .venv: uv pip install --python .venv/Scripts/python.exe
"torch==2.12.1+cu130" --index-url https://download.pytorch.org/whl/cu130

Карта файла: 1 — H5, 2 — последовательности, 3 — семьи и нормировка,
4 — LSTM, 5 — обучение, 6 — метрики и сравнение с длиной.
Все настройки запуска находятся сразу ниже. Модель локальная, не Codabench.
"""

import argparse
import csv
import json
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data/eos-corpus/ready.csv"

# Настройки легко менять здесь или аргументами командной строки.
DEFAULT_SEED = 42
DEFAULT_EPOCHS = 3
DEFAULT_FOLDS = 5
HIDDEN_GRID = (4, 8, 16, 32)
LR_GRID = (0.0003, 0.001, 0.003)
# Более долгий опыт: все три checkpoint снимаются с одной траектории обучения.
MORE_FOLDS = 10
INNER_VALIDATION_FRACTION = 0.12  # 8 семей из 64–65 внешних train-семей
MORE_HIDDEN_GRID = (8, 16, 32)
MORE_LR_GRID = (0.0003, 0.001, 0.003)
EPOCH_CHECKPOINTS = (3, 5, 7)
MORE_CPU_WORKERS = 2  # независимые внешние folds, без общей записи файлов


def resolve_device(requested):
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but this PyTorch build cannot use CUDA. "
                           "Check torch.version.cuda and torch.cuda.is_available().")
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


# 1. Читаем только локальные завершённые EOS-ответы.
def load_rows():
    with CSV.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError("ready.csv пуст")
    families = defaultdict(list)
    for row in rows:
        if row["historical_robust"] not in {"True", "False"}:
            raise ValueError("Неизвестная historical_robust")
        if not row["family_id"] or not row["case_id"]:
            raise ValueError("Пустой family_id или case_id")
        families[row["family_id"]].append(row)
    if len({r["case_id"] for r in rows}) != len(rows):
        raise ValueError("Повторный case_id")
    for family, variants in families.items():
        if len({r["historical_robust"] for r in variants}) != 1:
            raise ValueError(f"Разные метки внутри семьи {family}")
    return rows, families


def read_sequence(row):
    path = (CSV.parent / row["h5_path"]).resolve()
    if not path.is_relative_to(CSV.parent.resolve()):
        raise ValueError("Путь H5 выходит из каталога корпуса")
    with h5py.File(path, "r") as h5:
        x = h5["output_metrics"][:]
        if x.ndim != 2 or x.shape != (int(row["generated_tokens"]), 4):
            raise ValueError(f"Неверная форма output_metrics: {row['case_id']}: {x.shape}")
        if "generated_ids" not in h5 or len(h5["generated_ids"]) != len(x):
            raise ValueError(f"Число шагов не совпадает с generated_ids: {row['case_id']}")
    if len(x) == 0 or not np.isfinite(x).all():
        raise ValueError(f"Пустые или нечисловые метрики: {row['case_id']}")
    # [3] — policy log probability. При нашем deterministic greedy это log(1)=0.
    # При stochastic sampling канал имеет смысл; здесь проверяем предпосылку и убираем его.
    if not np.all(x[:, 3] == 0):
        raise ValueError(f"output_metrics[3] не равен нулю: {row['case_id']}")
    return x[:, :3].astype(np.float32, copy=False)


# 2. Длина каждого ответа сохраняется целиком. Один токен = один шаг LSTM.
# Ничего не нарезаем, не усредняем по времени и не дополняем нулями.
def prepare_sequences(rows):
    return {r["case_id"]: read_sequence(r) for r in rows}


# 3. Делим по family_id; варианты одной задачи не пересекают границы.
# Здесь используется только ready.csv: отдельный train-main-v2 holdout не читается.
def split_families(families, seed):
    ids = sorted(families)
    labels = [int(families[f][0]["historical_robust"] == "True") for f in ids]
    train, other = train_test_split(ids, test_size=0.4, random_state=seed, stratify=labels)
    other_labels = [int(families[f][0]["historical_robust"] == "True") for f in other]
    val, test = train_test_split(other, test_size=0.5, random_state=seed, stratify=other_labels)
    parts = [set(train), set(val), set(test)]
    if any(parts[i] & parts[j] for i in range(3) for j in range(i + 1, 3)):
        raise AssertionError("Утечка family_id")
    return [sorted(p) for p in parts]


def select_rows(families, ids, sequences, smoke):
    rows = [r for f in ids for r in families[f]]
    if smoke:
        # Только проверка исполнимости: по три семьи каждого класса и самый короткий
        # вариант каждой. Этот отбор по длине не годится для научной оценки.
        chosen = []
        for label in ("False", "True"):
            candidates = [f for f in ids if families[f][0]["historical_robust"] == label]
            candidates.sort(key=lambda f: min(len(sequences[r["case_id"]]) for r in families[f]))
            for f in candidates[:3]:
                chosen.append(min(families[f], key=lambda r: len(sequences[r["case_id"]])))
        rows = chosen
    return rows


def normalize(sequences, train_rows):
    # Статистика каждого канала считается только по токенам train.
    n = sum(len(sequences[r["case_id"]]) for r in train_rows)
    mean = sum((sequences[r["case_id"]].astype(np.float64).sum(axis=0)
                for r in train_rows), np.zeros(3)) / n
    var = sum((((sequences[r["case_id"]] - mean) ** 2).sum(axis=0)
               for r in train_rows), np.zeros(3)) / n
    std = np.maximum(np.sqrt(var), 1e-6)
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("Некорректная нормировка")
    return mean, std


# 4. Компактная архитектура: вход [время, 3]. LSTM хранит h (выход) и c
# (память ячейки); оба имеют форму [слои=1, ответы=1, hidden_size].
# Последний h сводит весь ответ к одному числу для двоичной метки.
class SmallLSTM(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.lstm = nn.LSTM(input_size=3, hidden_size=hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, steps):
        _, (last_h, last_c) = self.lstm(steps.unsqueeze(0))
        return self.head(last_h[-1]).squeeze()


def score_rows(model, rows, sequences, mean, std, device="cpu"):
    model.eval()
    scores = []
    with torch.no_grad():
        for row in rows:
            x = torch.from_numpy(((sequences[row["case_id"]] - mean) / std).astype(np.float32)).to(device)
            scores.append(float(torch.sigmoid(model(x)).detach().cpu()))
    return np.asarray(scores)


# 5. Обучение без GPU; лучшая эпоха и порог выбираются только по validation.
def train_lstm(train, val, sequences, mean, std, hidden, epochs, lr, seed, device="cpu"):
    torch.manual_seed(seed)
    model = SmallLSTM(hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    best_loss, best_state = float("inf"), None
    rng = random.Random(seed)
    history = []
    for epoch in range(epochs):
        epoch_started = time.perf_counter()
        train_loss = train_one_epoch(model, optimizer, criterion, train, sequences, mean, std, rng, device)
        val_score = score_rows(model, val, sequences, mean, std, device)
        val_y = labels_of(val)
        val_loss = float(np.mean(-val_y * np.log(np.clip(val_score, 1e-7, 1))
                                 - (1 - val_y) * np.log(np.clip(1 - val_score, 1e-7, 1))))
        history.append({"epoch": epoch + 1, "train_loss": train_loss,
                        "val_loss": val_loss, "wall_seconds": round(time.perf_counter() - epoch_started, 3)})
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"epoch {epoch + 1}: train_loss={history[-1]['train_loss']:.4f} val_loss={val_loss:.4f}", flush=True)
    model.load_state_dict(best_state)
    return model, history


def train_one_epoch(model, optimizer, criterion, train, sequences, mean, std, rng, device):
    """Все токены каждого ответа проходят LSTM; градиент обновляется после ответа."""
    order = train[:]
    rng.shuffle(order)
    model.train()
    losses = []
    for row in order:
        x = torch.from_numpy(((sequences[row["case_id"]] - mean) / std).astype(np.float32)).to(device)
        y = torch.tensor(float(row["historical_robust"] == "True"), device=device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        if not torch.isfinite(loss):
            raise ValueError("NaN/Inf loss: опыт остановлен")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses))


def train_checkpoint_trajectory(train, val, sequences, mean, std, hidden, lr, seed, device):
    """Один запуск для пары hidden/lr; оценки только в заданные эпохи."""
    torch.manual_seed(seed)
    model = SmallLSTM(hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    rng = random.Random(seed)
    checkpoints = []
    trajectory_started = time.perf_counter()
    for epoch in range(1, max(EPOCH_CHECKPOINTS) + 1):
        train_loss = train_one_epoch(model, optimizer, criterion, train, sequences, mean, std, rng, device)
        if epoch in EPOCH_CHECKPOINTS:
            probabilities = score_rows(model, val, sequences, mean, std, device)
            family_score = family_validation(val, probabilities)
            checkpoints.append({"epoch": epoch, "train_loss": train_loss,
                                "validation": family_score,
                                "wall_seconds_through_checkpoint": round(
                                    time.perf_counter() - trajectory_started, 3),
                                "weights": {k: v.detach().clone() for k, v in model.state_dict().items()},
                                "validation_probabilities": probabilities})
            print(f"    epoch {epoch}: train_loss={train_loss:.4f} "
                  f"family_val_loss={family_score['family_log_loss']:.4f}", flush=True)
    return checkpoints


# 6. Длина — обязательный контроль: умеет ли сеть больше простого числа токенов?
def labels_of(rows):
    return np.asarray([int(r["historical_robust"] == "True") for r in rows])


def length_baseline(train, val, test, sequences):
    feature = lambda rows: np.asarray([[np.log1p(len(sequences[r["case_id"]]))] for r in rows])
    model = LogisticRegression().fit(feature(train), labels_of(train))
    return model.predict_proba(feature(val))[:, 1], model.predict_proba(feature(test))[:, 1]


def family_validation(rows, scores):
    """Один голос на семью: средняя вероятность её вариантов."""
    _, y, p = family_points(rows, scores)
    clipped = np.clip(p, 1e-7, 1 - 1e-7)
    loss = float(np.mean(-y * np.log(clipped) - (1 - y) * np.log(1 - clipped)))
    return {"family_auroc": float(roc_auc_score(y, p)),
            "family_pr_auc": float(average_precision_score(y, p)),
            "family_log_loss": loss}


def family_points(rows, scores):
    groups = defaultdict(list)
    for row, score in zip(rows, scores):
        groups[row["family_id"]].append((int(row["historical_robust"] == "True"), float(score)))
    ids = list(groups)
    y = np.asarray([items[0][0] for items in groups.values()])
    p = np.asarray([np.mean([score for _, score in items]) for items in groups.values()])
    return ids, y, p


def family_threshold(rows, scores):
    _, y, p = family_points(rows, scores)
    ordered = np.sort(np.unique(p))
    candidates = np.r_[0, (ordered[:-1] + ordered[1:]) / 2, 1]
    return float(max(candidates, key=lambda t: (balanced_accuracy_score(y, p >= t), -abs(t - 0.5))))


def choose_threshold(rows, scores):
    y = labels_of(rows)
    candidates = np.r_[0, (np.sort(np.unique(scores))[:-1] + np.sort(np.unique(scores))[1:]) / 2, 1]
    return float(max(candidates, key=lambda t: (balanced_accuracy_score(y, scores >= t), -abs(t - 0.5))))


def metrics(rows, scores, threshold):
    y = labels_of(rows)
    pred = scores >= threshold
    result = {"rows": len(rows), "families": len({r["family_id"] for r in rows}),
              "positive_rows": int(y.sum()), "threshold_from_validation": threshold,
              "accuracy": float(accuracy_score(y, pred)),
              "balanced_accuracy": float(balanced_accuracy_score(y, pred))}
    result["auroc"] = float(roc_auc_score(y, scores)) if len(set(y)) == 2 else None
    result["pr_auc"] = float(average_precision_score(y, scores)) if len(set(y)) == 2 else None
    return result


def family_bootstrap(rows, scores, threshold, seed, repeats):
    # Перевыбираем семьи внутри каждого класса: варианты одной задачи зависимы,
    # а сохранение обоих классов делает AUROC и balanced accuracy определёнными.
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["family_id"]].append(i)
    by_class = defaultdict(list)
    for family, positions in groups.items():
        by_class[rows[positions[0]]["historical_robust"]].append(family)
    rng = np.random.default_rng(seed)
    draws = defaultdict(list)
    for _ in range(repeats):
        chosen = [f for label in ("False", "True")
                  for f in rng.choice(by_class[label], len(by_class[label]), replace=True)]
        positions = [i for f in chosen for i in groups[f]]
        m = metrics([rows[i] for i in positions], scores[positions], threshold)
        for key in ("accuracy", "balanced_accuracy", "auroc", "pr_auc"):
            if m[key] is not None:
                draws[key].append(m[key])
    return {k: ([float(np.quantile(v, .025)), float(np.quantile(v, .975))] if v else None)
            for k, v in draws.items()}


def evaluate_fold(families, sequences, train_ids, val_ids, test_ids, args, fold):
    fold_started = time.perf_counter()
    assert not (set(train_ids) & set(val_ids) | set(train_ids) & set(test_ids)
                | set(val_ids) & set(test_ids))
    train = select_rows(families, train_ids, sequences, args.smoke)
    val = select_rows(families, val_ids, sequences, args.smoke)
    test = select_rows(families, test_ids, sequences, args.smoke)
    if any(not {0, 1}.issubset(set(labels_of(part))) for part in (train, val, test)):
        raise ValueError("В одной из частей нет обоих классов")
    mean, std = normalize(sequences, train)
    candidates = [(args.hidden, args.lr)]
    if args.sweep:
        candidates = [(hidden, lr) for hidden in HIDDEN_GRID for lr in LR_GRID]
    inner_scores = []
    best_key, best_model, best_val, best_history, best_pair = None, None, None, None, None
    for hidden, lr in candidates:
        print(f"  hidden={hidden} lr={lr:g}", flush=True)
        model, history = train_lstm(train, val, sequences, mean, std,
                                    hidden, args.epochs, lr, args.seed + fold,
                                    args.actual_device)
        validation = score_rows(model, val, sequences, mean, std, args.actual_device)
        family_score = family_validation(val, validation)
        # Параметры выбирает только inner validation. AUROC — главный критерий,
        # log loss разрешает ничью; меньшая сеть и lr разрешают полную ничью.
        key = (family_score["family_auroc"], -family_score["family_log_loss"], -hidden, -lr)
        inner_scores.append({"hidden": hidden, "lr": lr, "best_epoch": min(
            history, key=lambda item: item["val_loss"])["epoch"],
            "validation": family_score, "epoch_history": history})
        if best_key is None or key > best_key:
            best_key, best_model, best_val, best_history, best_pair = (
                key, model, validation, history, {"hidden": hidden, "lr": lr})
    # Внешний тест открывается ровно после выбора пары и лучшей эпохи.
    model, history, lstm_val = best_model, best_history, best_val
    lstm_test = score_rows(model, test, sequences, mean, std, args.actual_device)
    length_val, length_test = length_baseline(train, val, test, sequences)
    result = {"fold": fold, "split": {"train_families": len(train_ids),
                                       "val_families": len(val_ids), "test_families": len(test_ids),
                                       "train_rows": len(train), "val_rows": len(val), "test_rows": len(test),
                                       "test_positive_families": sum(families[f][0]["historical_robust"] == "True"
                                                                     for f in test_ids)},
              "normalization": {"train_mean": mean.tolist(), "train_std": std.tolist()},
              "history": history, "selected_pair": best_pair,
              "inner_candidates": inner_scores, "models": {}}
    for name, validation, prediction in (("lstm", lstm_val, lstm_test),
                                         ("length_only", length_val, length_test)):
        threshold = choose_threshold(val, validation)
        result["models"][name] = {"validation": metrics(val, validation, threshold),
                                   "test": metrics(test, prediction, threshold),
                                   "test_family_bootstrap_95pct": family_bootstrap(
                                       test, prediction, threshold, args.seed + fold, args.bootstrap)}
    result["wall_seconds"] = round(time.perf_counter() - fold_started, 3)
    return result


def summarize_folds(folds):
    summary = {}
    for model in ("lstm", "length_only"):
        summary[model] = {}
        for metric in ("auroc", "pr_auc", "accuracy", "balanced_accuracy"):
            values = [fold["models"][model]["test" if "test" in fold["models"][model]
                                             else "test_rows"][metric] for fold in folds]
            if any(v is None for v in values):
                summary[model][metric] = None
            else:
                summary[model][metric] = {"fold_mean": float(np.mean(values)),
                                          "fold_sd": float(np.std(values, ddof=1)),
                                          "fold_values": values}
    summary["lstm_minus_length_only"] = {}
    for metric in ("auroc", "pr_auc", "accuracy", "balanced_accuracy"):
        lstm = summary["lstm"][metric]
        baseline = summary["length_only"][metric]
        if lstm is None or baseline is None:
            summary["lstm_minus_length_only"][metric] = None
        else:
            values = np.asarray(lstm["fold_values"]) - np.asarray(baseline["fold_values"])
            summary["lstm_minus_length_only"][metric] = {"fold_mean": float(np.mean(values)),
                                                            "fold_sd": float(np.std(values, ddof=1)),
                                                            "fold_values": values.tolist()}
    return summary


def evaluate_more_fold(families, sequences, train_ids, val_ids, test_ids, args, fold):
    """Вся настройка внутри fold; тест читается моделью лишь после выбора."""
    started = time.perf_counter()
    if set(train_ids) & set(val_ids) or set(train_ids) & set(test_ids) or set(val_ids) & set(test_ids):
        raise ValueError("Утечка family_id между train/validation/test")
    train = select_rows(families, train_ids, sequences, args.smoke)
    val = select_rows(families, val_ids, sequences, args.smoke)
    test = select_rows(families, test_ids, sequences, args.smoke)
    if any(set(labels_of(part)) != {0, 1} for part in (train, val, test)):
        raise ValueError("В одной из частей нет обоих классов")
    mean, std = normalize(sequences, train)
    candidates = []
    best_key, best_weights, best_pair, best_validation = None, None, None, None
    for hidden in MORE_HIDDEN_GRID:
        for lr in MORE_LR_GRID:
            print(f"fold {fold}: hidden={hidden} lr={lr:g}", flush=True)
            trajectory = train_checkpoint_trajectory(train, val, sequences, mean, std,
                                                     hidden, lr, args.seed + fold,
                                                     args.actual_device)
            for checkpoint in trajectory:
                epoch = checkpoint["epoch"]
                family = checkpoint["validation"]
                # При восьми val-семьях AUROC слишком дискретна (по четыре
                # каждого класса). Log loss учитывает качество вероятностей.
                key = (-family["family_log_loss"], family["family_auroc"],
                       -hidden, -lr, -epoch)
                candidates.append({"hidden": hidden, "lr": lr, "epoch": epoch,
                                   "train_loss": checkpoint["train_loss"],
                                   "validation": family,
                                   "wall_seconds_through_checkpoint": checkpoint[
                                       "wall_seconds_through_checkpoint"]})
                if best_key is None or key > best_key:
                    best_key = key
                    best_weights = checkpoint["weights"]
                    best_pair = {"hidden": hidden, "lr": lr, "epoch": epoch}
                    best_validation = checkpoint["validation_probabilities"]
    model = SmallLSTM(best_pair["hidden"]).to(args.actual_device)
    model.load_state_dict(best_weights)
    lstm_test = score_rows(model, test, sequences, mean, std, args.actual_device)
    length_val, length_test = length_baseline(train, val, test, sequences)
    fold_result = {"fold": fold,
                   "split": {"train_families": len(train_ids), "val_families": len(val_ids),
                             "test_families": len(test_ids), "train_rows": len(train),
                             "val_rows": len(val), "test_rows": len(test),
                             "train_positive_families": sum(families[f][0]["historical_robust"] == "True"
                                                            for f in train_ids),
                             "val_positive_families": sum(families[f][0]["historical_robust"] == "True"
                                                          for f in val_ids),
                             "test_positive_families": sum(families[f][0]["historical_robust"] == "True"
                                                           for f in test_ids)},
                   "normalization": {"train_mean": mean.tolist(), "train_std": std.tolist()},
                   "selected": best_pair, "inner_candidates": candidates, "models": {}}
    point_rows = {}
    for name, validation, prediction in (("lstm", best_validation, lstm_test),
                                         ("length_only", length_val, length_test)):
        threshold = family_threshold(val, validation)
        fold_result["models"][name] = {"test_rows": metrics(test, prediction, threshold)}
        ids, labels, family_scores = family_points(test, prediction)
        for family, label, score in zip(ids, labels, family_scores):
            item = point_rows.setdefault(family, {"family_id": family, "label": int(label)})
            item[name + "_score"] = float(score)
            item[name + "_pred"] = int(score >= threshold)
    fold_result["wall_seconds"] = round(time.perf_counter() - started, 3)
    # Сырые семейные предсказания остаются только в памяти главного процесса.
    return fold_result, list(point_rows.values())


def run_more_fold(job):
    """Независимый CPU процесс для одного fold; он ничего не пишет на диск."""
    fold, train_ids, val_ids, test_ids, args = job
    torch.set_num_threads(1)
    rows, families = load_rows()
    sequences = prepare_sequences(rows)
    return evaluate_more_fold(families, sequences, train_ids, val_ids, test_ids, args, fold)


def pooled_family_metrics(y, score, prediction):
    return {"auroc": float(roc_auc_score(y, score)),
            "pr_auc": float(average_precision_score(y, score)),
            "accuracy": float(accuracy_score(y, prediction)),
            "balanced_accuracy": float(balanced_accuracy_score(y, prediction))}


def summarize_oof_family(points, repeats, seed):
    """Каждая семья один раз в OOF; bootstrap перевыбирает целые семьи парами."""
    if len({p["family_id"] for p in points}) != len(points):
        raise ValueError("Одна семья повторилась во внешнем тесте")
    y = np.asarray([p["label"] for p in points])
    if set(y) != {0, 1}:
        raise ValueError("Pooled OOF содержит только один класс")
    arrays = {name: (np.asarray([p[name + "_score"] for p in points]),
                     np.asarray([p[name + "_pred"] for p in points]))
              for name in ("lstm", "length_only")}
    observed = {name: pooled_family_metrics(y, *values) for name, values in arrays.items()}
    keys = ("auroc", "pr_auc", "accuracy", "balanced_accuracy")
    observed["lstm_minus_length_only"] = {k: observed["lstm"][k] - observed["length_only"][k]
                                           for k in keys}
    rng = np.random.default_rng(seed)
    positions = {label: np.flatnonzero(y == label) for label in (0, 1)}
    draws = {name: defaultdict(list) for name in observed}
    for _ in range(repeats):
        sample = np.concatenate([rng.choice(positions[label], len(positions[label]), replace=True)
                                 for label in (0, 1)])
        scores = {name: pooled_family_metrics(y[sample], values[0][sample], values[1][sample])
                  for name, values in arrays.items()}
        for key in keys:
            for name in arrays:
                draws[name][key].append(scores[name][key])
            draws["lstm_minus_length_only"][key].append(
                scores["lstm"][key] - scores["length_only"][key])
    return {"families": len(points), "positive_families": int(y.sum()),
            "negative_families": int(len(y) - y.sum()),
            "models": {name: {"metrics": observed[name],
                              "family_bootstrap_95pct": {
                                  key: [float(np.quantile(draws[name][key], 0.025)),
                                        float(np.quantile(draws[name][key], 0.975))]
                                  for key in keys}}
                       for name in observed}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--hidden", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--smoke", action="store_true", help="3 семьи каждого класса на часть")
    parser.add_argument("--sweep", action="store_true", help="12 пар hidden × lr, выбор внутри каждого fold")
    parser.add_argument("--more-folds", action="store_true", help="10 folds; 8 inner val families; epoch checkpoints")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--folds", type=int, default=None,
                        help="число внешних family folds; smoke использует 1 split")
    parser.add_argument("--result", type=Path, default=None)
    args = parser.parse_args()
    if args.sweep and args.more_folds:
        parser.error("Выберите один режим: --sweep или --more-folds")
    if args.folds is None:
        args.folds = MORE_FOLDS if args.more_folds else DEFAULT_FOLDS
    if args.hidden < 1 or args.epochs < 1 or args.bootstrap < 1 or args.lr <= 0 or args.folds < 2:
        parser.error("hidden, epochs, bootstrap, lr > 0; folds >= 2")
    args.actual_device = resolve_device(args.device)
    if args.actual_device == "cuda":
        torch.cuda.set_device(0)
    torch.set_num_threads(1)
    started = time.perf_counter()
    if args.result is None:
        name = ("output-metrics-lstm-more-folds-v1" if args.more_folds else
                "output-metrics-lstm-sweep-v1" if args.sweep else "output-metrics-lstm-v1")
        args.result = ROOT / "experiments" / name / "result.json"
    rows, families = load_rows()
    sequences = prepare_sequences(rows)
    answer = {"status": "smoke_only" if args.smoke else "completed_single_split",
              "question": "output_metrics[0:3] sequence -> historical_robust",
              "limitations": ["EOS-only selected corpus; selection bias is possible",
                              "historical family label is not a causal outcome",
                              "only 12 inner validation families per fold; estimates may be unstable"],
              "settings": vars(args) | {"result": str(args.result), "input_size": 3,
                                         "torch_version": torch.__version__,
                                         "torch_build_cuda": torch.version.cuda,
                                         "device_name": torch.cuda.get_device_name(0)
                                         if args.actual_device == "cuda" else None},
              "corpus": {"rows": len(rows), "families": len(families),
                         "positive_families": sum(v[0]["historical_robust"] == "True" for v in families.values()),
                         "negative_families": sum(v[0]["historical_robust"] == "False" for v in families.values()),
                         "tokens": sum(map(len, sequences.values()))}}
    if args.sweep:
        answer["limitations"].append(
            "outer folds were already inspected in the earlier fixed-model study; "
            "this comparison is exploratory, not an untouched confirmation")
        answer["search"] = {"hidden_sizes": list(HIDDEN_GRID), "learning_rates": list(LR_GRID),
                            "selection": "highest inner family AUROC; tie: lower family log loss, "
                                         "then smaller hidden and learning rate",
                            "epoch_selection": "lowest inner row-level log loss",
                            "outer_test": "only the selected model is scored"}
    if args.more_folds:
        # В этом режиме значения hidden/lr/epochs задаёт search, а не флаги
        # одиночной модели; не записываем неиспользованные defaults как настройки.
        for name in ("hidden", "lr", "epochs"):
            answer["settings"].pop(name)
        answer["limitations"] = ["EOS-only selected corpus; selection bias is possible",
                                 "historical family label is not a causal outcome",
                                 "only eight inner validation families; hyperparameter choice is noisy",
                                 "pooled OOF scores come from different trained models and may differ in calibration",
                                 "earlier studies already inspected this corpus and related folds; exploratory, "
                                 "not a fresh confirmation"]
        answer["search"] = {"hidden_sizes": list(MORE_HIDDEN_GRID),
                            "learning_rates": list(MORE_LR_GRID),
                            "epoch_checkpoints": list(EPOCH_CHECKPOINTS),
                            "selection": "lowest inner family log loss; tie: higher family AUROC, "
                                         "then smaller hidden, learning rate, and epoch",
                            "training": "one trajectory per hidden/lr pair, checkpoint at each listed epoch",
                            "outer_test": "only selected checkpoint is scored"}
        answer["protocol"] = (f"{args.folds}-fold stratified family CV; "
                              f"{INNER_VALIDATION_FRACTION:.0%} of outer-train families "
                              "for inner validation; no family crosses parts")
        jobs = []
        if args.smoke:
            train_ids, val_ids, test_ids = split_families(families, args.seed)
            jobs.append((0, train_ids, val_ids, test_ids, args))
            answer["protocol"] += "; smoke selects shortest variants only"
        else:
            ids = sorted(families)
            y = [int(families[f][0]["historical_robust"] == "True") for f in ids]
            cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
            for fold, (outer_train, outer_test) in enumerate(cv.split(ids, y), start=1):
                eligible = [ids[i] for i in outer_train]
                train_ids, val_ids = train_test_split(
                    eligible, test_size=INNER_VALIDATION_FRACTION,
                    stratify=[y[i] for i in outer_train], random_state=args.seed + fold)
                jobs.append((fold, train_ids, val_ids, [ids[i] for i in outer_test], args))
        completed = []
        try:
            if args.actual_device == "cuda" or args.smoke:
                # На одной GPU не запускаем несколько folds одновременно.
                for fold, train_ids, val_ids, test_ids, _ in jobs:
                    print(f"fold {fold}/{len(jobs)}: train={len(train_ids)} "
                          f"val={len(val_ids)} test={len(test_ids)} families", flush=True)
                    completed.append(evaluate_more_fold(families, sequences, train_ids,
                                                        val_ids, test_ids, args, fold))
            else:
                # Два независимых CPU процесса; H5 читается локально каждым,
                # файлы результатов пишет только главный процесс после сборки.
                with ProcessPoolExecutor(max_workers=MORE_CPU_WORKERS) as executor:
                    futures = [executor.submit(run_more_fold, job) for job in jobs]
                    for future in as_completed(futures):
                        result = future.result()
                        print(f"fold {result[0]['fold']}/{len(jobs)} completed", flush=True)
                        completed.append(result)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                answer["status"] = "failed_oom"
                answer["failure"] = str(exc).splitlines()[0][:400]
                answer["completed_folds"] = len(completed)
                args.result.parent.mkdir(parents=True, exist_ok=True)
                args.result.write_text(json.dumps(answer, ensure_ascii=False, indent=2,
                                                  allow_nan=False) + "\n", encoding="utf-8")
            raise
        completed.sort(key=lambda item: item[0]["fold"])
        answer["status"] = "smoke_only" if args.smoke else "completed_group_cv_with_inner_search"
        answer["folds"] = [item[0] for item in completed]
        answer["fold_summary_rows"] = summarize_folds(answer["folds"]) if not args.smoke else None
        points = [point for _, fold_points in completed for point in fold_points]
        answer["pooled_oof_family"] = summarize_oof_family(points, args.bootstrap, args.seed)
    elif args.smoke:
        train_ids, val_ids, test_ids = split_families(families, args.seed)
        answer["protocol"] = "single family split; shortest variants selected for smoke only"
        answer["folds"] = [evaluate_fold(families, sequences, train_ids, val_ids, test_ids, args, 0)]
    else:
        # Один внешний StratifiedKFold: каждая семья ровно один раз в тесте.
        # Внутренний validation выделяется из оставшихся семей; test не выбирает
        # эпоху, порог, нормировку или архитектуру. LOFO потребовал бы 72 обучений.
        ids = sorted(families)
        y = [int(families[f][0]["historical_robust"] == "True") for f in ids]
        cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        answer["status"] = "completed_group_cross_validation"
        answer["protocol"] = (f"{args.folds}-fold stratified family CV; 20% of outer-train families "
                              "as inner validation; outer test used once after inner selection")
        answer["folds"] = []
        for fold, (outer_train, outer_test) in enumerate(cv.split(ids, y), start=1):
            eligible = [ids[i] for i in outer_train]
            inner_y = [y[i] for i in outer_train]
            train_ids, val_ids = train_test_split(eligible, test_size=0.2,
                                                  stratify=inner_y, random_state=args.seed + fold)
            test_ids = [ids[i] for i in outer_test]
            print(f"fold {fold}/{args.folds}: train={len(train_ids)} val={len(val_ids)} test={len(test_ids)} families", flush=True)
            answer["folds"].append(evaluate_fold(families, sequences, train_ids, val_ids,
                                                 test_ids, args, fold))
        answer["fold_summary"] = summarize_folds(answer["folds"])
        if args.sweep:
            reference = ROOT / "experiments/output-metrics-lstm-v1/result.json"
            if reference.exists():
                previous = json.loads(reference.read_text(encoding="utf-8"))
                answer["reference_fixed_model"] = {
                    "path": str(reference.relative_to(ROOT)),
                    "settings": {"hidden": previous["settings"]["hidden"],
                                 "lr": previous["settings"]["lr"],
                                 "epochs": previous["settings"]["epochs"]},
                    "fold_summary": previous["fold_summary"],
                    "sweep_minus_fixed_auroc": float(
                        answer["fold_summary"]["lstm"]["auroc"]["fold_mean"]
                        - previous["fold_summary"]["lstm"]["auroc"]["fold_mean"])}
    answer["total_wall_seconds"] = round(time.perf_counter() - started, 3)
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(json.dumps(answer, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"result: {args.result}")


if __name__ == "__main__":
    main()
