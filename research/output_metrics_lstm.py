"""Проверка связи метрики выхода с исторической меткой семьи.

Запуск: .venv/Scripts/python.exe research/output_metrics_lstm.py
Быстрая проверка: добавьте --smoke. Значения опыта задаются аргументами ниже.
Это исследовательская модель для локального EOS-корпуса, не решение Codabench.
"""

import argparse
import csv
import json
import random
import time
from collections import defaultdict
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


# 4. Компактная архитектура: вход [время, 3], состояние [1, 1, hidden].
# Последнее состояние сводит всю последовательность к одному числу для ответа.
class SmallLSTM(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.lstm = nn.LSTM(input_size=3, hidden_size=hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, steps):
        _, (last, _) = self.lstm(steps.unsqueeze(0))
        return self.head(last[-1]).squeeze()


def score_rows(model, rows, sequences, mean, std):
    model.eval()
    scores = []
    with torch.no_grad():
        for row in rows:
            x = torch.from_numpy(((sequences[row["case_id"]] - mean) / std).astype(np.float32))
            scores.append(float(torch.sigmoid(model(x))))
    return np.asarray(scores)


# 5. Обучение без GPU; лучшая эпоха и порог выбираются только по validation.
def train_lstm(train, val, sequences, mean, std, hidden, epochs, lr, seed):
    torch.manual_seed(seed)
    model = SmallLSTM(hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    best_loss, best_state = float("inf"), None
    rng = random.Random(seed)
    history = []
    for epoch in range(epochs):
        epoch_started = time.perf_counter()
        order = train[:]
        rng.shuffle(order)
        model.train()
        losses = []
        for row in order:
            x = torch.from_numpy(((sequences[row["case_id"]] - mean) / std).astype(np.float32))
            y = torch.tensor(float(row["historical_robust"] == "True"))
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            if not torch.isfinite(loss):
                raise ValueError("NaN/Inf loss: опыт остановлен")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        val_score = score_rows(model, val, sequences, mean, std)
        val_y = labels_of(val)
        val_loss = float(np.mean(-val_y * np.log(np.clip(val_score, 1e-7, 1))
                                 - (1 - val_y) * np.log(np.clip(1 - val_score, 1e-7, 1))))
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)),
                        "val_loss": val_loss, "wall_seconds": round(time.perf_counter() - epoch_started, 3)})
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"epoch {epoch + 1}: train_loss={history[-1]['train_loss']:.4f} val_loss={val_loss:.4f}", flush=True)
    model.load_state_dict(best_state)
    return model, history


# 6. Длина — обязательный контроль: умеет ли сеть больше простого числа токенов?
def labels_of(rows):
    return np.asarray([int(r["historical_robust"] == "True") for r in rows])


def length_baseline(train, val, test, sequences):
    feature = lambda rows: np.asarray([[np.log1p(len(sequences[r["case_id"]]))] for r in rows])
    model = LogisticRegression().fit(feature(train), labels_of(train))
    return model.predict_proba(feature(val))[:, 1], model.predict_proba(feature(test))[:, 1]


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
    model, history = train_lstm(train, val, sequences, mean, std,
                                args.hidden, args.epochs, args.lr, args.seed + fold)
    lstm_val = score_rows(model, val, sequences, mean, std)
    lstm_test = score_rows(model, test, sequences, mean, std)
    length_val, length_test = length_baseline(train, val, test, sequences)
    result = {"fold": fold, "split": {"train_families": len(train_ids),
                                       "val_families": len(val_ids), "test_families": len(test_ids),
                                       "train_rows": len(train), "val_rows": len(val), "test_rows": len(test),
                                       "test_positive_families": sum(families[f][0]["historical_robust"] == "True"
                                                                     for f in test_ids)},
              "normalization": {"train_mean": mean.tolist(), "train_std": std.tolist()},
              "history": history, "models": {}}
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
            values = [fold["models"][model]["test"][metric] for fold in folds]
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--smoke", action="store_true", help="3 семьи каждого класса на часть")
    parser.add_argument("--folds", type=int, default=5, help="число внешних family folds; smoke использует 1 split")
    parser.add_argument("--result", type=Path, default=ROOT / "experiments/output-metrics-lstm-v1/result.json")
    args = parser.parse_args()
    if args.hidden < 1 or args.epochs < 1 or args.bootstrap < 1 or args.lr <= 0 or args.folds < 2:
        parser.error("hidden, epochs, bootstrap, lr > 0; folds >= 2")
    torch.set_num_threads(1)
    started = time.perf_counter()
    rows, families = load_rows()
    sequences = prepare_sequences(rows)
    answer = {"status": "smoke_only" if args.smoke else "completed_single_split",
              "question": "output_metrics[0:3] sequence -> historical_robust",
              "limitations": ["EOS-only selected corpus; selection bias is possible",
                              "historical family label is not a causal outcome",
                              "one family split cannot establish reliable generalization"],
              "settings": vars(args) | {"result": str(args.result), "device": "cpu", "input_size": 3},
              "corpus": {"rows": len(rows), "families": len(families),
                         "positive_families": sum(v[0]["historical_robust"] == "True" for v in families.values()),
                         "negative_families": sum(v[0]["historical_robust"] == "False" for v in families.values()),
                         "tokens": sum(map(len, sequences.values()))}}
    if args.smoke:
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
        answer["protocol"] = f"{args.folds}-fold stratified family CV; 20% of outer-train families as inner validation"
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
    answer["total_wall_seconds"] = round(time.perf_counter() - started, 3)
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(json.dumps(answer, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"result: {args.result}")


if __name__ == "__main__":
    main()
