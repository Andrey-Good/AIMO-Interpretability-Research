"""Masked attention/MLP means -> MLP. Compare the method and policy in this file.
CLI: python -m research.masked_mlp --name my-smoke-001 --seconds 5
The five-second default uses artificial data; it is only a technical check.
"""
from dataclasses import dataclass
import time
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from research import _support as io
from research._support import synthetic_fixture


@dataclass(frozen=True)
class Config:
    name: str = "masked-mlp-smoke-20261016"
    seed: int = 42
    device: str = "cpu"
    batch_size: int = 16
    hidden: int = 8
    learning_rate: float = 0.003
    weight_decay: float = 0.0
    max_seconds: float = 5.0  # cooperative FIT cap, excluding imports/IO/checkpoint saving
    max_epochs: int = 100000
    patience: int = 20
    min_delta: float = 1e-5
    threshold: float = 0.5
    technical_smoke: bool = True


def features(tensors: dict[str, Tensor], mask: Tensor) -> Tensor:
    """All observed tokens; mean separately per layer/channel. No fitted transform.

    attention/mlp [B,T,L,D], mask [B,T] -> concatenate means [B,2*L*D].
    masked_fill protects even against arbitrary/NaN values in padded slots.
    Calling code explicitly chooses all tokens; change the mask here for a Q view.
    """
    if mask.dtype != torch.bool or mask.ndim != 2 or not mask.any(dim=1).all():
        raise ValueError("Every example needs at least one observed token")
    means = []
    for key in ("attention", "mlp"):
        x = tensors[key]
        if x.ndim != 4 or x.shape[:2] != mask.shape:
            raise ValueError("Expected activations [B,T,L,D] and mask [B,T]")
        x = x.masked_fill(~mask[:, :, None, None], 0)
        means.append(x.sum(dim=1) / mask.sum(dim=1)[:, None, None])
    result = torch.cat(means, dim=-1).flatten(start_dim=1)
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite observed features")
    return result


class Head(nn.Module):
    def __init__(self, input_dim: int, hidden: int):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(input_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x).squeeze(-1)


def loss(logits: Tensor, y: Tensor) -> Tensor:
    """Ordinary row-weighted binary cross entropy; y never enters features."""
    if logits.shape != y.shape or logits.ndim != 1:
        raise ValueError("One target and logit per example required")
    return F.binary_cross_entropy_with_logits(logits, y)


@torch.no_grad()
def predict(head: nn.Module, batch: dict) -> Tensor:
    head.eval()
    logits = head(features(batch["tensors"], batch["mask"]))
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite predictions")
    return logits.sigmoid()


def metrics(p, y, families, threshold):
    """Row metrics; separately mean probability per family with equal family weight."""
    # Stop/checkpoint criterion is ROW log loss. Report family pooling separately.
    row_ll = float(F.binary_cross_entropy(p.clamp(1e-7, 1 - 1e-7), y))
    family_p, family_y = [], []
    for family in sorted(set(families)):
        indices = [i for i, group in enumerate(families) if group == family]
        if y[indices].unique().numel() != 1:
            raise ValueError("Contradictory labels inside a family")
        family_p.append(p[indices].mean())  # average probabilities, then threshold
        family_y.append(y[indices[0]])
    gp, gy = torch.stack(family_p), torch.stack(family_y)
    return dict(row_logloss=row_ll, row_accuracy=float(((p >= threshold) == y.bool()).float().mean()),
                   pooled_family_logloss=float(F.binary_cross_entropy(gp.clamp(1e-7, 1 - 1e-7), gy)),
                   pooled_family_accuracy=float(((gp >= threshold) == gy.bool()).float().mean()))


@torch.no_grad()
def evaluate(head, samples, config):
    probabilities, labels = [], []
    for batch in io.activation_batches(samples, list(range(len(samples))), config.batch_size, config.device):
        probabilities.append(predict(head, batch).cpu())
        labels.append(batch["y"].cpu())
    p, y = torch.cat(probabilities), torch.cat(labels)
    return p, metrics(p, y, [sample["family_id"] for sample in samples], config.threshold)


def run(config: Config, train: list[dict], validation: list[dict]) -> dict:
    """Read the scientific flow here; IO and bookkeeping live in support."""
    io.validate_recipe_inputs(config, train, validation)
    torch.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    first = io.collate_activations(train[:1], config.device)
    input_dim = features(first["tensors"], first["mask"]).shape[1]
    head = Head(input_dim, config.hidden).to(config.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    # Scheduler: none. No class weights, no normalization, no augmentation.
    with io.open_recipe_journal(config, __file__) as (record, private):
        io.record_recipe_inputs(private, train, validation)
        _, initial = evaluate(head, validation, config)
        best_ll, best_epoch = initial["row_logloss"], 0
        best = io.copy_weights(head)
        curve, updates, stale = [], 0, 0
        started = time.monotonic()  # imports, data IO and optimizer initialization excluded
        stop = "max_epochs"
        for epoch in range(1, config.max_epochs + 1):
            total, count = 0.0, 0
            order = torch.randperm(len(train), generator=generator).tolist()
            for batch in io.activation_batches(train, order, config.batch_size, config.device):
                if time.monotonic() - started >= config.max_seconds:
                    stop = "time_cap"
                    break
                head.train()
                x = features(batch["tensors"], batch["mask"])
                logits = head(x)
                value = loss(logits, batch["y"])
                if not torch.isfinite(value):
                    raise ValueError("Nonfinite training loss")
                optimizer.zero_grad(set_to_none=True)
                value.backward()
                io.check_gradients(head)
                optimizer.step()
                io.check_parameters(head)
                updates += 1
                total += float(value.detach()) * len(batch["y"])
                count += len(batch["y"])
            if stop == "time_cap":
                break  # no extra evaluation after the fit deadline
            _, valid_metrics = evaluate(head, validation, config)
            current = valid_metrics["row_logloss"]
            curve.append(dict(epoch=epoch, updates=updates, train_row_logloss=total / count, validation_row_logloss=current))
            if current < best_ll - config.min_delta:
                best_ll, best_epoch, stale = current, epoch, 0
                best = io.copy_weights(head)
            else:
                stale += 1
            if not config.technical_smoke and stale >= config.patience:
                stop = "validation_plateau"
                break
        fit_seconds = time.monotonic() - started
        if updates == 0:
            raise RuntimeError("Fit cap allowed no optimizer update")
        head.load_state_dict(best)
        p, validation_metrics = evaluate(head, validation, config)
        io.save_recipe_outputs(private, head, best, input_dim, config, validation, p, initial, curve, evaluate)
        io.record_recipe_summary(
            record, config, train, validation, stop=stop, fit_seconds=fit_seconds,
            updates=updates, curve=curve, best_epoch=best_epoch, metrics=validation_metrics,
        )
    return record


def main():
    io.recipe_main(Config, run, fields=("attention", "mlp"), layers=(0, 1), description=__doc__)


if __name__ == "__main__":
    main()
