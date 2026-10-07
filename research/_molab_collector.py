"""Lossless, hook-verified autoregressive collector for molab AIMO traces.

The caller loads the model and tokenizer and supplies a bounded sink. Each
forward pass is checked for complete token/layer coverage; activations are
copied to CPU in their source dtype before entering the bounded chunk buffer.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, is_dataclass
import hashlib
import inspect
import json
from pathlib import Path
import time
import uuid
from typing import Any, Callable, Mapping

import numpy as np

from ._molab_io import native_bits


COLLECTOR_VERSION = "molab-collector-v1"
TOP20 = 20
_SUPPORTED_CHUNK_SIZES = (64, 128)


@dataclass(frozen=True)
class CollectorSettings:
    """Visible generation and storage settings for one immutable case."""

    seed: int = 0
    temperature: float = 1.0
    top_k: int = 40
    top_p: float = 0.95
    max_new_tokens: int = 100_000
    chunk_tokens: int = 128
    prefill_chunk_tokens: int = 128
    model_context_cap: int | None = None
    verify_reconstruction: bool | None = None

    def validate(self) -> None:
        if self.temperature != 1.0 or self.top_k != 40 or self.top_p != 0.95:
            raise ValueError("The molab generation contract fixes temperature=1, top_k=40, top_p=0.95")
        if self.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be nonnegative")
        if self.chunk_tokens not in _SUPPORTED_CHUNK_SIZES:
            raise ValueError("chunk_tokens must be 64 or 128")
        if self.prefill_chunk_tokens not in _SUPPORTED_CHUNK_SIZES:
            raise ValueError("prefill_chunk_tokens must be 64 or 128")
        if self.model_context_cap is not None and self.model_context_cap < 1:
            raise ValueError("model_context_cap must be positive")


@dataclass(frozen=True)
class CollectionResult:
    status: str
    metadata: dict[str, Any]
    chunks_written: int
    tokens_captured: int


class _ReferenceMismatch(RuntimeError):
    pass


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _settings_values(settings: Any) -> dict[str, Any]:
    if isinstance(settings, CollectorSettings):
        return asdict(settings)
    if is_dataclass(settings):
        return asdict(settings)
    if isinstance(settings, Mapping):
        return dict(settings)
    if hasattr(settings, "__dict__"):
        return dict(vars(settings))
    raise TypeError("settings must be CollectorSettings, a dataclass, or a mapping")


def _normalized_settings(settings: Any) -> CollectorSettings:
    raw = _settings_values(settings)
    known = {field.name for field in fields(CollectorSettings)}
    result = CollectorSettings(**{key: value for key, value in raw.items() if key in known})
    result.validate()
    return result


def settings_hash(settings: Any, *, chat_template: str, chat_template_name: str | None = None) -> str:
    """Stable hash helper for immutable case identities."""
    normalized = _normalized_settings(settings)
    payload = {
        "settings": asdict(normalized),
        "chat_template": chat_template,
        "chat_template_name": chat_template_name,
    }
    return hashlib.sha256(json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")).hexdigest()


def _first_tensor(value: Any, where: str):
    import torch

    if torch.is_tensor(value):
        return value
    if isinstance(value, (tuple, list)):
        for item in value:
            try:
                return _first_tensor(item, where)
            except TypeError:
                continue
    raise TypeError(f"{where} did not expose a tensor")


def _input_tensor(args: tuple, kwargs: dict, where: str):
    value = kwargs.get("hidden_states")
    if value is None and args:
        value = args[0]
    return _first_tensor(value, where)


def _module_path(model: Any, target: Any) -> str:
    for name, module in model.named_modules():
        if module is target:
            return name or "<root>"
    return "<unresolved>"


def _core_model(model: Any):
    core = getattr(model, "model", None)
    if core is None:
        core = getattr(model, "language_model", None)
    if core is None:
        raise TypeError("Expected a causal LM with model/language_model decoder")
    if hasattr(core, "language_model"):
        core = core.language_model
    if not hasattr(core, "layers"):
        nested = getattr(core, "model", None)
        if nested is not None and hasattr(nested, "layers"):
            core = nested
    if not hasattr(core, "layers") or not hasattr(core, "norm"):
        raise TypeError("Unsupported decoder layout: expected layers and final norm")
    return core


def _context_cap(model: Any, core: Any, settings: CollectorSettings) -> tuple[int, str]:
    if settings.model_context_cap is not None:
        return settings.model_context_cap, "settings.model_context_cap"
    candidates = [getattr(core, "config", None), getattr(model, "config", None)]
    for config in tuple(candidates):
        if config is not None:
            candidates.append(getattr(config, "text_config", None))
    for config in candidates:
        if config is None:
            continue
        for attr in ("max_position_embeddings", "max_sequence_length", "n_positions", "seq_length"):
            value = getattr(config, attr, None)
            if isinstance(value, int) and value > 0:
                return value, f"{type(config).__name__}.{attr}"
    raise ValueError("Model context cap is unavailable; pass settings.model_context_cap explicitly")


def _choose_chat_template(tokenizer: Any, case: Any) -> tuple[str, str | None]:
    explicit = _get(case, "chat_template")
    template_name = _get(case, "chat_template_name")
    available = explicit if explicit is not None else getattr(tokenizer, "chat_template", None)
    if isinstance(available, Mapping):
        templates = dict(available)
        if template_name is not None:
            if template_name not in templates:
                raise ValueError(f"Unknown chat template name: {template_name}")
            selected_name = template_name
        elif "default" in templates:
            selected_name = "default"
        elif len(templates) == 1:
            selected_name = next(iter(templates))
        else:
            raise ValueError("Tokenizer has multiple chat templates; case.chat_template_name is required")
        return templates[selected_name], selected_name
    if not isinstance(available, str) or not available:
        raise ValueError("The exact tokenizer chat template is unavailable")
    return available, template_name


def _template_input_ids(tokenizer: Any, case: Any, chat_template: str):
    import torch

    messages = _get(case, "messages")
    if messages is None:
        prompt = _get(case, "original_text", _get(case, "prompt"))
        if not isinstance(prompt, str):
            raise ValueError("case must provide messages, original_text, or prompt")
        messages = [{"role": "user", "content": prompt}]
    encoded = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt",
        chat_template=chat_template
    )
    if isinstance(encoded, Mapping):
        encoded = encoded.get("input_ids")
    if encoded is None:
        raise ValueError("apply_chat_template returned no input_ids")
    input_ids = torch.as_tensor(encoded, dtype=torch.long)
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError(f"Expected one nonempty tokenized prompt, got shape {tuple(input_ids.shape)}")
    return input_ids


def _case_identity(case: Any, model: Any, tokenizer: Any) -> dict[str, Any]:
    task_id = _get(case, "task_id")
    values = {
        "task_id": task_id,
        "case_id": _get(case, "case_id", task_id),
        "model_id": _get(case, "model_id", getattr(getattr(model, "config", None), "_name_or_path", None)),
        "model_revision": _get(case, "model_revision"),
        "tokenizer_id": _get(case, "tokenizer_id", getattr(tokenizer, "name_or_path", None)),
        "tokenizer_revision": _get(case, "tokenizer_revision"),
        "settings_hash": _get(case, "settings_hash"),
    }
    missing = [key for key, value in values.items() if value is None or value == ""]
    if missing:
        raise ValueError("case identity requires " + ", ".join(missing))
    for key in ("family_id", "split_group_id", "source_provenance",
                "original_text_sha256", "published_label_records", "label_protocol_status", "variants_status", "backend",
                "dtype", "original_index", "is_original", "original_verification_ordinal",
                "verification_ordinal"):
        value = _get(case, key)
        if value is not None or key == "published_label_records":
            values[key] = value
    return values


def _is_qwen35(model: Any, core: Any) -> bool:
    name = type(model).__name__.lower()
    model_type = str(getattr(getattr(core, "config", None), "model_type", "")).lower()
    return ("qwen3_5" in name or "qwen3_5" in model_type
            or hasattr(getattr(model, "model", None), "language_model"))


def _resolve_layers(core: Any, model: Any) -> tuple[list[Any], list[dict[str, Any]]]:
    layers = list(core.layers)
    if not layers:
        raise ValueError("Decoder has no layers")
    specs = []
    for index, layer in enumerate(layers):
        mixer_name = "linear_attn" if hasattr(layer, "linear_attn") else "self_attn" if hasattr(layer, "self_attn") else None
        if mixer_name is None or not hasattr(layer, "mlp"):
            raise TypeError(f"Unsupported layer {index}: expected linear_attn/self_attn and mlp")
        olmo_order = hasattr(layer, "post_feedforward_layernorm")
        if olmo_order:
            if not hasattr(layer, "post_attention_layernorm"):
                raise TypeError(f"Unsupported Olmo3 layer {index}: missing post_attention_layernorm")
            first_module_name = "mlp"
            first_semantics = "input_to_mlp_after_residual_add"
            mixer_branch_name = "post_attention_layernorm.output"
            mlp_branch_name = "post_feedforward_layernorm.output"
        else:
            if not hasattr(layer, "post_attention_layernorm"):
                raise TypeError(f"Unsupported Qwen layer {index}: missing post_attention_layernorm")
            first_module_name = "post_attention_layernorm"
            first_semantics = "input_to_post_attention_layernorm_after_residual_add"
            mixer_branch_name = f"{mixer_name}.output"
            mlp_branch_name = "mlp.output"
        specs.append({
            "index": index,
            "mixer_name": mixer_name,
            "mixer": getattr(layer, mixer_name),
            "mlp": layer.mlp,
            "olmo_order": olmo_order,
            "first_module": getattr(layer, first_module_name),
            "first_semantics": first_semantics,
            "mixer_branch_semantics": mixer_branch_name,
            "mlp_branch_semantics": mlp_branch_name,
            "layer_path": _module_path(model, layer),
            "mixer_path": _module_path(model, getattr(layer, mixer_name)),
            "mlp_path": _module_path(model, layer.mlp),
            "first_path": _module_path(model, getattr(layer, first_module_name)),
        })
    return layers, specs


def _torch_integer_view(dtype: Any):
    import torch

    mapping = {torch.bfloat16: torch.uint16, torch.float16: torch.uint16, torch.float32: torch.uint32}
    if dtype not in mapping:
        raise TypeError(f"Unsupported native float dtype: {dtype}")
    return mapping[dtype]


def _bitwise_compare(expected: Any, observed: Any, label: str) -> dict[str, Any]:
    import torch

    if tuple(expected.shape) != tuple(observed.shape):
        raise ValueError(f"{label} reference shape mismatch: {tuple(expected.shape)} != {tuple(observed.shape)}")
    if expected.dtype != observed.dtype:
        raise TypeError(f"{label} reference dtype mismatch: {expected.dtype} != {observed.dtype}")
    integer_type = _torch_integer_view(expected.dtype)
    expected_bits = expected.detach().contiguous().view(integer_type)
    observed_bits = observed.detach().contiguous().view(integer_type)
    mismatch_count = int((expected_bits != observed_bits).sum().item())
    absolute = (expected.detach().float() - observed.detach().float()).abs()
    relative = absolute / observed.detach().float().abs().clamp_min(torch.finfo(torch.float32).tiny)
    return {
        "elements": int(expected.numel()),
        "bit_mismatches": mismatch_count,
        "max_absolute_error": float(absolute.max().item()) if absolute.numel() else 0.0,
        "max_relative_error": float(relative.max().item()) if relative.numel() else 0.0,
    }


class _ForwardFrame:
    def __init__(self, length: int, hidden_size: int, layer_count: int,
                 verify: bool, embedding_reference: Any):
        self.length = length
        self.hidden_size = hidden_size
        self.layer_count = layer_count
        self.verify = verify
        self.embedding_reference = embedding_reference
        self.embedding = None
        self.embedding_dtype = None
        self.first = [None] * layer_count
        self.first_dtype = [None] * layer_count
        self.second = [None] * layer_count
        self.second_dtype = [None] * layer_count
        self.layer_inputs = [None] * layer_count
        self.mixer_outputs = [None] * layer_count
        self.normed_mixer_outputs = [None] * layer_count
        self.first_tensors = [None] * layer_count
        self.mlp_outputs = [None] * layer_count
        self.normed_mlp_outputs = [None] * layer_count
        self.last_layer_output = None
        self.final_norm_reference_seen = False
        self.checks = {}
        self.reconstructed = None

    def _copy_bits(self, tensor: Any, label: str):
        if tensor.ndim != 3 or tuple(tensor.shape) != (1, self.length, self.hidden_size):
            raise ValueError(
                f"{label} shape mismatch: expected (1,{self.length},{self.hidden_size}), got {tuple(tensor.shape)}"
            )
        if not tensor.is_floating_point():
            raise TypeError(f"{label} is not floating point: {tensor.dtype}")
        bits, dtype = native_bits(tensor)
        return bits[0], dtype

    def _compare(self, key: str, expected: Any, observed: Any) -> None:
        summary = _bitwise_compare(expected, observed, key)
        entry = self.checks.setdefault(key, {
            "comparisons": 0, "elements": 0, "bit_mismatches": 0,
            "max_absolute_error": 0.0, "max_relative_error": 0.0,
        })
        entry["comparisons"] += 1
        entry["elements"] += summary["elements"]
        entry["bit_mismatches"] += summary["bit_mismatches"]
        for metric in ("max_absolute_error", "max_relative_error"):
            entry[metric] = max(entry[metric], summary[metric])
        if summary["bit_mismatches"]:
            raise _ReferenceMismatch(
                f"{key}: {summary['bit_mismatches']} native-bit mismatches; collection stopped without tolerance"
            )

    def record_embedding(self, tensor: Any) -> None:
        if self.embedding is not None:
            raise ValueError("Input embedding hook fired more than once in one forward")
        self.embedding, self.embedding_dtype = self._copy_bits(tensor, "input_embedding")
        if self.verify:
            if self.embedding_reference is None:
                raise RuntimeError("Missing direct input-embedding reference")
            self._compare("input_embedding", self.embedding_reference, tensor)
            self.embedding_reference = None
            self.reconstructed = tensor.detach().clone()

    def record_branch(self, index: int, tensor: Any, *, attention: bool) -> None:
        arrays = self.first if attention else self.second
        dtypes = self.first_dtype if attention else self.second_dtype
        label = f"layer_{index}_{'attention' if attention else 'mlp'}_addition"
        if arrays[index] is not None:
            raise ValueError(f"{label} hook fired more than once")
        arrays[index], dtypes[index] = self._copy_bits(tensor, label)
        if dtypes[index] != self.embedding_dtype:
            raise TypeError(f"{label} dtype differs from input embedding dtype")

    def record_first(self, index: int, tensor: Any, spec: dict[str, Any]) -> None:
        if self.first[index] is None:
            raise RuntimeError(f"Layer {index} missing captured attention addition")
        if self.verify:
            branch = self.normed_mixer_outputs[index] if spec["olmo_order"] else self.mixer_outputs[index]
            residual = self.layer_inputs[index]
            if branch is None or residual is None:
                raise RuntimeError(f"Layer {index} missing attention residual reference branch")
            self._compare(f"layer_{index}_attention_residual", residual + branch, tensor)
            self.reconstructed = self.reconstructed + branch
            self._compare(f"layer_{index}_cumulative_attention", self.reconstructed, tensor)
            self.first_tensors[index] = tensor
            self.layer_inputs[index] = None
            self.mixer_outputs[index] = None
            self.normed_mixer_outputs[index] = None

    def record_second(self, index: int, tensor: Any, spec: dict[str, Any]) -> None:
        if self.second[index] is None:
            raise RuntimeError(f"Layer {index} missing captured MLP addition")
        if self.verify:
            branch = self.normed_mlp_outputs[index] if spec["olmo_order"] else self.mlp_outputs[index]
            residual = self.first_tensors[index]
            if branch is None or residual is None:
                raise RuntimeError(f"Layer {index} missing MLP residual reference branch")
            self._compare(f"layer_{index}_mlp_residual", residual + branch, tensor)
            self.reconstructed = self.reconstructed + branch
            self._compare(f"layer_{index}_cumulative_mlp", self.reconstructed, tensor)
            if index == self.layer_count - 1:
                self.last_layer_output = tensor
            self.first_tensors[index] = None
            self.mlp_outputs[index] = None
            self.normed_mlp_outputs[index] = None

    def ensure_complete(self) -> None:
        missing = []
        if self.embedding is None:
            missing.append("input_embedding")
        for index in range(self.layer_count):
            if self.first[index] is None:
                missing.append(f"layer_{index}_attention_residual")
            if self.second[index] is None:
                missing.append(f"layer_{index}_mlp_residual")
        if self.verify and not self.final_norm_reference_seen:
            missing.append("final_norm_preinput_reference")
        if missing:
            raise RuntimeError("Missing required hook outputs: " + ", ".join(missing))


class _HookSet:
    def __init__(self, model: Any, core: Any, layers: list[Any], specs: list[dict[str, Any]], verify: bool):
        self.core = core
        self.verify = verify
        self.current = None
        self.handles = [model.get_input_embeddings().register_forward_hook(self._embedding_hook)]
        for index, (layer, spec) in enumerate(zip(layers, specs, strict=True)):
            self.handles.append(layer.register_forward_pre_hook(self._layer_input_hook(index), with_kwargs=True))
            self.handles.append(spec["first_module"].register_forward_pre_hook(
                self._first_input_hook(index, spec), with_kwargs=True
            ))
            self.handles.append(layer.register_forward_hook(self._second_output_hook(index, spec)))
            if spec["olmo_order"]:
                self.handles.append(layer.post_attention_layernorm.register_forward_hook(
                    self._normed_mixer_hook(index)))
                self.handles.append(layer.post_feedforward_layernorm.register_forward_hook(
                    self._normed_mlp_hook(index)))
            else:
                self.handles.append(spec["mixer"].register_forward_hook(self._mixer_output_hook(index)))
                self.handles.append(spec["mlp"].register_forward_hook(self._mlp_output_hook(index)))
        if verify:
            self.handles.append(core.norm.register_forward_pre_hook(self._final_norm_hook, with_kwargs=True))

    def set_frame(self, frame):
        self.current = frame

    def _embedding_hook(self, _module, _args, output):
        if self.current is not None:
            self.current.record_embedding(_first_tensor(output, "input embedding"))

    def _layer_input_hook(self, index):
        def hook(_module, args, kwargs):
            if self.current is not None and self.current.verify:
                self.current.layer_inputs[index] = _input_tensor(args, kwargs, f"layer {index} input")
        return hook

    def _first_input_hook(self, index, spec):
        def hook(_module, args, kwargs):
            if self.current is not None:
                self.current.record_first(index, _input_tensor(args, kwargs, f"layer {index} attention residual"), spec)
        return hook

    def _second_output_hook(self, index, spec):
        def hook(_module, _args, output):
            if self.current is not None:
                self.current.record_second(index, _first_tensor(output, f"layer {index} output"), spec)
        return hook

    def _mixer_output_hook(self, index):
        def hook(_module, _args, output):
            if self.current is not None:
                tensor = _first_tensor(output, f"layer {index} mixer output")
                self.current.record_branch(index, tensor, attention=True)
                if self.current.verify:
                    self.current.mixer_outputs[index] = tensor
        return hook

    def _normed_mixer_hook(self, index):
        def hook(_module, _args, output):
            if self.current is not None:
                tensor = _first_tensor(output, f"layer {index} post-attention norm")
                self.current.record_branch(index, tensor, attention=True)
                if self.current.verify:
                    self.current.normed_mixer_outputs[index] = tensor
        return hook

    def _mlp_output_hook(self, index):
        def hook(_module, _args, output):
            if self.current is not None:
                tensor = _first_tensor(output, f"layer {index} MLP output")
                self.current.record_branch(index, tensor, attention=False)
                if self.current.verify:
                    self.current.mlp_outputs[index] = tensor
        return hook

    def _normed_mlp_hook(self, index):
        def hook(_module, _args, output):
            if self.current is not None:
                tensor = _first_tensor(output, f"layer {index} post-feedforward norm")
                self.current.record_branch(index, tensor, attention=False)
                if self.current.verify:
                    self.current.normed_mlp_outputs[index] = tensor
        return hook

    def _final_norm_hook(self, _module, args, kwargs):
        frame = self.current
        if frame is None:
            return
        actual = _input_tensor(args, kwargs, "final norm input")
        if frame.last_layer_output is None:
            raise RuntimeError("Missing last decoder layer output for final norm reference")
        frame._compare("final_norm_preinput_matches_last_layer_output", frame.last_layer_output, actual)
        frame._compare("embedding_plus_all_additions_matches_final_norm_preinput", frame.reconstructed, actual)
        frame.reconstructed = None
        frame.final_norm_reference_seen = True
        frame.last_layer_output = None

    def close(self):
        self.current = None
        for handle in reversed(self.handles):
            handle.remove()
        self.handles.clear()


def _merge_checks(total, current):
    for key, item in current.items():
        entry = total.setdefault(key, {
            "comparisons": 0, "elements": 0, "bit_mismatches": 0,
            "max_absolute_error": 0.0, "max_relative_error": 0.0,
        })
        for metric in ("comparisons", "elements", "bit_mismatches"):
            entry[metric] += item[metric]
        for metric in ("max_absolute_error", "max_relative_error"):
            entry[metric] = max(entry[metric], item[metric])


class _ChunkBuilder:
    def __init__(self, sink, base_schema, chunk_tokens):
        self.sink = sink
        self.base_schema = base_schema
        self.chunk_tokens = chunk_tokens
        self.records = []
        self.chunk_index = 0
        self.total_written = 0
        self.expected_position = 0
        self.activation_dtype = None
        self.logit_dtype = None
        self.sink_failed = False

    def add(self, *, position, token_id, generated, special, embedding, attention, mlp,
            top20_bits, top20_ids, activation_dtype, logit_dtype):
        if position != self.expected_position:
            raise ValueError(f"Nonconsecutive token position: expected {self.expected_position}, got {position}")
        if self.activation_dtype is None:
            self.activation_dtype = activation_dtype
        elif self.activation_dtype != activation_dtype:
            raise TypeError(f"Activation dtype changed from {self.activation_dtype} to {activation_dtype}")
        if self.logit_dtype is None:
            self.logit_dtype = logit_dtype
        elif self.logit_dtype != logit_dtype:
            raise TypeError(f"Logit dtype changed from {self.logit_dtype} to {logit_dtype}")
        if attention.ndim != 2 or mlp.shape != attention.shape:
            raise ValueError("Residual arrays must have identical [layers, hidden] shapes")
        if embedding.ndim != 1 or embedding.shape[-1] != attention.shape[-1]:
            raise ValueError("Embedding hidden dimension differs from residual vectors")
        if top20_bits.shape != (TOP20,) or top20_ids.shape != (TOP20,):
            raise ValueError("Each token row must contain exactly 20 native logits and token IDs")
        self.records.append({
            "token_ids": np.asarray(token_id, dtype=np.int64),
            "positions": np.asarray(position, dtype=np.int64),
            "token_origin": np.asarray(1 if generated else 0, dtype=np.uint8),
            "special_token_mask": np.asarray(1 if special else 0, dtype=np.uint8),
            "input_embedding_bits": embedding,
            "attention_addition_bits": attention,
            "mlp_addition_bits": mlp,
            "top20_logit_bits": top20_bits,
            "top20_token_ids": top20_ids.astype(np.int64, copy=False),
        })
        self.expected_position += 1
        if len(self.records) >= self.chunk_tokens:
            self.flush()

    def flush(self):
        if not self.records:
            return
        arrays = {key: np.stack([record[key] for record in self.records], axis=0)
                  for key in self.records[0]}
        count = len(self.records)
        schema = {
            **self.base_schema,
            "chunk_index": self.chunk_index,
            "global_start_position": int(self.records[0]["positions"]),
            "global_end_position": int(self.records[-1]["positions"]),
            "token_count": count,
            "activation_dtype": self.activation_dtype,
            "logit_dtype": self.logit_dtype,
            "array_dtypes": {key: value.dtype.name for key, value in arrays.items()},
            "array_shapes": {key: list(value.shape) for key, value in arrays.items()},
            "axes": {
                "token_ids": ["token"],
                "positions": ["token"],
                "token_origin": ["token"],
                "special_token_mask": ["token"],
                "input_embedding_bits": ["token", "hidden"],
                "attention_addition_bits": ["token", "layer", "hidden"],
                "mlp_addition_bits": ["token", "layer", "hidden"],
                "top20_logit_bits": ["token", "rank"],
                "top20_token_ids": ["token", "rank"],
            },
            "losslessness": "floating arrays are integer views of native source bits; no numeric cast or quantization",
        }
        try:
            self.sink(arrays, schema)
        except BaseException:
            self.sink_failed = True
            raise
        self.chunk_index += 1
        self.total_written += count
        self.records.clear()


def _hook_semantics(specs, embedding_path, final_norm_path):
    return {
        "input_embedding": {
            "hook": embedding_path + ".output",
            "meaning": "model.get_input_embeddings() output for the exact input token IDs",
        },
        "attention_residual_additions": [
            {
                "layer": spec["index"],
                "capture": (spec["layer_path"] + ".post_attention_layernorm.output" if spec["olmo_order"] else spec["mixer_path"] + ".output"),
                "meaning": "native attention/mixer branch actually added to residual",
                "branch": spec["mixer_branch_semantics"],
            } for spec in specs
        ],
        "mlp_residual_additions": [
            {
                "layer": spec["index"],
                "capture": (spec["layer_path"] + ".post_feedforward_layernorm.output" if spec["olmo_order"] else spec["mlp_path"] + ".output"),
                "meaning": "native MLP branch actually added to residual",
                "branch": spec["mlp_branch_semantics"],
            } for spec in specs
        ],
        "final_norm_preinput_reference": final_norm_path + ".input",
        "verification": "reconstruct additions in native tensor dtype; bit mismatch stops collection; reference vectors are not persisted",
    }


def _eos_ids(model, tokenizer):
    generation_config = getattr(model, "generation_config", None)
    configured = getattr(generation_config, "eos_token_id", None) if generation_config is not None else None
    if configured is None:
        configured = getattr(tokenizer, "eos_token_id", None)
    if configured is None:
        return []
    if isinstance(configured, (tuple, list, set)):
        return sorted({int(value) for value in configured if value is not None})
    return [int(configured)]


def _extract_logits(outputs):
    logits = getattr(outputs, "logits", None)
    if logits is None and isinstance(outputs, (tuple, list)) and outputs:
        logits = outputs[0]
    if logits is None:
        raise TypeError("Causal LM forward returned no logits")
    return logits


def _extract_cache(outputs):
    cache = getattr(outputs, "past_key_values", None)
    if cache is None and isinstance(outputs, (tuple, list)) and len(outputs) > 1:
        cache = outputs[1]
    if cache is None:
        raise RuntimeError("use_cache=True returned no autoregressive cache")
    return cache


def _forward_kwargs(model, input_ids, start, end, past_key_values, qwen35):
    import torch
    from transformers.generation.utils import GenerationMixin

    positions = torch.arange(start, end, dtype=torch.long, device=input_ids.device)
    position_ids = positions.view(1, 1, -1).expand(4, 1, -1) if qwen35 else positions.view(1, -1)
    kwargs = {
        "attention_mask": torch.ones((1, end), dtype=torch.long, device=input_ids.device),
        "past_key_values": past_key_values,
        "position_ids": position_ids,
        "use_cache": True,
        "return_dict": True,
    }
    parameters = inspect.signature(model.forward).parameters
    if "logits_to_keep" in parameters:
        kwargs["logits_to_keep"] = 0
    # Use the actual model's preparation path. Modern Transformers removed
    # cache_position; older versions need the absolute positions explicitly.
    modern = "next_sequence_length" in inspect.signature(GenerationMixin.prepare_inputs_for_generation).parameters
    if modern:
        kwargs["next_sequence_length"] = end - start
        kwargs["is_first_iteration"] = start == 0
    elif "cache_position" in parameters:
        kwargs["cache_position"] = positions
    prepared = model.prepare_inputs_for_generation(input_ids, **kwargs)
    actual_ids = prepared.get("input_ids")
    if actual_ids is None or not torch.equal(actual_ids, input_ids):
        raise RuntimeError("Generation preparation changed the exact unconsumed token IDs")
    actual_positions = prepared.get("position_ids")
    if actual_positions is not None and not torch.equal(actual_positions, position_ids):
        raise RuntimeError("Generation preparation changed absolute token positions")
    return prepared


def _top20(logits):
    import torch

    if logits.ndim != 3 or logits.shape[0] != 1:
        raise ValueError(f"Expected logits [1,sequence,vocab], got {tuple(logits.shape)}")
    if logits.shape[-1] < TOP20:
        raise ValueError(f"Vocabulary has {logits.shape[-1]} IDs; top-{TOP20} cannot be saved")
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite native logits; stopping collection")
    values, ids = torch.topk(logits, k=TOP20, dim=-1, largest=True, sorted=True)
    value_bits, value_dtype = native_bits(values)
    return value_bits[0], value_dtype, ids.detach().to("cpu").contiguous().numpy()[0].astype(np.int64, copy=False)


def _sample_token(logits, generator, settings):
    import torch

    row = logits.detach().reshape(-1)
    if not torch.isfinite(row).all():
        raise ValueError("Nonfinite logits before sampling")
    values, ids = torch.topk(row, k=min(settings.top_k, row.numel()), largest=True, sorted=True)
    probabilities = torch.softmax(values.float() / settings.temperature, dim=-1)
    cumulative = torch.cumsum(probabilities, dim=-1)
    remove = cumulative > settings.top_p
    if remove.numel() > 1:
        remove[1:] = remove[:-1].clone()
    remove[0] = False
    probabilities = probabilities.masked_fill(remove, 0)
    probabilities = probabilities / probabilities.sum()
    selected = torch.multinomial(probabilities, num_samples=1, generator=generator)
    return int(ids[selected].item())


def _device_of_embeddings(model):
    weight = getattr(model.get_input_embeddings(), "weight", None)
    if weight is None:
        raise TypeError("Input embedding module has no weight to resolve the input device")
    return weight.device


def _check_stop(stop_requested, deadline_monotonic):
    if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
        return "SESSION_DEADLINE"
    if stop_requested is not None:
        if callable(stop_requested):
            if stop_requested():
                return "STOP_REQUESTED"
        elif hasattr(stop_requested, "is_set") and stop_requested.is_set():
            return "STOP_REQUESTED"
        elif bool(stop_requested):
            return "STOP_REQUESTED"
    return None


def _error_status(exc):
    import torch

    oom_type = getattr(torch.cuda, "OutOfMemoryError", ())
    if isinstance(exc, _ReferenceMismatch):
        return "REFERENCE_MISMATCH"
    if isinstance(exc, TimeoutError):
        return "TIMEOUT"
    if isinstance(exc, oom_type):
        return "OOM"
    if "out of memory" in str(exc).lower():
        return "OOM"
    return "ERROR"


def _error_detail(exc, stage, pending_token_id):
    return {
        "type": type(exc).__name__,
        "message": str(exc)[:2000],
        "stage": stage,
        "unconsumed_pending_token_id": pending_token_id,
    }


def collect_case(model, tokenizer, case, settings,
                 sink: Callable[[dict[str, np.ndarray], dict[str, Any]], Any], *,
                 stop_requested=None, deadline_monotonic: float | None = None,
                 attempt_id: str | None = None) -> CollectionResult:
    """Collect one trace attempt and synchronously commit bounded chunks.

    The sink receives arrays and their schema. It must durably accept each batch
    before returning. An incomplete attempt restarts from the full prompt with
    a new attempt_id; KV cache restoration is never claimed.
    """
    import torch
    import transformers

    if bool(getattr(model, "is_quantized", False)) or getattr(model, "quantization_method", None) is not None:
        raise ValueError("Quantized models are outside the native collector contract")
    normalized = _normalized_settings(settings)
    raw_settings = _settings_values(settings)
    identity = _case_identity(case, model, tokenizer)
    attempt = attempt_id or str(uuid.uuid4())
    if not isinstance(attempt, str) or not attempt:
        raise ValueError("attempt_id must be a nonempty string")
    chat_template, template_name = _choose_chat_template(tokenizer, case)
    input_ids_cpu = _template_input_ids(tokenizer, case, chat_template)
    prompt_length = int(input_ids_cpu.shape[1])
    core = _core_model(model)
    context_cap, cap_source = _context_cap(model, core, normalized)
    layers, specs = _resolve_layers(core, model)
    hidden_size = int(getattr(getattr(core, "config", None), "hidden_size", 0))
    if hidden_size <= 0:
        weight = getattr(model.get_input_embeddings(), "weight", None)
        hidden_size = int(weight.shape[-1]) if weight is not None else 0
    if hidden_size <= 0:
        raise ValueError("Cannot resolve model hidden size")
    verify_setting = normalized.verify_reconstruction
    if verify_setting is None:
        ordinal = _get(case, "original_verification_ordinal", _get(case, "verification_ordinal"))
        original = bool(_get(case, "is_original", ordinal is not None))
        verify = bool(original and ordinal in (0, 1))
    else:
        verify = bool(verify_setting)
    ordinal = _get(case, "original_verification_ordinal", _get(case, "verification_ordinal"))
    if bool(_get(case, "is_original", ordinal is not None)) and ordinal in (0, 1):
        verify = True
    embedding_path = _module_path(model, model.get_input_embeddings())
    final_norm_path = _module_path(model, core.norm)
    semantics = _hook_semantics(specs, embedding_path, final_norm_path)
    dtype_names = sorted({str(parameter.dtype).removeprefix("torch.")
                          for parameter in model.parameters() if parameter.is_floating_point()})
    code_versions = {"collector": COLLECTOR_VERSION, "torch": torch.__version__,
                     "transformers": transformers.__version__,
                     "collector_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if _get(case, "code_versions") is not None:
        code_versions.update(dict(_get(case, "code_versions")))
    messages = _get(case, "messages")
    if messages is None:
        messages = [{"role": "user", "content": _get(case, "original_text", _get(case, "prompt"))}]
    base_schema = {
        "collector_version": COLLECTOR_VERSION,
        "case_identity": identity,
        "attempt_id": attempt,
        "model_class": type(model).__name__,
        "model_config_type": str(getattr(getattr(model, "config", None), "model_type", "")),
        "model_parameter_dtypes": dtype_names,
        "code_versions": code_versions,
        "caller_settings": raw_settings,
        "effective_generation_settings": asdict(normalized),
        "original_text": _get(case, "original_text", _get(case, "prompt")),
        "messages": messages,
        "chat_template": chat_template,
        "chat_template_name": template_name,
        "chat_template_sha256": hashlib.sha256(chat_template.encode("utf-8")).hexdigest(),
        "prompt_token_count": prompt_length,
        "rendered_prompt": tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, chat_template=chat_template),
        "prompt_answer_boundary_position": prompt_length,
        "backend": str(getattr(getattr(core, "config", None), "_attn_implementation", _get(case, "backend", "unknown"))),
        "seed": normalized.seed,
        "top20_alignment": "logit row at token position p predicts p+1; final collected row has no observed next token",
        "roles": "token_origin: 0=prompt, 1=generated; special tokens are marked separately",
        "selection": "none",
        "position_policy": "absolute token indices; native model prepare_inputs_for_generation and native causal masks",
        "stored_vectors": "input embedding and actual branch additions, never residual sums",
        "hook_semantics": semantics,
        "reconstruction_verification": {
            "enabled": verify,
            "gate": "explicit settings.verify_reconstruction or first two originals per model/backend/dtype",
            "reference_vectors_persisted": False,
        },
        "resume_policy": "restart incomplete case with a new attempt_id; no KV state restoration",
    }
    builder = _ChunkBuilder(sink, base_schema, normalized.chunk_tokens)
    eos_ids = _eos_ids(model, tokenizer)
    special_ids = {int(value) for value in getattr(tokenizer, "all_special_ids", []) if value is not None}
    special_ids.update(eos_ids)
    input_device = _device_of_embeddings(model)
    prompt_ids = input_ids_cpu.to(device=input_device, dtype=torch.long)
    hooks = _HookSet(model, core, layers, specs, verify)
    training_before = bool(model.training)
    model.eval()
    status = "ERROR"
    error = None
    stage = "prompt_prefill"
    pending_token_id = None
    generated_count = 0
    consumed_count = 0
    sampling_generator = None
    latest_logits = None
    output_logit_dtype = None
    reference_checks = {}
    context_terminal = None
    frame = None

    try:
        with torch.inference_mode():
            if prompt_length > context_cap:
                status = "MODEL_CONTEXT_CAP"
                context_terminal = "prompt_exceeds_model_context_cap"
            else:
                past_key_values = None
                for start in range(0, prompt_length, normalized.prefill_chunk_tokens):
                    stop_status = _check_stop(stop_requested, deadline_monotonic)
                    if stop_status is not None:
                        status = stop_status
                        break
                    end = min(prompt_length, start + normalized.prefill_chunk_tokens)
                    chunk_ids = prompt_ids[:, start:end]
                    expected_embedding = model.get_input_embeddings()(chunk_ids) if verify else None
                    frame = _ForwardFrame(end - start, hidden_size, len(specs), verify, expected_embedding)
                    hooks.set_frame(frame)
                    outputs = model(**_forward_kwargs(
                        model, chunk_ids, start, end, past_key_values, _is_qwen35(model, core)
                    ))
                    frame.ensure_complete()
                    hooks.set_frame(None)
                    past_key_values = _extract_cache(outputs)
                    logits = _extract_logits(outputs)
                    if tuple(logits.shape[:2]) != (1, end - start):
                        raise ValueError(
                            f"Forward logits must cover every consumed token; got {tuple(logits.shape)} "
                            f"for input length {end - start}"
                        )
                    top_bits, logit_dtype, top_ids = _top20(logits)
                    if output_logit_dtype is None:
                        output_logit_dtype = logit_dtype
                    elif output_logit_dtype != logit_dtype:
                        raise TypeError(f"Logit dtype changed from {output_logit_dtype} to {logit_dtype}")
                    token_values = chunk_ids[0].detach().to("cpu").tolist()
                    attention = np.stack(frame.first, axis=0)
                    mlp = np.stack(frame.second, axis=0)
                    for offset, token_id in enumerate(token_values):
                        builder.add(
                            position=start + offset, token_id=int(token_id), generated=False,
                            special=int(token_id) in special_ids, embedding=frame.embedding[offset],
                            attention=attention[:, offset, :], mlp=mlp[:, offset, :],
                            top20_bits=top_bits[offset], top20_ids=top_ids[offset],
                            activation_dtype=frame.embedding_dtype or "", logit_dtype=logit_dtype,
                        )
                    consumed_count += end - start
                    _merge_checks(reference_checks, frame.checks)
                    latest_logits = logits[:, -1, :]
                    stage = "generation"

                if status == "ERROR":
                    if prompt_length >= context_cap:
                        status = "MODEL_CONTEXT_CAP"
                        context_terminal = "prompt_fills_model_context_cap"
                    elif consumed_count < prompt_length:
                        status = "ERROR"
                    elif normalized.max_new_tokens == 0:
                        status = "MAX_GENERATION_CAP"
                    else:
                        while True:
                            stop_status = _check_stop(stop_requested, deadline_monotonic)
                            if stop_status is not None:
                                status = stop_status
                                break
                            if consumed_count >= context_cap:
                                status = "MODEL_CONTEXT_CAP"
                                context_terminal = "no_context_slot_for_next_generated_token"
                                break
                            if generated_count >= normalized.max_new_tokens:
                                status = "MAX_GENERATION_CAP"
                                break
                            if sampling_generator is None:
                                sampling_generator = torch.Generator(device=latest_logits.device)
                                sampling_generator.manual_seed(normalized.seed)
                            pending_token_id = _sample_token(latest_logits, sampling_generator, normalized)
                            generated_count += 1
                            next_position = consumed_count
                            generated_input = torch.tensor([[pending_token_id]], dtype=torch.long, device=input_device)
                            expected_embedding = model.get_input_embeddings()(generated_input) if verify else None
                            frame = _ForwardFrame(1, hidden_size, len(specs), verify, expected_embedding)
                            hooks.set_frame(frame)
                            # Once sampled, consume the token before honoring a deadline or stop request.
                            outputs = model(**_forward_kwargs(
                                model, generated_input, next_position, next_position + 1, past_key_values,
                                _is_qwen35(model, core)
                            ))
                            frame.ensure_complete()
                            hooks.set_frame(None)
                            past_key_values = _extract_cache(outputs)
                            logits = _extract_logits(outputs)
                            if tuple(logits.shape[:2]) != (1, 1):
                                raise ValueError(f"Decode logits must cover its consumed token, got {tuple(logits.shape)}")
                            top_bits, logit_dtype, top_ids = _top20(logits)
                            if output_logit_dtype != logit_dtype:
                                raise TypeError(f"Logit dtype changed from {output_logit_dtype} to {logit_dtype}")
                            builder.add(
                                position=next_position, token_id=pending_token_id, generated=True,
                                special=pending_token_id in special_ids, embedding=frame.embedding[0],
                                attention=np.stack(frame.first, axis=0)[:, 0, :],
                                mlp=np.stack(frame.second, axis=0)[:, 0, :],
                                top20_bits=top_bits[0], top20_ids=top_ids[0],
                                activation_dtype=frame.embedding_dtype or "", logit_dtype=logit_dtype,
                            )
                            consumed_count += 1
                            latest_logits = logits[:, -1, :]
                            _merge_checks(reference_checks, frame.checks)
                            pending_token_id = None
                            if int(generated_input[0, 0].item()) in eos_ids:
                                status = "EOS"
                                break
                            if consumed_count >= context_cap:
                                status = "MODEL_CONTEXT_CAP"
                                context_terminal = "last_context_position_consumed"
                                break
                            if generated_count >= normalized.max_new_tokens:
                                status = "MAX_GENERATION_CAP"
                                break
    except BaseException as exc:
        status = _error_status(exc)
        error = _error_detail(exc, stage, pending_token_id)
        if frame is not None:
            _merge_checks(reference_checks, frame.checks)
        if status == "OOM" and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
    finally:
        hooks.close()
        model.train(training_before)
        if not builder.sink_failed:
            try:
                builder.flush()
            except BaseException as sink_exc:
                if error is None:
                    error = _error_detail(sink_exc, "sink", pending_token_id)
                status = _error_status(sink_exc)

    is_complete_stop = status in {"EOS", "MAX_GENERATION_CAP", "MODEL_CONTEXT_CAP"}
    trace_complete = (
        is_complete_stop and builder.total_written == consumed_count and pending_token_id is None
        and context_terminal != "prompt_exceeds_model_context_cap"
    )
    metadata = {
        **base_schema,
        "status": status,
        "terminal_detail": context_terminal,
        "prompt_token_count": prompt_length,
        "prompt_token_ids": input_ids_cpu[0].tolist(),
        "generated_tokens_sampled": generated_count,
        "tokens_consumed_and_captured": consumed_count,
        "tokens_written": builder.total_written,
        "chunks_written": builder.chunk_index,
        "model_context_cap": context_cap,
        "model_context_cap_source": cap_source,
        "eos_token_ids": eos_ids,
        "reference_checks": reference_checks,
        "attempt_complete": trace_complete,
        "unconsumed_pending_token_id": pending_token_id,
        "error": error,
    }
    return CollectionResult(status, metadata, builder.chunk_index, builder.total_written)


__all__ = [
    "COLLECTOR_VERSION",
    "CollectionResult",
    "CollectorSettings",
    "collect_case",
    "settings_hash",
]
