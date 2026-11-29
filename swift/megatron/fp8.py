# Copyright (c) ModelScope Contributors. All rights reserved.
"""Formal FP8 policy and GEMM telemetry for Megatron training."""

from __future__ import annotations

import collections
import importlib
import logging
from collections.abc import Iterable
from contextvars import ContextVar
from functools import wraps
from megatron.core.extensions.transformer_engine import (TEDotProductAttention, TEGroupedLinear, TEQuantizationParams,
                                                         TEQuantizationRecipe)

logger = logging.getLogger(__name__)


def _is_expert_module(name: str, module) -> bool:
    return isinstance(module, TEGroupedLinear) and '.experts.' in name


def _shared_expert_role(name: str, module) -> str | None:
    """Match only the two ordinary TE linears, never the shared-expert gate."""
    parent, _, role = name.rpartition('.')
    if parent.rsplit('.', 1)[-1] != 'shared_experts' or role not in ('linear_fc1', 'linear_fc2'):
        return None
    from megatron.core.extensions.transformer_engine import TEColumnParallelLinear, TERowParallelLinear
    expected = TEColumnParallelLinear if role == 'linear_fc1' else TERowParallelLinear
    if not isinstance(module, expected) or not hasattr(module, 'te_quant_params'):
        raise ValueError(f'fp8_shared_expert requires {expected.__name__}: {name}')
    return role


def _validate_shared_expert_config(model):
    import torch

    config = model.config
    if (config.fp8 != 'hybrid' or config.fp8_recipe != 'delayed' or config.params_dtype != torch.bfloat16
            or config.fp8_param or getattr(config, 'fp4', None) or getattr(config, 'fp4_param', False)):
        raise ValueError('fp8_shared_expert requires hybrid delayed FP8 with BF16 parameters and no FP8/FP4 storage')
    if getattr(config, 'quant_recipe', None) is not None:
        raise ValueError('fp8_shared_expert cannot override an existing quant_recipe')
    if getattr(config, 'use_transformer_engine_op_fuser', False):
        raise ValueError('fp8_shared_expert requires non-fused TEColumn/RowParallelLinear')


def _expert_only_recipe():
    recipe = TEQuantizationRecipe(
        fp8_quantization_recipe=None,
        fp4_quantization_recipe=None,
        override_quantized_autocast=True,
    )
    return TEQuantizationParams(training_recipe=recipe, evaluation_recipe=recipe)


def _disable_attention_fp8(module):
    from transformer_engine.pytorch import fp8_autocast

    original_forward = module.forward

    @wraps(original_forward)
    def forward(*args, **kwargs):
        # TE registers delayed amax metadata before checking recipe.fp8_dpa.
        # This wrapper also covers activation-checkpoint forward replays.
        with fp8_autocast(enabled=False):
            return original_forward(*args, **kwargs)

    module.forward = forward


def configure_expert_fp8(models: Iterable[object],
                         enabled: bool = False,
                         shared_expert: bool = False) -> dict[str, int]:
    """Keep FP8 on routed experts, optionally shared fc1/fc2; disable other TE layers."""
    if shared_expert and not enabled:
        raise ValueError('fp8_shared_expert requires fp8_expert_only=true')
    if not enabled:
        return {'experts': 0, 'non_experts': 0}

    forced = _expert_only_recipe()
    experts = 0
    shared_experts = 0
    non_experts = 0
    plan = []
    pairs = {}
    for chunk, model in enumerate(models):
        if shared_expert:
            _validate_shared_expert_config(model)
        for name, module in model.named_modules():
            role = _shared_expert_role(name, module) if shared_expert else None
            if role:
                if module.te_quant_params is not None:
                    raise RuntimeError(f'refusing to overwrite an existing TE recipe: {name}')
                pairs.setdefault((chunk, name.rsplit('.', 1)[0]), set()).add(role)
                shared_experts += 1
                continue
            if not hasattr(module, 'te_quant_params'):
                if isinstance(module, TEDotProductAttention):
                    plan.append((module, True))
                    non_experts += 1
                continue
            if _is_expert_module(name, module):
                experts += 1
                continue
            if module.te_quant_params is not None:
                raise RuntimeError(f'refusing to overwrite an existing TE recipe: {name}')
            plan.append((module, False))
            non_experts += 1

    if experts == 0:
        raise RuntimeError('fp8_expert_only requires at least one TEGroupedLinear expert module')
    if shared_expert:
        if not pairs:
            raise ValueError('fp8_shared_expert requires at least one shared-expert fc1/fc2 pair')
        for (_, name), roles in pairs.items():
            if roles != {'linear_fc1', 'linear_fc2'}:
                raise ValueError(f'Incomplete shared-expert fc1/fc2 pair: {name}')
    for module, attention in plan:
        if attention:
            _disable_attention_fp8(module)
        else:
            module.te_quant_params = forced
    logger.info('FP8 policy: experts=%d, shared_expert_linears=%d, non_expert_te_layers=%d', experts, shared_experts,
                non_experts)
    counts = {'experts': experts, 'non_experts': non_experts}
    if shared_expert:
        counts['shared_experts'] = shared_experts
    return counts


class GroupedGemmTelemetry:
    """Count native FP8 grouped GEMM calls without changing their results."""

    def __init__(self):
        self.counts = collections.Counter()
        self._installed = False
        self._last_snapshot = {}

    def install(self) -> None:
        if self._installed:
            return
        gemm = importlib.import_module('transformer_engine.pytorch.cpp_extensions.gemm')
        storage_type = importlib.import_module(
            'transformer_engine.pytorch.tensor.storage.float8_tensor_storage').Float8TensorStorage
        original = gemm.tex.te_general_grouped_gemm
        counts = self.counts

        def observed(A, transa, B, transb, *args, **kwargs):
            output = original(A, transa, B, transb, *args, **kwargs)
            if isinstance(A, (list, tuple)) and isinstance(B, (list, tuple)):
                fp8_dtypes = (7, 8)
                has_fp8_pair = any(
                    isinstance(x, storage_type) and isinstance(y, storage_type) and int(x._fp8_dtype) in fp8_dtypes
                    and int(y._fp8_dtype) in fp8_dtypes for x, y in zip(A, B))
                if has_fp8_pair:
                    counts[(bool(transa), bool(transb))] += 1
            return output

        gemm.tex.te_general_grouped_gemm = observed
        self._installed = True

    def take_delta(self) -> dict[str, int]:
        current = {f'transa_{a}_transb_{b}': count for (a, b), count in self.counts.items()}
        keys = set(current) | set(self._last_snapshot)
        delta = {key: current.get(key, 0) - self._last_snapshot.get(key, 0) for key in keys}
        self._last_snapshot = current
        return delta


class SharedExpertGemmTelemetry:
    """Count native FP8 ordinary GEMMs inside shared fc1/fc2 forward (including replays).

    Unlike grouped telemetry, these counts are module-scoped. They do not measure
    backward GEMMs, nor GPU kernel completion. No tensor values are read or synchronized.
    """

    def __init__(self):
        self.counts = collections.Counter({'linear_fc1_forward': 0, 'linear_fc2_forward': 0})
        self._last_snapshot = {}
        self._installed = False
        self._active_role = ContextVar('shared_expert_gemm_role', default=None)

    def _wrap_forward(self, module, role):
        original = module.forward

        @wraps(original)
        def forward(*args, **kwargs):
            token = self._active_role.set(role)
            try:
                return original(*args, **kwargs)
            finally:
                self._active_role.reset(token)

        module.forward = forward

    def install(self, models: Iterable[object]) -> None:
        if self._installed:
            return
        targets = []
        for model in models:
            for name, module in model.named_modules():
                role = _shared_expert_role(name, module)
                if role:
                    targets.append((module, role))
        if not targets:
            raise ValueError('Shared-expert telemetry requires shared TE linears')
        gemm = importlib.import_module('transformer_engine.pytorch.cpp_extensions.gemm')
        storage_type = importlib.import_module(
            'transformer_engine.pytorch.tensor.storage.float8_tensor_storage').Float8TensorStorage
        # TE 2.20.2: generic_gemm(A, transa, B, transb, ...). Observe the native
        # dispatch after general_gemm has unwrapped its inputs, not a cached alias.
        original = gemm.tex.generic_gemm

        def observed(A, transa, B, transb, *args, **kwargs):
            output = original(A, transa, B, transb, *args, **kwargs)
            role = self._active_role.get()
            if (role is not None and isinstance(A, storage_type) and isinstance(B, storage_type)
                    and int(A._fp8_dtype) in (7, 8) and int(B._fp8_dtype) in (7, 8)):
                self.counts[f'{role}_forward'] += 1
            return output

        gemm.tex.generic_gemm = observed
        for module, role in targets:
            self._wrap_forward(module, role)
        self._installed = True

    def take_delta(self) -> dict[str, int]:
        current = dict(self.counts)
        delta = {key: value - self._last_snapshot.get(key, 0) for key, value in current.items()}
        self._last_snapshot = current
        return delta
