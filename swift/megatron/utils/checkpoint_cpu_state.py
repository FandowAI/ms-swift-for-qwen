# Copyright (c) ModelScope Contributors. All rights reserved.
"""CPU staging for precision-aware distributed optimizer checkpoint export."""

import logging
import torch
from contextlib import ExitStack, contextmanager
from time import perf_counter
from types import MethodType

logger = logging.getLogger(__name__)
_MISSING = object()


def _can_stage(optimizer):
    """Only adapt the inspected unscaled BF16/FP32, non-DTensor TE path."""
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
    from transformer_engine.pytorch.optimizers import FusedAdam

    if not isinstance(optimizer, DistributedOptimizer):
        return False
    if not optimizer.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
        return False
    inner = optimizer.optimizer
    if type(inner) is not FusedAdam:
        return False
    if any(dtype not in (torch.bfloat16, torch.float32) for dtype in inner.name_to_dtype_map.values()):
        return False
    for param, state in inner.state.items():
        if type(param) not in (torch.Tensor, torch.nn.Parameter):
            return False
        for name, tensor in state.items():
            if type(tensor) is not torch.Tensor or name not in inner.name_to_dtype_map:
                return False
            expected = inner.name_to_dtype_map[name]
            if name == 'master_param' and inner.store_param_remainders and param.dtype == torch.bfloat16:
                expected = torch.int16
            if tensor.dtype != expected:
                return False
    return True


def _cpu_unscaled_state(optimizer, param, state_name, skip_unscale=False):
    # Copy before widening: .float().cpu() would still allocate FP32 on CUDA.
    # A blocking copy also gives the checkpoint an independent, completed snapshot.
    value = optimizer.state[param][state_name].detach().to(device='cpu', copy=True)
    if optimizer.name_to_dtype_map[state_name] == torch.bfloat16 and not skip_unscale:
        return value.float()
    return value


@contextmanager
def _stage_instance(optimizer):
    replacements = {
        # DistributedOptimizer.state_dict discards the inner "state" and retains
        # only metadata. Calling TE's override would widen every state needlessly.
        'state_dict': torch.optim.Optimizer.state_dict,
        'get_unscaled_state': _cpu_unscaled_state,
    }
    originals = {name: vars(optimizer).get(name, _MISSING) for name in replacements}
    try:
        for name, method in replacements.items():
            setattr(optimizer, name, MethodType(method, optimizer))
        yield
    finally:
        for name, original in originals.items():
            if original is _MISSING:
                delattr(optimizer, name)
            else:
                setattr(optimizer, name, original)


def _distributed_children(optimizer):
    children = getattr(optimizer, 'chained_optimizers', None)
    if children is None:
        yield optimizer
    else:
        for child in children:
            yield from _distributed_children(child)


def optimizer_sharded_state_dict(optimizer, model_state_dict, kwargs):
    """Preserve native shard metadata while staging supported save tensors on CPU.

    The dp_reshardable exporter performs no parameter-state collectives, so its
    tensors can reside on CPU. Other formats and load templates keep their native
    behavior. Methods are adapted per instance only during this synchronous
    state-dict construction; no optimizer state or library class is modified.
    """
    sharding_type = kwargs.get('sharding_type') or (kwargs.get('metadata') or {}).get('distrib_optim_sharding_type')
    if kwargs.get('is_loading', False) or sharding_type != 'dp_reshardable':
        return optimizer.sharded_state_dict(model_state_dict, **kwargs)
    with ExitStack() as stack:
        started = perf_counter()
        staged = set()
        for child in _distributed_children(optimizer):
            if _can_stage(child) and id(child.optimizer) not in staged:
                stack.enter_context(_stage_instance(child.optimizer))
                staged.add(id(child.optimizer))
        if staged:
            logger.info('Checkpoint CPU staging: %d precision-aware TE optimizer(s)', len(staged))
        result = optimizer.sharded_state_dict(model_state_dict, **kwargs)
        if staged:
            logger.info('Checkpoint CPU staging completed in %.2fs', perf_counter() - started)
        return result
