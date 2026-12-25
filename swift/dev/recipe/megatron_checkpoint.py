# Copyright (c) ModelScope Contributors. All rights reserved.
"""Local synchronous torch_dist storage for a single full-parameter Twinkle Megatron worker."""
from __future__ import annotations

import copy
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from megatron.core import dist_checkpointing as mcore
from megatron.core.dist_checkpointing.strategies.torch import (MCoreSavePlanner, TorchDistSaveShardedStrategy,
                                                               _replace_state_dict_keys_with_sharded_keys,
                                                               mcore_to_pyt_state_dict)
from megatron.core.optimizer.optimizer import ChainedOptimizer, FP32Optimizer
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
from pathlib import Path
from twinkle.model.megatron.megatron import MegatronModel


def stage_tensor(value: torch.Tensor, limit: int) -> torch.Tensor:
    """Take only the logical slice, retaining the source dtype."""
    size = value.numel() * value.element_size()
    if size > limit:
        raise ValueError(f'DCP tensor exceeds item budget ({size} > {limit})')
    value = value.detach()
    if value.device.type != 'cpu':
        return value.to('cpu', non_blocking=False, memory_format=torch.contiguous_format)
    if not value.is_contiguous() or value.untyped_storage().nbytes() != size:
        return value.clone(memory_format=torch.contiguous_format)
    return value


class _SerialPlanner(MCoreSavePlanner):

    def __init__(self, limit):
        super().__init__(flatten_state_dict=False, flatten_sharded_tensors=False)
        self.limit = limit
        self.tensors = self.max_item = self.total_bytes = 0

    def resolve_data(self, item):
        value = super().resolve_data(item)
        if not isinstance(value, torch.Tensor):
            return value
        value = stage_tensor(value, self.limit)
        size = value.numel() * value.element_size()
        self.tensors += 1
        self.max_item = max(self.max_item, size)
        self.total_bytes += size
        return value


class _SerialSave(TorchDistSaveShardedStrategy):
    """Use MCore's replica and object encoding with PyTorch's serial writer (no async CUDA queue)."""

    def __init__(self, limit):
        super().__init__(thread_count=1)
        self.planner = _SerialPlanner(limit)

    def save(self, sharded_state_dict, checkpoint_dir):
        shards, _, _ = _replace_state_dict_keys_with_sharded_keys(sharded_state_dict, self.keep_only_main_replica)
        tensors = mcore_to_pyt_state_dict(shards)
        writer = dcp.FileSystemWriter(
            checkpoint_dir,
            thread_count=1,
            per_thread_copy_ahead=0,
            single_file_per_rank=True,
            sync_files=True,
            overwrite=False)
        dcp.save(tensors, storage_writer=writer, planner=self.planner)
        if not self.planner.tensors:
            raise RuntimeError('No model tensors written to DCP')


class NativeMegatronCheckpoint:
    """Single-rank FP32 Adam only. The caller owns the directory, save policy and publication."""

    def __init__(self, model, limit: int):
        if not dist.is_initialized() or dist.get_world_size() != 1 or not isinstance(model, MegatronModel):
            raise ValueError('Native DCP requires one initialized local Twinkle MegatronModel worker')
        if len(model.model) != 1 or set(model.optimizer_group) != {''}:
            raise NotImplementedError('Native DCP requires one model chunk and no adapters')
        if type(limit) is not int or not 0 < limit <= 2**31:
            raise ValueError('Expected an item budget in (0, 2 GiB]')
        self.limit = limit
        self.model = model
        self.group = model.optimizer_group['']
        self.metadata = model.strategy.get_sharded_sd_metadata()
        optimizer = self.group.optimizer
        if isinstance(optimizer, ChainedOptimizer) and len(optimizer.chained_optimizers) == 1:
            optimizer = optimizer.chained_optimizers[0]
        if (self.metadata['distrib_optim_sharding_type'] != 'dp_reshardable' or type(optimizer) is not FP32Optimizer
                or type(optimizer.optimizer) not in (torch.optim.Adam, torch.optim.AdamW)
                or not isinstance(self.group.lr_scheduler, OptimizerParamScheduler)):
            raise NotImplementedError('Expected unsharded MCore FP32Optimizer, Torch Adam and OptimizerParamScheduler')
        self.optimizer = optimizer
        chunk, = model.strategy.unwrap_model(model.model)
        self.shapes = {}
        # Exclude factories, nested shards and flattened layouts until they can be checked strictly.
        for shard in chunk.sharded_state_dict(metadata=self.metadata.copy()).values():
            if (not isinstance(shard, mcore.ShardedTensor) or shard.key in self.shapes
                    or shard.data.shape != shard.global_shape):
                raise NotImplementedError('Native DCP requires unique, plain model tensor shards')
            self.shapes[shard.key] = shard.global_shape
        params = optimizer.get_parameters()
        if (not params or any(p.dtype != torch.float32 for p in params) or set(params) != set(chunk.parameters())
                or len(params) != len(self.shapes)):
            raise NotImplementedError('Native DCP requires full FP32 parameters without extra buffers')

    def _staged_optimizer(self, step):
        # Keep the original parameter identities for MCore's param-to-shard mapping. Only the export
        # view sees CPU slots; never move or replace the training optimizer's live state.
        export = copy.copy(self.optimizer)
        inner = self.optimizer.optimizer
        export.optimizer = copy.copy(inner)
        export.optimizer.state = {}
        for param in self.optimizer.get_parameters():
            slots = inner.state.get(param, {})
            if (set(slots) != {'step', 'exp_avg', 'exp_avg_sq'} or slots['step'].item() != step
                    or any(slots[k].shape != param.shape or slots[k].dtype != param.dtype
                           for k in ('exp_avg', 'exp_avg_sq'))):
                raise ValueError('Incomplete Adam state or optimizer step mismatch')
            export.optimizer.state[param] = {k: stage_tensor(v, self.limit) for k, v in slots.items()}
        return export

    def save(self, directory: Path, step: int, *, progress: dict | None) -> dict:
        full = progress is not None
        strategy = _SerialSave(self.limit)
        folder = directory / f'iter_{step:07d}'
        folder.mkdir()
        # MCore may attach a nonpersistent process group while generating the shards.
        metadata = self.metadata.copy()
        data = self.model._generate_state_dict(
            self.model.model,
            optimizer=self._staged_optimizer(step) if full else None,
            opt_param_scheduler=self.group.lr_scheduler if full else None,
            rng_state=self.model._get_rng_state() if full else None,
            iteration=step,
            model_sd_kwargs={'metadata': metadata},
            optim_sd_kwargs={'metadata': metadata},
            save_optim=full,
            save_rng=full)
        if full:
            data['swift_progress'] = progress
        mcore.save(
            data,
            str(folder),
            strategy,
            async_sharded_save=False,
            validate_access_integrity=True,
            content_metadata=self.metadata,
            async_strategy='mcore')
        (directory / 'latest_checkpointed_iteration.txt').write_text(str(step))
        self.check(directory, step, progress=progress)
        planner = strategy.planner
        return dict(
            tensors=planner.tensors, max_item=planner.max_item, total_bytes=planner.total_bytes, limit=self.limit)

    def check(self, directory: Path, step: int, *, progress: dict | None) -> None:
        """Check all model and Adam keys before Twinkle's permissive model load."""
        if (directory / 'latest_checkpointed_iteration.txt').read_text().strip() != str(step):
            raise ValueError('DCP iteration tracker mismatch')
        folder = directory / f'iter_{step:07d}'
        if folder.is_symlink() or not (folder / '.metadata').is_file() or (folder / '.metadata').is_symlink():
            raise ValueError('Missing or invalid DCP metadata')
        index = dcp.FileSystemReader(folder).read_metadata()
        for record in index.storage_data.values():
            shard = folder / record.relative_path
            if (shard.name != record.relative_path or not shard.name.endswith('.distcp') or shard.is_symlink()
                    or record.offset < 0 or record.length <= 0 or record.offset + record.length > shard.stat().st_size):
                raise ValueError('Invalid DCP shard or storage extent')
        common = mcore.load_common_state_dict(str(folder))
        if (common.get('iteration') != step or common.get('checkpoint_version') != 3.0
                or mcore.load_content_metadata(preloaded_state_dict=common) != self.metadata):
            raise ValueError('DCP iteration, version or sharding metadata mismatch')
        metadata = index.state_dict_metadata
        tensors = {k: v for k, v in metadata.items() if isinstance(v, dcp.TensorStorageMetadata)}
        shapes = dict(self.shapes)
        full = progress is not None
        if full:
            for slot in ('exp_avg', 'exp_avg_sq'):
                shapes.update({f'optimizer.state.{slot}.{k}': v for k, v in self.shapes.items()})
        if (set(tensors) != set(shapes)
                or any(v.size != shapes[k] or v.properties.dtype != torch.float32 for k, v in tensors.items())):
            raise ValueError('DCP model or Adam tensor layout mismatch')
        rng_keys = {k for k in metadata if k.startswith('rng_state/')}
        expected_rng = {self.model._get_rng_state().unique_key} if full else set()
        training_keys = ('optimizer', 'opt_param_scheduler', 'swift_progress')
        if rng_keys != expected_rng or any((k in common) != full for k in training_keys):
            raise ValueError('DCP optimizer, scheduler or RNG layout mismatch')
        if full:
            schedule = dict(self.group.lr_scheduler.state_dict(), num_steps=step)
            if (common['opt_param_scheduler'] != schedule or common['swift_progress'] != progress
                    or common['optimizer']['state']['common_step'] != step):
                raise ValueError('DCP progress, scheduler or Adam step mismatch')

    def restore(self, directory: Path, step: int, progress: dict) -> None:
        self.check(directory, step, progress=progress)
        self.model._load_mcore_optimizer(str(directory))
        if self.group.cur_step != step or self.group.lr_scheduler.num_steps != step:
            raise RuntimeError('Megatron failed to restore the optimizer or scheduler step')

    def verify_replay(self, directory: Path, step: int) -> None:
        """A weights-only save may have committed since the last full save. Compare one tensor at a time."""
        self.check(directory, step, progress=None)
        chunk, = self.model.strategy.unwrap_model(self.model.model)
        folder = directory / f'iter_{step:07d}'
        for shard in chunk.sharded_state_dict(metadata=self.metadata.copy()).values():
            tensor = torch.empty_like(shard.data, device='cpu')
            dcp.load({shard.key: tensor}, checkpoint_id=folder, no_dist=True)
            if not torch.equal(tensor, stage_tensor(shard.data, self.limit)):
                raise ValueError('Replayed weights differ from the committed checkpoint')
