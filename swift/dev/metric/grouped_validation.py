# Copyright (c) ModelScope Contributors. All rights reserved.
"""Validation-only token statistics from Twinkle's causal-LM forward, before track_best."""

import math
import torch
import torch.distributed as dist
from twinkle.loss import CrossEntropyLoss
from twinkle.metric import Metric


def channel_stats(batch, logps, *, channels, packed=False, fallback=None):
    """Return (loss sum, target count) per channel plus an independent total."""
    labels = batch['labels']
    if labels.ndim != 2 or labels.shape != logps.shape:
        raise ValueError('Expected aligned [batch, sequence] labels and logps')
    names = batch.get('channel')
    if isinstance(names, str):
        names = [names]
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError('Missing validation channel')
    indices = {name: i for i, name in enumerate(channels)}
    if fallback is not None:
        names = [name if name in indices else fallback for name in names]
    if any(name not in indices for name in names):
        raise ValueError('Unregistered validation channel')
    device = labels.device
    ids = torch.tensor([indices[name] for name in names], device=device)
    rows, width = labels.shape
    params = batch.get('packed_seq_params')
    bounds = params.cu_seqlens_q if params is not None else batch.get('cu_seq_lens_q', batch.get('cu_seqlens_q'))
    mask = labels.ne(-100)
    if bounds is None:
        if rows != len(names) or packed:
            raise ValueError('Missing packed validation boundaries')
        token_ids = ids[:, None].expand_as(labels)
    else:
        if bounds.ndim != 1 or bounds.numel() != len(names) + 1 or bounds.dtype not in (torch.int32, torch.int64):
            raise ValueError('Expected one packed boundary per channel plus the end')
        bounds = bounds.to(device=device, dtype=torch.long)
        lengths = bounds.diff()
        if bounds[0] != 0 or (lengths <= 0).any():
            raise ValueError('Invalid packed validation boundaries')
        positions = batch.get('position_ids')
        if positions is not None:
            pos = positions.reshape(-1, positions.shape[-1])[0].to(device)
            if (bounds[-1] > pos.numel() or not torch.equal(pos.eq(0).nonzero().flatten(), bounds[:-1])):
                raise ValueError('Packed boundaries disagree with position resets')
            # Twinkle may align each document separately before collating it into the packed row.
            padding = pos.lt(0).long()
            prefix = torch.nn.functional.pad(padding.cumsum(0), (1, 0))
            real_lengths = lengths - prefix[bounds].diff()
            if (real_lengths <= 0).any() or ((pos[:-1] < 0) & (pos[1:] > 0)).any():
                raise ValueError('Empty or internally padded document')
        else:
            real_lengths = lengths
        offsets = torch.arange(width, device=device)
        if rows == 1:
            if bounds[-1] > width:
                raise ValueError('Packed boundary exceeds label width')
            segments = torch.bucketize(offsets, bounds[1:-1], right=True)
            token_ids = ids[segments][None, :]
            invalid = offsets[None, :] >= (bounds[:-1] + real_lengths)[segments][None, :] - 1
        elif rows == len(names) and lengths.max() <= width:
            # Megatron.forward_only unpacks labels/logps but retains the original cu_seqlens.
            token_ids = ids[:, None].expand_as(labels)
            invalid = offsets[None, :] >= real_lengths[:, None] - 1
        else:
            raise ValueError('Packed labels do not match document lengths')
        if (mask & invalid).any():
            raise ValueError('Active cross-document or padding labels')
    _, losses, _ = CrossEntropyLoss().get_per_token_loss(batch, {'logps': logps})
    values = losses.detach().double().masked_fill(~mask, 0)
    stats = values.new_zeros((len(indices) + 1, 2))
    stats[:-1].index_add_(0, token_ids.flatten(), torch.stack((values, mask), -1).reshape(-1, 2))
    stats[-1, 0], stats[-1, 1] = values.sum(), mask.sum()
    return stats


class GroupedValidation(Metric):
    """Reduce once per evaluation over DP, then share the last stage's result over PP."""

    def __init__(self, device_mesh, process_group, *, channels, packed=False, fallback=None):
        super().__init__(device_mesh, process_group)
        if (not channels or len(set(channels)) != len(channels) or 'total' in channels
                or (fallback is not None and fallback not in channels)):
            raise ValueError('Expected distinct validation channels excluding total, and a registered fallback')
        self.channels = tuple(channels)
        self.packed = packed
        self.fallback = fallback
        self.pipeline = None
        if device_mesh is not None:
            if device_mesh.cp_world_size > 1:
                raise ValueError('Grouped validation requires CP=1')
            if device_mesh.dp_world_size > 1 and process_group is None:
                raise ValueError('Missing validation DP group')
            if device_mesh.pp_world_size > 1:
                from megatron.core import parallel_state as mpu

                self.pipeline = mpu.get_pipeline_model_parallel_group()
                self.source = mpu.get_pipeline_model_parallel_last_rank()
        self.reset()

    def reset(self):
        self.stats = None
        self.error = None

    def accumulate(self, inputs, outputs, **kwargs):
        if self.pipeline is not None and dist.get_rank() != self.source:
            return
        if self.error:
            return
        try:
            batches = inputs if isinstance(inputs, list) else [inputs]
            logps = outputs['logps']
            if not isinstance(logps, list):
                logps = logps.split([b['labels'].shape[0] for b in batches])
            total = None
            for batch, scores in zip(batches, logps, strict=True):
                stats = channel_stats(batch, scores, channels=self.channels, packed=self.packed, fallback=self.fallback)
                total = stats if total is None else total + stats
            if (total is None or total[-1, 1] != outputs['num_tokens']
                    or not math.isclose(float(total[-1, 0]), float(outputs['loss']), abs_tol=1e-3, rel_tol=1e-5)):
                raise ValueError('Grouped loss or valid-token count disagrees with native CE')
            self.stats = total if self.stats is None else self.stats + total
        except (KeyError, ValueError, TypeError, AttributeError, RuntimeError, IndexError) as exc:
            # Rank-local rejection must not strand peers in the next pipeline forward.
            self.error = str(exc) or type(exc).__name__

    def calculate(self):
        stats, error = self.stats, self.error
        self.reset()
        if stats is None:
            group = self.pipeline if self.pipeline is not None else self.process_group
            device = 'cuda' if group is not None and dist.get_backend(group) == 'nccl' else 'cpu'
            stats = torch.zeros((len(self.channels) + 1, 2), device=device, dtype=torch.float64)
        if error:
            stats[-1, 0] = math.nan
        if self.pipeline is None or dist.get_rank() == self.source:
            if self.process_group is not None:
                dist.all_reduce(stats, group=self.process_group)
        if self.pipeline is not None:
            dist.broadcast(stats, src=self.source, group=self.pipeline)
        if (not torch.isfinite(stats).all() or stats[-1, 1] <= 0
                or not torch.allclose(stats[:-1].sum(0), stats[-1], rtol=1e-10, atol=1e-7)):
            raise ValueError(error or 'Invalid grouped validation or no loss tokens')
        result = {}
        for name, (loss, count) in zip((*self.channels, 'total'), stats.tolist()):
            result[f"tokens_{name}"] = int(count)
            if count:
                result['loss' if name == 'total' else f"loss_{name}"] = loss / count
        return result
