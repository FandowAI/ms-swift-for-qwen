# Copyright (c) ModelScope Contributors. All rights reserved.
"""Native TE/Megatron CPU replay; no CUDA kernels or communication workload."""
import importlib.util
import io
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
    from megatron.core.dist_checkpointing.mapping import LocalNonpersistentObject, ShardedObject, ShardedTensor
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
    from megatron.core.optimizer.optimizer import ChainedOptimizer
    from transformer_engine.pytorch.optimizers import FusedAdam
except ImportError:
    torch = None

SOURCE = Path(__file__).resolve().parents[2] / 'swift/megatron/utils/checkpoint_cpu_state.py'
spec = importlib.util.spec_from_file_location('checkpoint_cpu_state_tested', SOURCE)
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


@unittest.skipIf(torch is None, 'Requires installed Torch, Megatron and Transformer Engine')
class CheckpointCPUStateTests(unittest.TestCase):

    def make_optimizer(self):
        params = [torch.nn.Parameter(torch.arange(4, dtype=torch.bfloat16)) for _ in range(2)]
        # Only the CUDA-allocating constructor is bypassed; export methods are native.
        inner = FusedAdam.__new__(FusedAdam)
        torch.optim.Optimizer.__init__(inner, params, {'lr': 1e-5, 'step': 5})
        inner.name_to_dtype_map = {
            'exp_avg': torch.bfloat16,
            'exp_avg_sq': torch.bfloat16,
            'master_param': torch.float32,
        }
        inner.store_param_remainders = True
        inner._scales = {}
        for index, param in enumerate(params):
            inner.state[param] = {
                'exp_avg': torch.tensor([0, -0.25, 0.5, 2 + index], dtype=torch.bfloat16),
                'exp_avg_sq': torch.tensor([0, 0.125, 0.75, 4 + index], dtype=torch.bfloat16),
                'master_param': torch.tensor([-32768, -1, 0, 32767], dtype=torch.int16),
            }
            inner._scales[param] = {'exp_avg': torch.ones(1), 'exp_avg_sq': torch.ones(1)}
        optim = DistributedOptimizer.__new__(DistributedOptimizer)
        optim.optimizer = inner
        optim.config = SimpleNamespace(use_precision_aware_optimizer_no_fp8_or_ds_fp8=True)
        optim.grad_scaler = None
        optim.ddp_config = SimpleNamespace(use_megatron_fsdp=False)
        optim.data_parallel_group = SimpleNamespace(rank=lambda: 0, size=lambda: 1)
        optim.data_parallel_group_idx = 0
        optim.distributed_optimizer_instance_id = 0
        optim.model_param_group_index_map = {param: (0, index) for index, param in enumerate(params)}
        dtype = (torch.bfloat16, torch.bfloat16)
        param_map = {
            param: {
                'gbuf_local': SimpleNamespace(start=index * 4, end=(index + 1) * 4)
            }
            for index, param in enumerate(params)
        }
        optim.gbuf_ranges = [{dtype: [{'param_map': param_map}]}]
        optim.per_bucket_numel = [[8]]
        optim.per_bucket_numel_unpadded = [[8]]
        optim.buffers = [SimpleNamespace(buckets=[SimpleNamespace(numel_unpadded=8, grad_data=torch.zeros(8))])]
        return optim

    def export(self, optim):
        return adapter.optimizer_sharded_state_dict(optim, {},
                                                    {'metadata': {
                                                        'distrib_optim_sharding_type': 'dp_reshardable'
                                                    }})

    def assert_nested_equal(self, actual, expected):
        if isinstance(actual, torch.Tensor):
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertTrue(torch.equal(actual, expected))
        elif isinstance(actual, (ShardedTensor, ShardedObject, LocalNonpersistentObject)):
            self.assert_nested_equal(vars(actual), vars(expected))
        elif isinstance(actual, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key in actual:
                self.assert_nested_equal(actual[key], expected[key])
        elif isinstance(actual, (list, tuple)):
            self.assertEqual(len(actual), len(expected))
            for a, b in zip(actual, expected):
                self.assert_nested_equal(a, b)
        else:
            self.assertEqual(actual, expected)

    def test_stages_before_cast_and_matches_native_sharded_export(self):
        optim = self.make_optimizer()
        expected = optim.sharded_state_dict({}, metadata={'distrib_optim_sharding_type': 'dp_reshardable'})
        live = [value for state in optim.optimizer.state.values() for value in state.values()]
        original_float = torch.Tensor.float

        def guarded_float(tensor, *args, **kwargs):
            if any(tensor is value for value in live):
                raise AssertionError('optimizer state cast before CPU staging')
            return original_float(tensor, *args, **kwargs)

        with patch.object(torch.Tensor, 'float', guarded_float):
            actual = self.export(optim)
        self.assert_nested_equal(actual, expected)
        self.assertNotIn('state_dict', vars(optim.optimizer))
        self.assertNotIn('get_unscaled_state', vars(optim.optimizer))

    def test_snapshot_is_independent_and_native_state_restore_preserves_values(self):
        optim = self.make_optimizer()
        before = [{key: value.clone() for key, value in state.items()} for state in optim.optimizer.state.values()]
        snapshot = self.export(optim)
        dtype = (torch.bfloat16, torch.bfloat16)
        rows = snapshot['param_state'][0][dtype][0]
        buffer = io.BytesIO()
        torch.save(snapshot, buffer)
        buffer.seek(0)
        loaded = torch.load(buffer, weights_only=False)
        self.assert_nested_equal(loaded, snapshot)
        for index, (param, row) in enumerate(zip(optim.optimizer.param_groups[0]['params'], rows)):
            for source, target in [('exp_avg', 'exp_avg'), ('exp_avg_sq', 'exp_avg_sq'), ('master_param', 'param')]:
                value = row[target].data
                self.assertEqual(value.device.type, 'cpu')
                self.assertNotEqual(value.data_ptr(), optim.optimizer.state[param][source].data_ptr())
                optim.optimizer.state[param][source].zero_()
                optim.optimizer.set_scaled_state(param, source, value)
                self.assertTrue(torch.equal(optim.optimizer.state[param][source], before[index][source]))

    def test_restores_instance_methods_after_export_failure(self):
        optim = self.make_optimizer()
        inner = optim.optimizer
        original = inner.get_unscaled_state
        inner.get_unscaled_state = original
        seen = []

        def fail(*args, **kwargs):
            seen.append(inner.get_unscaled_state is not original)
            raise RuntimeError('injected export failure')

        with patch.object(optim, 'sharded_state_dict', side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, 'injected export failure'):
                self.export(optim)
        self.assertEqual(seen, [True])
        self.assertIs(inner.get_unscaled_state, original)
        self.assertNotIn('state_dict', vars(inner))

    def test_other_formats_and_loading_use_native_path(self):
        optim = self.make_optimizer()
        original = optim.optimizer.get_unscaled_state
        for kwargs in [
            {
                'metadata': {
                    'distrib_optim_sharding_type': 'fully_reshardable'
                }
            },
            {
                'metadata': {
                    'distrib_optim_sharding_type': 'dp_reshardable'
                },
                'is_loading': True
            },
        ]:
            with patch.object(optim, 'sharded_state_dict', return_value='native') as export:
                self.assertEqual(adapter.optimizer_sharded_state_dict(optim, {}, kwargs), 'native')
                self.assertEqual(optim.optimizer.get_unscaled_state, original)
                export.assert_called_once_with({}, **kwargs)

    def test_dense_and_expert_optimizer_chain_keeps_native_keys(self):
        chain = ChainedOptimizer.__new__(ChainedOptimizer)
        chain.chained_optimizers = [self.make_optimizer(), self.make_optimizer()]
        expected = chain.sharded_state_dict({}, metadata={'distrib_optim_sharding_type': 'dp_reshardable'})
        actual = self.export(chain)
        self.assert_nested_equal(actual, expected)
        self.assertEqual(set(actual), {0, 1})
        for child in chain.chained_optimizers:
            self.assertNotIn('state_dict', vars(child.optimizer))
            self.assertNotIn('get_unscaled_state', vars(child.optimizer))

    def test_scaled_fp16_state_is_not_adapted(self):
        optim = self.make_optimizer()
        optim.optimizer.name_to_dtype_map['exp_avg'] = torch.float16
        original = optim.optimizer.get_unscaled_state

        def native(*args, **kwargs):
            self.assertEqual(optim.optimizer.get_unscaled_state, original)
            self.assertNotIn('state_dict', vars(optim.optimizer))
            return 'native'

        with patch.object(optim, 'sharded_state_dict', side_effect=native):
            self.assertEqual(self.export(optim), 'native')


if __name__ == '__main__':
    unittest.main()
