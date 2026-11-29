# Copyright (c) ModelScope Contributors. All rights reserved.
import ast
import contextlib
import importlib.util
import pytest
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'swift' / 'megatron'


@pytest.fixture
def adapter(monkeypatch):
    """Load the production policy without Swift's GPU/distributed import side effects."""
    te = ModuleType('megatron.core.extensions.transformer_engine')

    class Linear:
        te_quant_params = None

        def forward(self, x):
            return x

    te.TEGroupedLinear = type('TEGroupedLinear', (Linear, ), {})
    te.TEColumnParallelLinear = type('TEColumnParallelLinear', (Linear, ), {})
    te.TERowParallelLinear = type('TERowParallelLinear', (Linear, ), {})
    te.TEDotProductAttention = type('TEDotProductAttention', (), {'forward': lambda self, x: x})
    te.TEQuantizationParams = SimpleNamespace
    te.TEQuantizationRecipe = SimpleNamespace
    monkeypatch.setitem(sys.modules, te.__name__, te)
    spec = importlib.util.spec_from_file_location('shared_fp8_cpu', SOURCE / 'fp8.py')
    fp8 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fp8)
    return SimpleNamespace(fp8=fp8, te=te)


@pytest.fixture
def policy_adapter(adapter, monkeypatch):
    torch = ModuleType('torch')
    torch.bfloat16 = 'bf16'
    monkeypatch.setitem(sys.modules, 'torch', torch)
    pytorch = ModuleType('transformer_engine.pytorch')
    contexts = []

    @contextlib.contextmanager
    def fp8_autocast(*, enabled):
        contexts.append(enabled)
        yield

    pytorch.fp8_autocast = fp8_autocast
    monkeypatch.setitem(sys.modules, pytorch.__name__, pytorch)
    adapter.contexts = contexts
    return adapter


def _model(adapter):
    te = adapter.te
    prefix = 'decoder.layers.0.mlp.'
    modules = {
        prefix + 'experts.linear_fc1': te.TEGroupedLinear(),
        prefix + 'experts.linear_fc2': te.TEGroupedLinear(),
        prefix + 'shared_experts.linear_fc1': te.TEColumnParallelLinear(),
        prefix + 'shared_experts.linear_fc2': te.TERowParallelLinear(),
        prefix + 'shared_experts.gate': te.TEColumnParallelLinear(),
        prefix + 'router': te.TEColumnParallelLinear(),
        'decoder.layers.0.self_attention.linear_qkv': te.TEColumnParallelLinear(),
        'decoder.layers.0.self_attention.core_attention': te.TEDotProductAttention(),
    }
    config = SimpleNamespace(fp8='hybrid', fp8_recipe='delayed', params_dtype='bf16', fp8_param=False)
    return SimpleNamespace(config=config, named_modules=lambda: iter(modules.items())), modules


def test_default_keeps_shared_gate_router_attention_bf16(policy_adapter):
    model, modules = _model(policy_adapter)
    counts = policy_adapter.fp8.configure_expert_fp8([model], True)
    assert counts == {'experts': 2, 'non_experts': 6}
    for name, module in modules.items():
        if '.experts.' in name:
            assert module.te_quant_params is None
        elif hasattr(module, 'te_quant_params'):
            recipe = module.te_quant_params
            assert recipe.training_recipe.override_quantized_autocast
            assert recipe.training_recipe.fp8_quantization_recipe is None
            assert recipe.evaluation_recipe == recipe.training_recipe
    attention = modules['decoder.layers.0.self_attention.core_attention']
    assert attention.forward(123) == 123
    assert attention.forward(456) == 456
    assert policy_adapter.contexts == [False, False]


def test_shared_only_two_supported_linears_inherit_fp8(policy_adapter):
    model, modules = _model(policy_adapter)
    counts = policy_adapter.fp8.configure_expert_fp8([model], True, True)
    assert counts == {'experts': 2, 'shared_experts': 2, 'non_experts': 4}
    for name, module in modules.items():
        if '.experts.' in name or '.shared_experts.linear_fc' in name:
            assert module.te_quant_params is None
        elif hasattr(module, 'te_quant_params'):
            assert module.te_quant_params.training_recipe.fp8_quantization_recipe is None
    assert model.config.params_dtype == 'bf16'
    assert not model.config.fp8_param


def test_disabled_and_shared_requires_expert_only(policy_adapter):
    model, modules = _model(policy_adapter)
    assert policy_adapter.fp8.configure_expert_fp8([model]) == {'experts': 0, 'non_experts': 0}
    with pytest.raises(ValueError, match='requires fp8_expert_only'):
        policy_adapter.fp8.configure_expert_fp8([model], shared_expert=True)
    assert all(getattr(module, 'te_quant_params', None) is None for module in modules.values())


@pytest.mark.parametrize('change', [
    {
        'fp8': None
    },
    {
        'fp8': 'e4m3'
    },
    {
        'fp8_recipe': 'mxfp8'
    },
    {
        'params_dtype': 'fp16'
    },
    {
        'fp8_param': True
    },
    {
        'fp4': 'e2m1'
    },
    {
        'fp4_param': True
    },
    {
        'quant_recipe': object()
    },
    {
        'use_transformer_engine_op_fuser': True
    },
])
def test_reject_incompatible_config_before_mutating(policy_adapter, change):
    model, modules = _model(policy_adapter)
    for key, value in change.items():
        setattr(model.config, key, value)
    with pytest.raises(ValueError):
        policy_adapter.fp8.configure_expert_fp8([model], True, True)
    assert all(getattr(module, 'te_quant_params', None) is None for module in modules.values())


@pytest.mark.parametrize('failure', ['missing', 'incomplete', 'wrong_type', 'grouped', 'existing', 'no_routed'])
def test_fail_closed_shared_pairs_without_partial_mutation(policy_adapter, failure):
    model, modules = _model(policy_adapter)
    fc1 = 'decoder.layers.0.mlp.shared_experts.linear_fc1'
    fc2 = 'decoder.layers.0.mlp.shared_experts.linear_fc2'
    if failure == 'missing':
        del modules[fc1], modules[fc2]
    elif failure == 'incomplete':
        del modules[fc2]
    elif failure == 'wrong_type':
        modules[fc1] = policy_adapter.te.TERowParallelLinear()
    elif failure == 'grouped':
        modules[fc1] = policy_adapter.te.TEGroupedLinear()
    elif failure == 'existing':
        modules[fc2].te_quant_params = 'user recipe'
    else:
        for name in list(modules):
            if '.experts.' in name:
                del modules[name]
    before = {name: getattr(module, 'te_quant_params', None) for name, module in modules.items()}
    with pytest.raises((ValueError, RuntimeError)):
        policy_adapter.fp8.configure_expert_fp8([model], True, True)
    assert before == {name: getattr(module, 'te_quant_params', None) for name, module in modules.items()}
    assert policy_adapter.contexts == []


@pytest.fixture
def native(adapter, monkeypatch):
    gemm = ModuleType('transformer_engine.pytorch.cpp_extensions.gemm')
    storage = ModuleType('transformer_engine.pytorch.tensor.storage.float8_tensor_storage')

    class Float8TensorStorage:

        def __init__(self, dtype=7):
            self._fp8_dtype = dtype

    storage.Float8TensorStorage = Float8TensorStorage
    calls = []
    result = object()

    def generic_gemm(A, transa, B, transb, *args, **kwargs):
        calls.append((A, transa, B, transb, args, kwargs))
        if kwargs.get('fail'):
            raise RuntimeError('native failure')
        return result

    gemm.tex = SimpleNamespace(generic_gemm=generic_gemm)
    monkeypatch.setitem(sys.modules, gemm.__name__, gemm)
    monkeypatch.setitem(sys.modules, storage.__name__, storage)
    return SimpleNamespace(gemm=gemm, storage=Float8TensorStorage, calls=calls, result=result)


def test_shared_native_counts_are_scoped_fp8_only_and_preserve_calls(adapter, native):
    model, modules = _model(adapter)
    fc1 = modules['decoder.layers.0.mlp.shared_experts.linear_fc1']
    fc2 = modules['decoder.layers.0.mlp.shared_experts.linear_fc2']
    for module in (fc1, fc2):
        module.forward = lambda a, b, **kw: native.gemm.tex.generic_gemm(a, True, b, False, 42, **kw)
    telemetry = adapter.fp8.SharedExpertGemmTelemetry()
    telemetry.install([model])
    telemetry.install([model])
    a, b = native.storage(), native.storage(8)
    assert fc1.forward(a, b, alpha=1.0) is native.result
    assert native.calls[-1] == (a, True, b, False, (42, ), {'alpha': 1.0})
    fc1.forward(a, b)  # An activation-checkpoint replay is another forward dispatch.
    fc2.forward(a, b)
    fc2.forward(object(), b)  # BF16/mixed operands do not establish FP8 GEMM.
    fc2.forward(native.storage(6), b)  # Non-FP8 native storage is excluded.
    native.gemm.tex.generic_gemm(a, True, b, False)  # Unrelated TE layer.
    assert telemetry.take_delta() == {'linear_fc1_forward': 2, 'linear_fc2_forward': 1}
    assert telemetry.take_delta() == {'linear_fc1_forward': 0, 'linear_fc2_forward': 0}
    with pytest.raises(RuntimeError, match='native failure'):
        fc1.forward(a, b, fail=True)
    native.gemm.tex.generic_gemm(a, True, b, False)
    assert telemetry.take_delta() == {'linear_fc1_forward': 0, 'linear_fc2_forward': 0}


def test_native_scope_restored_after_nested_forward(adapter, native):
    model, modules = _model(adapter)
    fc1 = modules['decoder.layers.0.mlp.shared_experts.linear_fc1']
    fc2 = modules['decoder.layers.0.mlp.shared_experts.linear_fc2']
    a, b = native.storage(), native.storage()
    fc2.forward = lambda: native.gemm.tex.generic_gemm(a, True, b, False)

    def outer():
        fc2.forward()
        return native.gemm.tex.generic_gemm(a, True, b, False)

    fc1.forward = outer
    telemetry = adapter.fp8.SharedExpertGemmTelemetry()
    telemetry.install([model])
    assert fc1.forward() is native.result
    assert telemetry.take_delta() == {'linear_fc1_forward': 1, 'linear_fc2_forward': 1}


def test_cpu_autograd_and_checkpoint_outputs_unchanged(adapter, native):
    """Real CPU BF16 autograd checks the wrapper; native FP8 arithmetic needs a GPU run."""
    torch = pytest.importorskip('torch')
    from torch.utils.checkpoint import checkpoint

    class Column(torch.nn.Linear):
        te_quant_params = None

    class Row(torch.nn.Linear):
        te_quant_params = None

    adapter.te.TEColumnParallelLinear = Column
    adapter.te.TERowParallelLinear = Row
    model = torch.nn.Module()
    model.shared_experts = torch.nn.Module()
    model.shared_experts.linear_fc1 = Column(8, 16, bias=False, dtype=torch.bfloat16)
    model.shared_experts.linear_fc2 = Row(16, 8, bias=False, dtype=torch.bfloat16)
    fc1, fc2 = model.shared_experts.linear_fc1, model.shared_experts.linear_fc2
    x = torch.randn(4, 8, dtype=torch.bfloat16, requires_grad=True)

    def forward(x):
        return fc2(fc1(x).relu())

    expected = forward(x)
    expected.sum().backward()
    gradients = [parameter.grad.clone() for parameter in model.parameters()]
    dx = x.grad.clone()
    model.zero_grad()
    x.grad = None
    telemetry = adapter.fp8.SharedExpertGemmTelemetry()
    telemetry.install([model])
    actual = checkpoint(forward, x, use_reentrant=True)
    actual.sum().backward()
    assert torch.equal(actual, expected)
    assert torch.equal(x.grad, dx)
    assert all(torch.equal(p.grad, grad) for p, grad in zip(model.parameters(), gradients))
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())
    assert telemetry.take_delta() == {'linear_fc1_forward': 0, 'linear_fc2_forward': 0}


def test_trainer_rejects_shared_without_expert_before_model_construction():
    """Execute the actual method with a forbidden model factory, without importing CUDA."""
    tree = ast.parse((SOURCE / 'trainers/base.py').read_text())
    method = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == 'prepare_model')
    namespace = {}

    def forbidden(*args):
        pytest.fail('invalid arguments reached model construction')

    namespace['get_mcore_model'] = forbidden
    exec(compile(ast.Module(body=[method], type_ignores=[]), '<prepare_model>', 'exec'), namespace)
    args = SimpleNamespace(precision_policy=None, fp8_expert_only=False, fp8_shared_expert=True)
    with pytest.raises(ValueError, match='requires fp8_expert_only'):
        namespace['prepare_model'](SimpleNamespace(args=args))
