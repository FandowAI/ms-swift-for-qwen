# Copyright (c) ModelScope Contributors. All rights reserved.
"""Remote (server) training of task heads on a plain causal-lm host: the loss is set by CLASS NAME
(instances cannot cross HTTP) and the readout head rides the adapter channel; each task's loss
class and kwargs must match what the local ``configure_*_loss`` family builds.
"""
import pytest
from typing import Any, Dict, List, Optional

from swift.dev.builder.remote import _remote_task_head_kwargs, configure_remote_loss
from swift.dev.config import ModelConfig, TrainConfig


class _RecordingModel:
    """The client-side handle face: names + scalar kwargs only."""

    def __init__(self) -> None:
        self.calls: List[tuple] = []

    def set_loss(self, loss_cls: str, **kwargs: Any) -> None:
        self.calls.append(('set_loss', loss_cls, kwargs))


def _model(task_type: str, num_labels: Optional[int] = None, problem_type: Optional[str] = None) -> ModelConfig:
    return ModelConfig(model='m', task_type=task_type, num_labels=num_labels, problem_type=problem_type)


def test_embedding_dispatches_the_contrastive_loss_by_class_name():
    model = _RecordingModel()
    configure_remote_loss(model, TrainConfig(), task_type='embedding', model_config=_model('embedding'))
    assert model.calls == [('set_loss', 'InfonceLoss', {})]


def test_seq_cls_dispatches_with_problem_type_and_num_labels():
    model = _RecordingModel()
    mc = _model('seq_cls', num_labels=3, problem_type='single_label_classification')
    configure_remote_loss(model, TrainConfig(), task_type='seq_cls', model_config=mc)
    assert model.calls == [('set_loss', 'SeqClsLoss', {'problem_type': 'single_label_classification', 'num_labels': 3})]


def test_seq_cls_without_num_labels_fails_loudly():
    model = _RecordingModel()
    mc = _model('seq_cls', problem_type='single_label_classification')
    with pytest.raises(ValueError, match='num_labels is required'):
        configure_remote_loss(model, TrainConfig(), task_type='seq_cls', model_config=mc)


def test_reranker_and_generative_reranker_dispatch_the_pointwise_loss():
    for task_type in ('reranker', 'generative_reranker'):
        model = _RecordingModel()
        configure_remote_loss(model, TrainConfig(), task_type=task_type, model_config=_model(task_type))
        assert model.calls == [('set_loss', 'PointwiseRerankerLoss', {})], task_type


def test_decision_dispatches_the_dev_scoring_loss_by_class_name():
    model = _RecordingModel()
    configure_remote_loss(model, TrainConfig(), task_type='decision', model_config=_model('decision'))
    assert model.calls == [('set_loss', 'ScoringLoss', {})]


def test_causal_lm_main_line_is_unchanged():
    model = _RecordingModel()
    configure_remote_loss(model, TrainConfig(), task_type=None, model_config=_model('causal_lm'))
    name, kwargs = model.calls[0][1], model.calls[0][2]
    assert name == 'CrossEntropyLoss'
    assert kwargs['reduction'] == 'sum' and kwargs['label_smoothing'] == 0.0


def test_channel_loss_unpacks_only_the_builtin_instance(monkeypatch):
    import pickle
    import twinkle.loss
    from twinkle.loss.channel import ChannelLoss

    from swift.dev.loss import configure_loss
    from swift.dev.utils import naming

    model = _RecordingModel()
    configure_loss(model, enable_channel_loss=True, dft=True)
    loss = pickle.loads(pickle.dumps(model.calls[-1][1]))
    assert isinstance(loss, ChannelLoss) and not loss.accepts_packed_sequences and loss.dft
    assert ChannelLoss.accepts_packed_sequences and twinkle.loss.CrossEntropyLoss.accepts_packed_sequences

    class CustomChannel(ChannelLoss):
        pass

    monkeypatch.setattr(naming, '_DEV_LOSS_MAPPING', dict(naming._DEV_LOSS_MAPPING))
    monkeypatch.setattr(twinkle.loss, 'CustomChannel', CustomChannel, raising=False)
    naming.register_loss('custom_channel')(CustomChannel)
    configure_loss(model, loss_type='custom_channel')
    assert model.calls[-1][1].accepts_packed_sequences
    with pytest.raises(ValueError, match='fused_linear_cross_entropy'):
        configure_loss(model, enable_channel_loss=True, fused_linear_cross_entropy=True)


def test_remote_channel_loss_never_sends_an_ignored_packing_flag(monkeypatch):
    from twinkle.loss.channel import ChannelLoss

    model = _RecordingModel()
    cfg = TrainConfig(enable_channel_loss=True)
    monkeypatch.setattr(ChannelLoss, 'accepts_packed_sequences', False)
    with pytest.raises(ValueError, match='HTTP'):
        configure_remote_loss(model, cfg, packed_megatron=True)
    assert not model.calls
    configure_remote_loss(model, cfg)
    assert model.calls[0][1] == 'ChannelLoss' and 'accepts_packed_sequences' not in model.calls[0][2]


def test_native_metric_matches_unpacked_channel_loss_and_gradient():
    import torch
    from twinkle.processor import InputProcessor

    from swift.dev.loss import configure_loss
    from swift.dev.metric.grouped_validation import GroupedValidation

    model = _RecordingModel()
    configure_loss(model, enable_channel_loss=True)
    loss = model.calls[0][1]
    scores = torch.tensor([[-1., -2., -4., -3., -5., -6., -7.]], requires_grad=True)
    packed = dict(
        labels=torch.tensor([[2, 3, -100, 4, -100, 5, -100]]),
        position_ids=torch.tensor([[0, 1, 2, 0, 1, 0, 1]]),
        channel=['a', 'b', 'a'])
    with pytest.raises(ValueError, match='channel has 3 entries'):
        loss(packed, dict(logps=scores))
    batch, outputs = InputProcessor(framework='megatron').unpack_packed_sequences(packed, dict(logps=scores))
    result = loss(batch, outputs)
    assert result['loss'].item() == 12
    grad, = torch.autograd.grad(result['loss'], scores)
    assert grad.tolist() == [[-1., -1., 0., -1., 0., -1., 0.]]
    metric = GroupedValidation(None, None, channels=['a', 'b', 'c'], native_stats=True, packed=True)
    with pytest.raises(ValueError, match='fallback'):
        GroupedValidation(None, None, channels=['a', 'b'], native_stats=True, fallback='b')
    metric.accumulate([batch], result)
    assert metric.calculate() == dict(loss=3., loss_a=3., loss_b=3., tokens_total=4, tokens_a=3, tokens_b=1, tokens_c=0)
    metric.accumulate([batch], dict(result, num_tokens=5))
    with pytest.raises(ValueError):
        metric.calculate()
    metric.accumulate([batch], result)
    assert metric.calculate()['tokens_total'] == 4


@pytest.mark.parametrize('bad', ['missing', 'swapped', 'negative', 'nan', 'fractional', 'unknown', 'shape', 'total'])
def test_native_channel_stat_errors_are_deferred_to_calculate(bad):
    import torch

    from swift.dev.metric.grouped_validation import GroupedValidation

    stats = {'a': torch.tensor([5., 2.]), 'b': torch.tensor([3., 1.])}
    if bad == 'missing':
        del stats['a']
    elif bad == 'swapped':
        stats['a'], stats['b'] = stats['b'], stats['a']
    elif bad == 'unknown':
        stats['other'] = stats.pop('a')
    elif bad == 'shape':
        stats['a'] = stats['a'][None]
    elif bad == 'nan':
        stats['a'][0] = float('nan')
    elif bad == 'negative':
        stats['a'][0], stats['b'][0] = -1., 9.
    elif bad == 'fractional':
        stats['a'][1], stats['b'][1] = 1.5, 1.5
    metric = GroupedValidation(None, None, channels=['a', 'b'], native_stats=True)
    batch = dict(labels=torch.tensor([[1, 2], [3, -100]]), channel=['a', 'b'])
    metric.accumulate(batch, dict(channel_loss=stats, loss=9. if bad == 'total' else 8., num_tokens=3))
    with pytest.raises(ValueError):
        metric.calculate()


def test_grouped_cp_requires_explicit_replicated_packed_statistics():
    from types import SimpleNamespace

    from swift.dev.metric.grouped_validation import GroupedValidation

    mesh = SimpleNamespace(cp_world_size=2, dp_world_size=1, pp_world_size=1, vpp_size=None)
    with pytest.raises(ValueError, match='replicated_cp'):
        GroupedValidation(mesh, None, channels=['a'], packed=True)
    with pytest.raises(ValueError, match='replicated_cp'):
        GroupedValidation(mesh, None, channels=['a'], replicated_cp=True)
    for change in (dict(cp_world_size=1), dict(dp_world_size=2), dict(vpp_size=2)):
        invalid = SimpleNamespace(**{**vars(mesh), **change})
        with pytest.raises(ValueError, match='replicated_cp'):
            GroupedValidation(invalid, None, channels=['a'], packed=True, replicated_cp=True)


def test_head_kwargs_build_the_server_side_head():
    assert _remote_task_head_kwargs('embedding', _model('embedding')) == {}
    assert _remote_task_head_kwargs('generative_reranker', _model('generative_reranker')) == {}
    assert _remote_task_head_kwargs('seq_cls', _model('seq_cls', num_labels=3)) == {'task': 'seq_cls', 'num_labels': 3}
    assert _remote_task_head_kwargs('reranker', _model('reranker')) == {'task': 'reranker', 'num_labels': 1}


def test_head_kwargs_without_num_labels_fail_loudly():
    with pytest.raises(ValueError, match='num_labels is required'):
        _remote_task_head_kwargs('seq_cls', _model('seq_cls'))


def test_register_loss_exports_dev_classes_into_the_twinkle_namespace():
    # The decision losses live in swift.dev; set_loss resolves a class NAME through
    # twinkle.loss (construct_class), so register_loss must have exported them there.
    import twinkle.loss
    from twinkle.loss import Loss
    from twinkle.utils import construct_class

    import swift.dev.loss.decision  # noqa: F401 -- register_loss side effect

    for cls_name in ('ScoringLoss', 'DistillRPSLoss', 'SmoothBrierLoss', 'CERPSLoss'):
        instance = construct_class(cls_name, Loss, twinkle.loss)
        assert type(instance).__name__ == cls_name
