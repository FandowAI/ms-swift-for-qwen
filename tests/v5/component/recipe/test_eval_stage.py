# Copyright (c) ModelScope Contributors. All rights reserved.
"""Evaluation observations must persist under stage='evaluation', never 'train'."""

import json
import pytest
from types import SimpleNamespace as NS

from swift.dev.config import DatasetConfig, DistributedConfig, ModelConfig, TrainConfig
from swift.dev.recipe import supervised
from swift.dev.recipe.supervised import _Evaluation
from swift.dev.recipe.utils import RunTracker


def _read_records(tracker, tmp_path):
    # The jsonl reporter offloads I/O to a background writer; flush before reading back.
    if tracker._metric_reporter is not None:
        tracker._metric_reporter.flush(timeout_s=10)
    path = tmp_path / 'metrics_raw.jsonl'
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _mount_evaluation(tmp_path, monkeypatch, result, global_step):
    tracker = RunTracker(None, str(tmp_path))
    ev = _Evaluation.__new__(_Evaluation)
    ev.predict_with_generate = False
    ev.model = object()
    # _Evaluation holds the dataloader directly.
    ev.eval_dataloader = object()
    ev.eval_iters = 1
    ev.manual_gc = False
    ev.manual_gc_eval = False
    ev.micro_step_fn = None
    ev.micro_batch_size = 1
    ev.eval_group_size = 1
    ev.grouped_packed_eval = False
    ev.eval_callback = None
    ev.history = []
    ev.best_step, ev.best_ckpt, ev.warned_eval_dp = 0, None, False
    ev.save, ev.save_on_best = None, False
    ev.metric_for_best_model = None
    ev.greater_is_better = False
    ev.output_dir = str(tmp_path)
    ev.state = NS(
        global_step=global_step,
        tracker=tracker,
        best_metric=None,
        publish_state=lambda metrics: None,
        handler=NS(on_evaluate=lambda metrics: None),
        display=NS(evaluate=lambda metrics, step: None),
    )
    monkeypatch.setattr(supervised, 'evaluate_loss', lambda *a, **k: result)
    return ev


def test_eval_record_persists_under_evaluation_stage(tmp_path, monkeypatch):
    ev = _mount_evaluation(tmp_path, monkeypatch, {'eval_loss': 0.5, 'step': 7}, global_step=7)
    result = ev.evaluate()
    assert result == {'eval_loss': 0.5, 'step': 7}
    records = _read_records(ev.state.tracker, tmp_path)
    assert len(records) == 1
    assert records[0]['stage'] == 'evaluation'
    assert records[0]['optimizer_step'] == 7
    assert records[0]['values']['eval_loss'] == 0.5


def test_train_record_default_stage_control(tmp_path):
    tracker = RunTracker(None, str(tmp_path))
    tracker.log({'loss': 1.0}, 3)
    records = _read_records(tracker, tmp_path)
    assert len(records) == 1
    assert records[0]['stage'] == 'train'
    assert records[0]['optimizer_step'] == 3


def test_eval_none_persists_nothing(tmp_path, monkeypatch):
    ev = _mount_evaluation(tmp_path, monkeypatch, None, global_step=7)
    assert ev.evaluate() is None
    assert _read_records(ev.state.tracker, tmp_path) == []


def test_log_honors_explicit_stage(tmp_path):
    tracker = RunTracker(None, str(tmp_path))
    tracker.log({'eval_loss': 0.25}, 4, stage='evaluation')
    records = _read_records(tracker, tmp_path)
    assert len(records) == 1
    assert records[0]['stage'] == 'evaluation'


def test_eval_record_step_alignment(tmp_path, monkeypatch):
    ev = _mount_evaluation(tmp_path, monkeypatch, {'eval_loss': 0.9, 'step': 12}, global_step=12)
    ev.evaluate()
    records = _read_records(ev.state.tracker, tmp_path)
    assert len(records) == 1
    assert records[0]['optimizer_step'] == 12
    assert records[0]['stage'] == 'evaluation'


def test_eval_mirrors_loss_inputs_but_not_the_forward_task():
    """evaluate_loss mirrors forward's loss INPUTS (ref_logps, KTO label/z_kl) but not ``task`` or
    ``micro_batch_size``: the remote calculate_loss AdapterRequest declares neither and rejects them."""
    from swift.dev.recipe.utils import evaluate_loss

    seen = {}

    class _Model:

        def forward_only(self, **kwargs):
            seen['forward'] = kwargs

        def calculate_loss(self, **kwargs):
            seen['loss'] = kwargs

        def calculate_metric(self, **kwargs):
            return {'loss': 0.5}

    evaluate_loss(
        _Model(), [[{
            'input_ids': [1, 2]
        }]],
        eval_iters=1,
        manual_gc=False,
        manual_gc_eval=False,
        global_step=0,
        micro_step_kwargs=lambda chunk, **_: {
            'inputs': chunk,
            'task': 'seq_cls',
            'micro_batch_size': 2,
            'gradient_accumulation_steps': 1,
            'ref_logps': [0.1]
        })

    assert seen['forward']['task'] == 'seq_cls', 'the forward must still be told its task'
    assert 'task' not in seen['loss'], 'task shapes the forward, not the loss'
    assert 'inputs' not in seen['loss']
    assert 'micro_batch_size' not in seen['loss'], 'micro_batch_size plans the forward split'
    assert seen['loss']['gradient_accumulation_steps'] == 1, 'a declared AdapterRequest field rides'
    assert seen['loss']['ref_logps'] == [0.1], 'loss inputs must still ride along'


@pytest.mark.parametrize('limit,expected', [(-1, [8] * 23 + [7]), (10, [8, 2])])
def test_grouped_packed_eval_keeps_short_forward(limit, expected):
    from twinkle.processor import make_precollated_batch

    from swift.dev.recipe.sft.run_sft import _supervised_micro_kwargs

    class Batches:

        def __len__(self):
            return 191

        def __iter__(self):
            for i in range(len(self)):
                assert i < sum(expected)
                yield [make_precollated_batch({'index': i}, sample_count=1)]

    calls = []
    state = NS(
        global_step=2,
        best_metric=None,
        tracker=NS(log=lambda *a, **k: None),
        handler=NS(on_evaluate=lambda metrics: None),
        publish_state=lambda metrics: None,
        display=NS(evaluate=lambda metrics, step: None))
    model = NS(
        forward_only=lambda inputs, task, gradient_accumulation_steps: calls.append([x['index'] for x in inputs]),
        calculate_loss=lambda gradient_accumulation_steps: None,
        calculate_metric=lambda is_training: {'loss': 1.})
    evaluation = _Evaluation(
        model,
        Batches(),
        'causal_lm',
        state,
        TrainConfig(eval_iters=limit, eval_group_size=8),
        None,
        _supervised_micro_kwargs('causal_lm'),
        '.',
        manual_gc=False,
        manual_gc_eval=False,
        greater_is_better=False,
        packed_eval=True)
    assert evaluation.evaluate()['eval_loss'] == 1.
    assert list(map(len, calls)) == expected
    assert [i for call in calls for i in call] == list(range(sum(expected)))


def _packed_loader(dataset, train, *, vpp=None, is_val=True):
    from twinkle import DeviceMesh, initialize

    from swift.dev.builder.dataset import _build_split_dataloader
    from swift.dev.config.validate import check_eval_grouping

    initialize(mode='local')
    config = DatasetConfig(packing=True, dataloader_num_workers=0, dataloader_pin_memory=False)
    dist = DistributedConfig(
        backend='megatron', mode='local', pipeline_model_parallel_size=2, virtual_pipeline_model_parallel_size=vpp)
    check_eval_grouping(train, dist, config, ModelConfig(task_type='causal_lm'), None, None)
    return _build_split_dataloader(
        dataset, config, train, dist, is_val=is_val, device_mesh=DeviceMesh.from_sizes(dp_size=2, device_type='cpu'))


def test_align_only_validation_documents():
    from datasets import Dataset

    from swift.dev.dataset.packing import EncodedPackingDataset

    widths = [8, 2, 3, 3, 8, 8]
    data = Dataset.from_dict({'lengths': widths, 'input_ids': [[i] * n for i, n in enumerate(widths)]})
    packs = EncodedPackingDataset(NS(max_length=8), data, packing_strategy='sequential')
    train = TrainConfig(eval_group_size=3, eval_align_packs=True)
    before = packs.packed_idx
    assert before == [[0], [1, 2, 3], [4], [5]]
    training = _packed_loader(packs, train, is_val=False)
    aligned = _packed_loader(packs, train).dataset
    assert training.dataset.packed_idx is before
    assert aligned.packed_idx == [[i] for i in range(6)]
    assert aligned.packed_length == widths
    assert _packed_loader(aligned, train).dataset is aligned
    with pytest.raises(ValueError, match='insufficient document boundaries'):
        _packed_loader(aligned, TrainConfig(eval_group_size=4, eval_align_packs=True))


@pytest.mark.parametrize('count,size,stage,error', [
    (381, 8, None, 'partial DP'),
    (382, 8, None, '7 micro-batches'),
    (32, 5, 4, '5 micro-batches'),
    (32, 2, 4, '2 micro-batches'),
    (28, 8, 4, None),
])
def test_packed_eval_checks_dp_and_vpp_before_forward(count, size, stage, error):
    from swift.dev.dataset.packing import PackingDataset

    packs = PackingDataset.__new__(PackingDataset)
    packs.packed_idx = [[i] for i in range(count)]
    train = TrainConfig(eval_group_size=size, gradient_accumulation_steps=8, microbatch_group_size_per_vp_stage=stage)
    if error:
        with pytest.raises(ValueError, match=error):
            _packed_loader(packs, train, vpp=2)
    else:
        assert len(_packed_loader(packs, train, vpp=2)) == 14


@pytest.mark.parametrize('options,reason', [
    (dict(eval_group_size=0), 'positive integer'),
    (dict(eval_align_packs=True), 'positive integer'),
    (dict(eval_group_size=8, per_device_eval_batch_size=2), 'per_device_eval_batch_size'),
    (dict(eval_group_size=8, eval_align_packs=True, eval_iters=191), 'eval_iters=-1'),
])
def test_packed_eval_rejects_invalid_options(options, reason):
    with pytest.raises(ValueError, match=reason):
        _packed_loader(None, TrainConfig(**options))
