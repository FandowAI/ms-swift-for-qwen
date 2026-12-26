# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
from types import SimpleNamespace

from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, ModelConfig, RewardConfig, RLConfig,
                              TemplateConfig, TrainConfig, TunerConfig)
from swift.dev.recipe.configs import RecipeConfigs


def _configs(**over):
    base = dict(
        model=ModelConfig(model='unused'),
        template=TemplateConfig(),
        dataset=DatasetConfig(),
        train=TrainConfig(),
        distributed=DistributedConfig(),
        tuner=TunerConfig())
    base.update(over)
    return RecipeConfigs(**base)


def test_15f5_policy_group_requests_one_group_per_model_channel():
    from swift.dev.recipe.policy.assembly import policy_group_requests
    requests = policy_group_requests(
        _configs(rl=RLConfig(rl_type='grpo', num_generations=4), reward=RewardConfig(orm=['a'], prm=['p0', 'p1'])))
    names = [name for name, _ in requests]
    assert 'reward_0' in names and 'prm_0' in names and 'prm_1' in names
    assert 'prm_2' not in names and 'reward_1' not in names


def test_15f5_plugin_prm_gets_no_device_group():
    from swift.dev.recipe.policy.assembly import policy_group_requests
    from swift.dev.reward.rules import REWARD
    from swift.dev.utils.plugin import PluginRegistry

    # the report's 'plugin:x' slot = a RULE channel; use a real registered rule name
    rule = sorted(PluginRegistry.kind(REWARD).entries)[0]
    requests = policy_group_requests(
        _configs(rl=RLConfig(rl_type='grpo', num_generations=4), reward=RewardConfig(orm=['a'], prm=['p0', rule])))
    names = [name for name, _ in requests]
    assert names.count('prm_0') == 1 and 'prm_1' not in names


@pytest.mark.parametrize('task,expected', [('embedding', False), ('decision', False), ('causal_lm', True)])
def test_20d2_supervised_micro_kwargs_follows_the_task_registry(task, expected):
    from swift.dev.recipe.sft.run_sft import _supervised_micro_kwargs
    kwargs = _supervised_micro_kwargs(task)([], micro_batch_size=2)
    assert kwargs['task'] == task and kwargs['gradient_accumulation_steps'] == 1
    if expected:
        assert kwargs['micro_batch_size'] == 2
    else:
        assert 'micro_batch_size' not in kwargs


def test_r3_whole_batch_eval_tasks_is_the_registry_union():
    from twinkle.processor.tasks import TASKS

    from swift.dev.recipe.supervised import _WHOLE_BATCH_EVAL_TASKS
    non_micro = {task for task, spec in TASKS.items() if not spec.micro_batchable}
    assert _WHOLE_BATCH_EVAL_TASKS == non_micro | {'reranker', 'generative_reranker'}


def test_r3_embedding_evaluation_runs_whole_batch():
    from swift.dev.recipe.supervised import _Evaluation
    evaluation = _Evaluation(
        model=None,
        eval_dataloader=None,
        forward_task='embedding',
        state=None,
        train_config=TrainConfig(per_device_eval_batch_size=4),
        generative=None,
        micro_step_fn=None,
        output_dir='out',
        manual_gc=False,
        manual_gc_eval=False,
        greater_is_better=True)
    assert evaluation.micro_batch_size is None
    # contrast: a micro_batchable task keeps the configured eval batch size
    causal = _Evaluation(
        model=None,
        eval_dataloader=None,
        forward_task='causal_lm',
        state=None,
        train_config=TrainConfig(per_device_eval_batch_size=4),
        generative=None,
        micro_step_fn=None,
        output_dir='out',
        manual_gc=False,
        manual_gc_eval=False,
        greater_is_better=True)
    assert causal.micro_batch_size == 4


def test_r17_final_eval_follows_eval_strategy():
    """``--eval_strategy no`` means no evaluation at all: a val dataset only makes the run
    eval-CAPABLE, so the final pass must not run."""
    from swift.dev.recipe.supervised import _Evaluation

    def build(strategy):
        evaluation = _Evaluation(
            model=None,
            eval_dataloader=[1],
            forward_task='causal_lm',
            state=None,
            train_config=TrainConfig(eval_strategy=strategy),
            generative=None,
            micro_step_fn=None,
            output_dir='out',
            manual_gc=False,
            manual_gc_eval=False,
            greater_is_better=True)
        evaluation.state = SimpleNamespace(global_step=1)
        calls = []
        evaluation.evaluate = lambda: calls.append(1)
        return evaluation, calls

    silent, calls = build('no')
    silent.final_eval()
    assert calls == [] and not silent.eval_capable()
    for strategy in ('steps', None):
        active, calls = build(strategy)
        active.final_eval()
        assert calls == [1], strategy


def test_batch_identity_only_projects_inputs_when_enabled(tmp_path, monkeypatch):
    import json

    from swift.dev.recipe.supervised import SupervisedEvalCallback, _probe_batch_identity

    seen = []

    class Probe(SupervisedEvalCallback):

        def identity_samples(self, samples):
            seen.append(len(samples))
            return [dict(labels=s['labels']) for s in samples]

    hook = Probe()
    inputs = [dict(labels=[4, 5], local_plan=(8, 4))]
    monkeypatch.delenv('SWIFT_BATCH_IDENTITY_PROBE', raising=False)
    _probe_batch_identity(0, inputs, hook)
    assert not seen
    monkeypatch.setenv('RANK', '0')
    monkeypatch.setenv('SWIFT_BATCH_IDENTITY_PROBE', str(tmp_path / 'probe'))
    _probe_batch_identity(0, inputs, hook)
    _probe_batch_identity(0, [dict(labels=[4, 5])])
    projected, control = (json.loads(line) for line in (tmp_path / 'probe.rank0.jsonl').read_text().splitlines())
    assert projected == control and seen == [1] and inputs[0]['local_plan'] == (8, 4)


def test_observation_uses_cached_split_without_spending_patience(tmp_path):
    import twinkle
    from datasets import Dataset
    from twinkle.processor import is_precollated, make_precollated_batch

    from swift.dev.callback.builtins import EarlyStopCallback
    from swift.dev.callback.handler import CallbackHandler
    from swift.dev.recipe.sft.run_sft import _supervised_micro_kwargs
    from swift.dev.recipe.supervised import SupervisedEvalCallback, _Evaluation

    twinkle.initialize(mode='local')
    path = str(tmp_path / 'observations')
    Dataset.from_dict({
        'input_ids': [[i, 2, 3] for i in range(1, 6)],
        'labels': [[2, 3, -100]] * 5,
        'lengths': [3] * 5
    }).save_to_disk(path)
    calls, seen, records, saves = [], [], [], []

    class Hook(SupervisedEvalCallback):

        def observation_dataset(self):
            return [path], 3

        def should_observe(self, step):
            return True

        def on_observation(self, metrics):
            seen.append(metrics)

    def forward(inputs, **kwargs):
        assert is_precollated(inputs)
        calls.append([b['input_ids'][0][0].item() if 'input_ids' in b else 0 for b in inputs])

    template = SimpleNamespace(
        task_type='causal_lm',
        max_length=3,
        tokenizer=None,
        multimodal_graph_adapter=None,
        model_meta=SimpleNamespace(is_multimodal=False),
        prepare_row=lambda row: None,
        pop_media=lambda row: {},
        collate_media=lambda media: {})
    train = TrainConfig(
        eval_group_size=2,
        eval_align_packs=True,
        eval_iters=-1,
        early_stop_interval=1,
        metric_for_best_model='eval_loss')
    configs = _configs(
        dataset=DatasetConfig(
            dataset=['unused'],
            cached_val_dataset=['unused'],
            packing=True,
            packing_strategy='sequential',
            dataloader_num_workers=0,
            dataloader_pin_memory=False),
        train=train,
        template=TemplateConfig(padding_free=True),
        distributed=DistributedConfig(backend='megatron', mode='local'))
    hook = Hook()
    stop = EarlyStopCallback(train)
    handler = CallbackHandler([hook, stop])
    state = SimpleNamespace(
        handler=handler,
        best_metric=None,
        global_step=1,
        max_steps=4,
        reached_max=lambda: state.global_step >= 4,
        should_stop=lambda: handler.control.should_training_stop,
        tracker=SimpleNamespace(log=lambda metrics, *a, **kw: records.append(metrics)),
        publish_state=lambda **kwargs: None,
        display=SimpleNamespace(evaluate=lambda *a: None))
    model = SimpleNamespace(
        forward_only=forward,
        calculate_loss=lambda **kwargs: None,
        calculate_metric=lambda **kwargs: {'loss': 9. if state.global_step == 2 else 1.})
    full = [[make_precollated_batch({'full': True}, 1)] for _ in range(4)]
    ev = _Evaluation(
        model,
        full,
        'causal_lm',
        state,
        train,
        None,
        _supervised_micro_kwargs('causal_lm'),
        str(tmp_path),
        manual_gc=False,
        manual_gc_eval=False,
        greater_is_better=False,
        save=saves.append,
        save_on_best=True,
        packed_eval=True,
        eval_callback=hook)
    ev.prepare_observation(configs, template)
    ev.evaluate()
    ev.evaluate()  # A callback can request the periodic evaluation again at the same step.
    ev.observe()
    state.global_step = 2
    ev.observe()
    assert calls == [[0, 0], [0, 0], [1, 2], [3]]
    assert seen == [{'step': 2, 'eval_loss': 9.}] and records[-1]['observation_eval_loss'] == 9.
    assert not state.should_stop() and ev.best_step == 1 and len(ev.history) == 1
    assert configs.dataset.cached_val_dataset == ['unused'] and train.eval_iters == -1 and train.eval_align_packs
    state.global_step = 3
    handler.control.should_training_stop = True
    ev.observe()
    handler.control.should_training_stop = False
    state.global_step = 4
    ev.observe()
    ev.final_eval()
    ev.final_eval()
    assert calls[4:] == [[0, 0], [0, 0]]
    assert state.should_stop() and saves == ['checkpoint-1']
    assert [m['step'] for m in ev.history] == [1, 4]


def test_observation_rejects_an_unplanned_megatron_group(tmp_path):
    from swift.dev.config import MegatronConfig
    from swift.dev.recipe.offline import build_observation_dataloader

    configs = _configs(
        dataset=DatasetConfig(packing=True),
        distributed=DistributedConfig(backend='megatron', mode='local', parallel_spec='pp2vpp2'),
        megatron=MegatronConfig(megatron_extra_kwargs={'microbatch_group_size_per_vp_stage': 4}))
    with pytest.raises(ValueError, match='set microbatch_group_size_per_vp_stage on TrainConfig'):
        build_observation_dataloader(configs, SimpleNamespace(task_type='causal_lm'), [str(tmp_path)], 2, 8)


@pytest.mark.parametrize('paths,limit', [([], -1), ('path', -1), (['path'], 0), (['path'], -2), (['path'], True)])
def test_observation_rejects_invalid_sources_and_limits(paths, limit):
    from swift.dev.recipe.offline import build_observation_dataloader

    with pytest.raises(ValueError, match='Observation'):
        build_observation_dataloader(_configs(), None, paths, limit, 2)


def test_r18_unnamed_actor_param_dtype_stores_a_lora_base_in_the_compute_dtype():
    """The strategy upcasts only params requiring grad, so a frozen LoRA base stores in the compute
    dtype (None); full-parameter keeps float32 and a named --actor_param_dtype wins."""
    from swift.dev.config import TunerConfig
    from swift.dev.recipe.preparation import actor_storage_dtype

    unnamed, named = RLConfig(), RLConfig(actor_param_dtype='float32')
    assert actor_storage_dtype('float32', TunerConfig(tuner='lora'), unnamed) is None
    assert actor_storage_dtype('float32', TunerConfig(tuner='lora'), named) == 'float32'
    assert actor_storage_dtype('float32', None, unnamed) == 'float32'
    assert actor_storage_dtype('float32', TunerConfig(tuner='full'), unnamed) == 'float32'
    assert actor_storage_dtype('bfloat16', TunerConfig(tuner='lora'), unnamed) == 'bfloat16'
    assert actor_storage_dtype('float32', TunerConfig(tuner='lora'), None) == 'float32'


def test_r16_sentence_transformer_rejects_non_default_micro_options():
    from swift.dev.model.sentence_transformer_model import SentenceTransformerModel
    with pytest.raises(ValueError, match='cannot micro-batch'):
        SentenceTransformerModel._reject_micro_batching({'micro_batch_size': 2})
    # defaults pass: the recipe forwards its options verbatim, defaults included
    SentenceTransformerModel._reject_micro_batching({
        'micro_batch_size': None,
        'dynamic_batching': False,
        'micro_batch_order': 'none'
    })


def test_15d3_raising_on_train_end_does_not_fail_a_completed_run(tmp_path):
    from swift.dev.recipe.sft.run_sft import _supervised_micro_kwargs
    from swift.dev.recipe.supervised import run_supervised

    class Model:

        def __init__(self):
            self.device_mesh = SimpleNamespace(data_world_size=1)
            self.calls, self.steps, self.saved = [], 0, []

        def forward_backward(self, **kwargs):
            self.calls.append(kwargs)

        def clip_grad_and_step(self, **kwargs):
            self.steps += 1

        def calculate_metric(self, **kwargs):
            return {'loss': 0.0}

        def save(self, name, **kwargs):
            self.saved.append(name)

    model = Model()
    rows = [{'input_ids': [i], 'labels': [i]} for i in range(4)]
    cluster = SimpleNamespace(
        model=model,
        dataloader=[rows[:2], rows[2:]],
        total_opt_steps=2,
        eval_dataloader=None,
        template=None,
        processor=None,
        forward_task=None)
    fired = []

    def wire(handler):

        def raising():
            fired.append(True)
            raise RuntimeError('temperature fit diverged')

        handler.on_train_end = raising

    history = run_supervised(
        cluster,
        _configs(
            train=TrainConfig(per_device_train_batch_size=2, gradient_accumulation_steps=1, max_steps=2),
            checkpoint=CheckpointConfig(save_steps=1000)),
        micro_step_fn=_supervised_micro_kwargs('causal_lm'),
        output_dir=str(tmp_path),
        _save_final=False,
        wire_callbacks=wire)
    assert fired == [True]  # the callback really ran and really raised
    assert model.steps == len(history) == 2  # the run still counts as completed


def test_15f5_ppo_critic_plans_its_own_device_group():
    """The critic is a second trainable model: it never shares the policy's DeviceGroup; algorithms
    without a critic must not plan the group."""
    from swift.dev.recipe.policy.assembly import policy_group_requests

    ppo = policy_group_requests(_configs(rl=RLConfig(rl_type='ppo', num_generations=4), reward=RewardConfig(orm=['a'])))
    assert ('critic', None) in ppo
    grpo = policy_group_requests(
        _configs(rl=RLConfig(rl_type='grpo', num_generations=4), reward=RewardConfig(orm=['a'])))
    assert 'critic' not in [name for name, _ in grpo]


def test_ppo_reference_follows_kl_coef_not_the_critic():
    """A critic does not force a reference model: only a non-zero KL coefficient does."""
    from swift.dev.recipe.policy.assembly import policy_group_requests

    with_ref = policy_group_requests(
        _configs(tuner=None, rl=RLConfig(rl_type='ppo', num_generations=4), reward=RewardConfig(orm=['a'])))
    without_ref = policy_group_requests(
        _configs(
            tuner=None, rl=RLConfig(rl_type='ppo', num_generations=4, kl_coef=0.0), reward=RewardConfig(orm=['a'])))
    assert 'ref' in [name for name, _ in with_ref]
    assert 'critic' in [name for name, _ in without_ref]
    assert 'ref' not in [name for name, _ in without_ref]
