# Precision-aware optimizer checkpoint memory

Training can fit in GPU memory while optimizer checkpoint serialization does not.
TE FusedAdam exports BF16 moments as FP32. Materializing all those copies on GPU
can exhaust memory at the first save.

For native `dp_reshardable` saves, Swift stages supported precision-aware TE
FusedAdam state tensors on CPU before widening BF16 moments to FP32. The common
optimizer metadata is obtained without TE's otherwise discarded full state
conversion. FP32 state and int16 master-weight remainders keep their native
checkpoint dtypes; shard keys, shapes, offsets and optimizer step metadata remain
under Megatron's native exporter.

The adapter is limited to plain tensors with BF16/FP32 state configuration.
Scaled FP16/FP8 states, DTensor, other optimizer classes, other checkpoint formats
and load-template construction retain their existing behavior. The implementation
adapts only the optimizer instances involved in the export, restores their methods
even on failure, and does not alter live optimizer tensors or installed TE/Megatron
source files.

CPU staging trades host memory and transfer/conversion time for lower GPU peak
memory. Budget host RAM for all ranks' exported states in addition to the running
model's host allocations. For synchronous saving, training waits for the save to
finish; a slow save does not mix optimizer steps. A partially written directory
is not a completed checkpoint. Retain all node-local shards and require successful
save completion before using a checkpoint for resume.

Regression coverage is in `tests/megatron/test_checkpoint_cpu_state.py`. It replays
native TE/Megatron export on CPU, checks that staging precedes conversion, compares
native shard metadata and values, checks chained optimizers and exception cleanup,
and restores moment/remainder values through TE's native setter. These tests do
not replace a real distributed save/resume validation.
