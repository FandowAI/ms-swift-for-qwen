# 精度感知优化器的 checkpoint 内存

训练能装入显存，不代表优化器 checkpoint 序列化也能装入显存。TE FusedAdam
会把 BF16 动量导出为 FP32；在 GPU 上一次性保留这些副本可能导致首次保存 OOM。

对于原生 `dp_reshardable` 保存，Swift 将支持的精度感知 TE FusedAdam 状态
先搬到 CPU，再把 BF16 动量转换为 FP32。优化器公共元信息的获取也会避开
随后被丢弃的 TE 全量状态转换。FP32 状态和 int16 master-weight remainder
保持原生 checkpoint dtype；分片键、形状、偏移和优化器步数仍由 Megatron
原生导出器生成。

适配范围限定为普通 Tensor、BF16/FP32 状态配置。带缩放的 FP16/FP8 状态、
DTensor、其他优化器类型、其他 checkpoint 格式和加载模板构建保持原有行为。
实现仅在导出作用域内适配相关优化器实例的方法，异常时也会恢复；不会修改
训练中的优化器张量或已安装的 TE/Megatron 源文件。

CPU 暂存以主机内存和传输/转换时间换取更低的 GPU 峰值。需要在训练本身的
主机内存之外，为所有本机 rank 的导出状态预留内存。同步保存期间训练等待
保存完成，因此保存慢不会混入不同 step 的状态。部分写入的目录不代表完整
checkpoint；恢复前须确认保存成功，并保留所有节点的本地分片。

回归测试位于 `tests/megatron/test_checkpoint_cpu_state.py`，使用 CPU 张量
回放原生 TE/Megatron 导出：检查先暂存再转换、原生分片元数据和数值一致、
组合优化器、异常恢复，并通过 TE 原生 setter 恢复动量及 remainder。
这些测试不能替代真实分布式保存/恢复验证。
