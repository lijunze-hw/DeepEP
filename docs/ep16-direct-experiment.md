# UBX EP16：逐专家直发的对照实验

问题是：同一个 token 的每个专家都由源卡直接投递，组内同时利用 Mesh 和 Clos、组间使用 Clos，能否缩短整个 Dispatch？这里提供候选实现和板上检验方法，尚无板上性能结论。

| 实验组 | `DEEPEP_LL_BACKEND` | `DEEPEP_EP16_DIRECT` | token 数据 |
| --- | --- | --- | --- |
| 普通 LL 基线 | mte | off（默认） | 保持原来的容量去重策略 |
| Group4 基线 | rdma | off | 保持原来的 EP16 实现 |
| 全多端口直发 | mte | clos | 每条有效专家路由写一个完整包；所有非本卡地址请求 UB multi-port |
| 组内分流直发 | mte | mesh-clos | 相同内核、地址布局和发包数；同组第 0 路请求 UB one-port，其余非本卡地址请求 multi-port |

两种直发模式要求单机 EP16、物理设备 0..15 与 rank 顺序一致、原普通 LL 支持的 BF16 或预量化 FP8 输入、同一 Buffer 固定 M/H/E/K/类型；实际 B 可变（1 ≤ B ≤ M ≤ 256）。实验只接受普通 LL 支持的 TopK 专家输入（同一 token 的专家不重复），同 rank 不同专家仍各收一包。它不实现 Group4 的融合 Smooth INT8。构造前在全部 rank 设置环境变量。映射、硬件特性或输入不支持会报错；不静默退回 Group4 或 HT。

每个目标 rank 另外申请两块 HBM 存放数据包及原有的就绪标志，两代缓冲总计约 `2 × E × M × tokenStride` 字节/卡（两块分别按 VMM 分配粒度向上取整）。例如 E384/M64/4 KiB 包约 192 MiB/卡；不含原有的 8 GiB SHMEM。发送和接收用相同的可逆槽位公式定位；按包分流，不把同一包复制到两条链路。组内地址槽按 1:4 条带划分，实际字节占比随路由而变；跨组两块内存的导入地址都请求 multi-port，本卡写本地地址。计数、同步和 Combine 沿用普通 LL；句柄标记直发，避免 M>32 时 Combine 误读转发元数据。

这里的物理策略通过 CANN `aclrtMemMapSetLink` 在映射前指定。one-port / multi-port 是运行时的请求；应结合实际 UBX 拓扑和端口计数确认对应 Mesh / Clos，不能把返回成功或两次独立 P2P 的带宽之和当作双路并发的证据。

**板上运行。** 从此提交按[构建指南](build.md)安装 wheel，确认 16 张卡全空闲、驱动与 CANN 均支持相应 UB 链路类型。设置一个可访问的本机 `MASTER_ADDR`、空闲的 `MASTER_PORT` 和独立的 `DEEPEP_SHMEM_ENDPOINT=tcp://<ip>:<port>`，然后在仓库根目录执行：

```bash
bash scripts/run_ep16_direct_ab.sh ./ep16-results-new
```

脚本使用同一 wheel、FP8/H3584/E384/K8、B32/M32、B32/M64、B64/M64；同时覆盖 moe-comm-bench 的 CPU rand/topk（seed 0）与热点路由。每组先验证完整专家输出、scale、行身份及加权 Combine；通过后才记录 Dispatch-only 的 NPU profiler 样本。四次不同路由覆盖两代缓冲复用。结果保留在各 case 的 `result.json` 和逐 rank 的 `samples.json`。比对时核对 `comparison.route_sha256`、形状和精度，再看 `dispatch.iteration_max_rank_p50_us` 与 `iteration_max_rank_p95_us`（逐轮先取 16 rank 最大 kernel 时长）。固定路由重复运行，交换配置的运行顺序以排除温度和队列干扰。

先对比两种直发，隔离组内条带的作用；再和 LL、Group4 比完整内核。单独只打同组、只打跨组流量时分别记录 Mesh / Clos 端口流量增量。跑全机混合流量时，单看 Clos 有流量无法证明同组包用了 Clos。任何精度失败或某个 case 明显退化，都不能据此替换默认路径。
