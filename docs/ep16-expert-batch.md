# EP16 同专家 token 并包直发实验

单机 16 卡，源卡直接跨四卡组写最终目标卡；没有镜像或机内转发。开关默认关闭。CPU 模拟能确认发包次数下降，**尚不能确认完整 Dispatch 性能提升**，也不能确认比 Group4 快。

| 配置 | 环境变量 | 用途 |
|---|---|---|
| 原逐包直发 | `DEEPEP_LL_BACKEND=mte DEEPEP_EP16_DIRECT=clos DEEPEP_EP16_EXPERT_BATCH=0` | 完整新旧路径对照，保留旧转置条带布局 |
| A | 同上，`DEEPEP_EP16_EXPERT_BATCH=1` | 专家连续布局和新调度，每次写 1 行 |
| B | 同上，`DEEPEP_EP16_EXPERT_BATCH=8` | 同样布局、调度、组包，每次最多写 8 行 |
| Group4 参照 | `DEEPEP_LL_BACKEND=rdma DEEPEP_EP16_DIRECT=off DEEPEP_EP16_EXPERT_BATCH=0` | 原 Group4；不能与普通 LL 混为同一基线 |

也允许 batch=2/4，以及组内 `mesh-clos` 映射；本文模拟固定 clos，以隔离并包。新布局按整个 source/local-expert 区域做 1:4 rail 划分，两个 rail 在跨组都请求 multi-port。同一专家的 q 连续；每个 rail 的两代 bank 独立，内存总槽位数仍为 `2*E*M`。

发送核对完整路由建立专家计数、前缀与稳定排序表，保留原始 `token*K+k`；q 与原逐 token 扫描一致。复用普通 LL 的计数发布与接收前缀协议。专家被切成最多 8 行的任务，按 task%sendCores 分配，热点专家也可跨核。每行保持原来的 header、512B 块内标志和 Compact 标记；尾包只写实际行。A、B 的任务所属核、组包操作与目标地址完全一致，仅 MTE3 写宽不同。接收与 Combine 继续使用原始逻辑身份；旧路径不受影响。

发送 UB 增加 `E+1` 个 prefix 和 E 个 cursor；排序表复用 qdst。组包复用已有 wire lanes，实际宽度限制在 `min(batch,kSenderLanes)`，保留静态 UB 容量断言。任务开始前等待上一任务全部 MTE3 lane 退役；输入复用保留 V→S/MTE2 依赖，组包完成后 V→MTE3 再发布。各行仍由原接收逻辑逐行等待、消费、清标志。本实验不把缓存策略当作完成保证。

## 模拟结果（2026-12-14）

FP8/H3584/E384/K8，28 个发送核，单行 4096 B；测试工程 `moe-comm-bench.routing.make_expert_ids` 的随机/轮转路由，另加 DeepEP 热点/均衡路由。实际布局 C++ 头文件参与回放，逐 `(source, token, k, expert)` 校验完整交付，并核对 A/B 的 q、所属核、物理地址完全相同。

| 路由 | B/M | A 总写次数 | B 总写次数 | 减少 | A/B 纯网络模拟 µs |
|---|---:|---:|---:|---:|---:|
| 随机 | 32/32 | 4096 | 2993 | 26.9% | 5.57 / 5.57 |
| 随机 | 64/64 | 8192 | 4558 | 44.4% | 10.36 / 10.36 |
| 随机 | 128/128 | 16384 | 5728 | 65.0% | 20.13 / 20.13 |
| 热点 | 64/64 | 8192 | 1378 | 83.2% | 78.27 / 78.27 |
| 轮转 | 32/32 | 4096 | 4096 | 0% | 4.71 / 4.71 |

并包不压缩 payload，也不去掉每行标志，跨卡字节数不变。纯网络模型中 16 个场景 A/B 相等（浮点误差范围），不能仅凭少发包就给出加速结论。

收益来自尚未实测的发送固定开销。随机 B64：每卡最大写数 512→296，每核最大 31→11。若每次写有**假设的** 10 ns 固定成本且与网络串行，B 另增加 0.5 µs 准备成本：按每卡串行提交模型快 10.8%，按发送核独立提交模型反而慢 2.8%；若固定开销完全与网络重叠，慢 4.8%。这些只是敏感性情景，10 ns 与 0.5 µs 都不是测量值。额外 0.5 µs 成本的串行情景盈亏点为每卡 2.31 ns/写，或每核 25 ns/写。

Group4 仍保留同 token 的目标卡去重。随机 B64 跨卡流量：Group4 27.886 MB，新直发 31.465 MB；热点 B64：8.828 MB 对 31.482 MB。同专家不同 token 并包不能消除这个字节差异。Group4 的组内实际映射未确认，因此同时给出 mesh/clos 两种网络情景，不能据此宣称其板测时延。

随机 B64/M64 仅算跨四卡组：普通 LL 2,787 次 / 11.416 MB；Group4 5,002 次 / 19.208 MB；逐行直发 6,121 次 / 25.072 MB；并包直发 3,416 次 / 25.072 MB。普通 LL 同 token 的远端组复用与 Group4 同 token 的目标卡去重是两种不同策略。“次”指模型中的发送操作，不是网线上拆分后的物理包数。

## 重现和验证

```bash
python experiments/ep16_expert_batch/simulate.py --bench /path/to/moe-comm-bench \
  --matrix /path/to/p2p_comparison.csv --output /path/to/new-results
python -m pytest -q tests/ubx/test_ep16_expert_batch.py \
  tests/ubx/test_ep16_expert_batch_model.py tests/ubx/test_ep16_direct_stripe.py
```

输出含 32 条 A/B、2240 条成本敏感性、80 条普通 LL/旧直发/Group4 参照、route JSON、压缩逐包事件和来源 SHA-256。链路参数来自 32MiB/200 轮单向 URMA P2P 矩阵：Mesh 50.411 GB/s，Clos 201.628 GB/s；小包 MTE 适用性是假设。模型是共享每卡 Clos TX/RX、独立组内 Mesh 的非阻塞流体 FIFO；不含实际 count/sort、HBM、gather/pack、核调度、轮询、同步与 Combine。成本模型另列“每卡/每核串行”及“与网络完全重叠”两端情景。

已通过 CPU 地址/身份/尾包/双 bank 检查（ASan+UBSan），及从生产源码提取的静态 UB map 编译：FP8/BF16，M32/64/128，56 AIV，192 KiB UB 均可容纳 8 个发送 lane。**未做 Bisheng/NPU 构建、板上数值精度或时延测试**。

板上安装此 wheel、确认 16 卡空闲，配置 `MASTER_ADDR`、`MASTER_PORT`、`DEEPEP_SHMEM_ENDPOINT` 后执行：

```bash
bash scripts/run_ep16_expert_batch_ab.sh /path/to/new-board-results
```

脚本对原直发/A/B/Group4 都先做 Dispatch+加权 Combine 精度门禁、四轮不同路由覆盖两代复用，再测 Dispatch；按正反次序跑两遍。汇总强制检查同形状、同路由哈希、同版本、同模式。只有 B 对原直发也获益且所有 case 精度通过、不退化，才可考虑替换默认路径。
