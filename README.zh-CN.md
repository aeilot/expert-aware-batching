# expert-aware-batching

[English](README.md) | 简体中文

**在 SGLang Paged Experts 里，更聪明的 decode 批处理能省下多少 expert 拷贝？很少。缓存的替换策略更重要。**

[SGLang Paged Experts](https://docs.sglang.io/docs/advanced_features/paged_experts) 在 GPU 上只给每个 MoE 层保留 K 个 expert，其余的放在主机内存里，需要时再拷贝过来。多个并发的 decode 请求放进同一个 batch 时，它们用到的 expert 会叠加，K 个 slot 来回换出换入，主机到显存（H2D）的拷贝就会拖慢 decode。[sglang#55997](https://github.com/sgl-project/sglang/issues/55997) 提议把使用相似 expert 的请求放进同一个 batch。

这个仓库是该 RFC 的 **M0：离线 trace 回放**。在改动 SGLang 的调度器之前，它用真实的路由 trace 和忠实于 Paged Experts 的缓存模型，测算不同批处理策略能省下多少 expert 拷贝。之后又对缓存的替换策略问了同样的问题。

## 结论

下面的数字统计的都是每个输出 token 的 expert 换入次数（H2D 拷贝），对比的是 SGLang 现在的 LRU。数据是 [ExpertCacheBenchmark](https://github.com/pachi-33/ExpertCacheBenchmark) 提供的 DeepSeek-V4-Flash 路由 trace。K/E 是每层 256 个 expert 中留在 GPU 上的比例。

1. **批处理对缓存的代价很大。** 4 个并发请求时，每 token 换入比单个请求多 40–88%；16 个时多 53–161%（K/E 10–50%）。[→](#详细结果)
2. **即使能看到未来，expert 感知的批处理也追不回多少。**
   - 一个能看到所有请求未来路由的调度 Oracle，如果只在接下来几个等待请求里挑，只能省 3–12%。
   - 如果可以从全部等待请求里任意挑，最多省 23–28%。但这时有些请求会被 75–90 个后来的请求插队。
   - 请求随时间陆续到达、系统没有满负荷时，最多只省 4%。
   - 把正在跑的 batch 拆开轮流跑（sub-batching），最好也只省 4–14%，而且每个请求的单 token 时间翻倍。
3. **原因：局部性在请求内部。** 一个请求会复用自己最近用过的 expert 的一半左右，而别的请求只覆盖其中的 24%。按任务类型分组，并不能缩小这些请求用到的 expert 总数。[→](results/overlap-sample100.md)
4. **替换策略的空间大得多。** 在相同约束下（每层 K 个 slot、不允许 bypass），并发不超过 8 个时，知道未来的 Belady 替换在 K/E 25–50% 下能省 36–59%；最好的批处理 Oracle 只省 14–28%。[→](results/cache-belady-sample100.md)
5. **已发表的方法在这里都不起作用。** Diff-MoE（SC '25）用论文参数时比 LRU 差很多，重新调参后也只是追平 LRU。钉住热门 expert 在每个 K 上都有负作用。[→](results/policies-sample100.md)，[→](results/diffmoe-tuning-b1-sample100.md)
6. **一个小而安全的改动确实有效：半衰期 16 步的衰减 LFU。** 每个 slot 只存一个优先级，可以直接放进现有的 `paged_experts_decide` kernel，用它已有的步数计数器就行。留出验证用了 3900 个请求，全部一起跑一次，再按任务类型（math、chat、agent、coding）分别跑，覆盖 K/E 10/25/50% 和 batch 1/4/16，一共 45 个组合。它**在任何组合下都不比 LRU 差**，**平均省 5.0%**（各任务 5.2–6.4%），在 K/E 50%、batch 16 时最多省 16%。[→](results/full4k.md)

**需要避免的。** 半衰期 64 步以上或不衰减的 LFU，会让旧的 expert 一直占着位置。K 大时它们比 LRU 差很多，在小样本上最多差 163%。"第二次 miss 才准入"和冷插入也不安全。[→](results/candidates-sample100.md)

**还没解决的。**
- Belady 平均省约 37%，所以衰减 LFU 只追回了大约 1/7 的差距。
- 剩下最大的空间是 bypass（让一个 expert 只用一步、不占 slot），集中在 batch 大、K 小的时候：batch 16、K/E 10–25% 时，允许 bypass 的 Belady 能省 12–33%。目前试过的可部署规则都抓不住这部分。[→](results/gap-breakdown-sample100.md)

**局限。** 只测了一个模型；只有 decode，而且每条回复截断在 512 个 token；调度是所有请求一开始就就绪的 FIFO（到达过程的测试用的是合成到达）；统计的是换入次数，不是实测的吞吐或 TPOT。trace 只有一个来源，它从哪里来、缺了什么，见[数据](#数据)。

## 原理

一个 token 的路由只取决于它自己，和同一个 batch 里还有哪些请求无关。所以路由录一次，就可以离线重新组合成任意的 batch：

```
录好的路由 ──▶ 调度器 ──▶ Paged Experts 缓存模型 ──▶ 每 token 的 expert 拷贝
（每个请求、     （FIFO、expert 感知、   （每层 K 个 slot、        （次数和字节数）
 token、层）       Oracle……）              SGLang 的 LRU 规则）
```

整个回放在 CPU 上几分钟就能跑完，不需要 GPU，也不需要模型。它建立在 [ExpertCacheBenchmark](https://github.com/pachi-33/ExpertCacheBenchmark)（ECB）之上，ECB 是一个 trace 回放框架，这里作为锁定版本的依赖使用。本仓库以 ECB 插件的形式，补上了 Paged Experts 和批处理相关的部分。

## 概念说明

**每个输出 token 的换入次数。** 一次换入，就是把一个 expert 从主机内存拷进 GPU 的一个 slot。这个指标把一次回放中所有层的换入次数加起来，再除以生成的 token 总数。乘以一个 expert 的大小（MXFP4 格式 13.4 MB），就得到每个 token 的拷贝字节数。注意它是按 token 算的，不是按步：一步里有 16 个请求在 decode，就产出 16 个 token。

**固定并发和到达过程。**
- **固定并发：** 所有请求一开始就排好队，正好 N 个一起 decode。有一个生成完，队伍里的下一个就补上。
- **到达过程：** 请求随时间陆续到来，可以是一个一个来（Poisson），也可以四个一起来（成组到达，类似 agent 同时派出多个 subagent）。
  - **负载**指不设上限时平均会有多少个请求同时在跑。负载 16 表示平均每 32 步来一个请求，每个请求要跑 512 步。
  - 负载等于 batch 上限时，到达的随机扎堆仍然会让请求排队。

**Oracle。** 一个能从 trace 里读到每个请求未来路由、并据此做决定的调度器。真实的调度器不可能知道未来，所以 Oracle 能省多少，就是任何批处理策略能省的上限。

**admission 和 sub-batching。**
- **admission（准入）：** 固定数量的请求每一步都 decode。有一个生成完时，调度器决定让哪个等待请求补进来。它不会让请求变慢，因为被放进来的请求每一步都会 decode。
- **sub-batching（子批）：** 持有 KV 的请求比每步 decode 的多。每一步调度器选一半来跑，另一半等着，所以每个请求大约每 2 步才出一个 token。

**选择窗口。** admission 可以从等待队列最前面的多少个请求里挑。窗口为 1 就是 FIFO。窗口越大，能省的越多，排在前面的请求也越容易被插队。

**wave。** 如果一步需要的不同 expert 比 K 个 slot 能放的还多，Paged Experts 会把这一步分成若干个最多 K 个 expert 的 wave 来跑，后面的 wave 会把前面 wave 的 expert 换出去。当大部分步都要分多个 wave 时，几乎每个 expert 每一步都要重新拷一遍，slot 就在来回颠簸。

**替换策略。** 一个缺失的 expert 需要 slot、而 K 个 slot 都满了时，替换策略决定换出哪个已驻留的 expert。下面每个候选策略都只给每个 slot 存一个数，在这一步没用到的 slot 里换出这个数最小的那个。`paged_experts_decide` 现在用 LRU 时就是这么做的，所以 kernel 的改动很小。

- **LRU**（SGLang 现在的做法）：换出最久没被用过的 expert。它不看一个 expert 被用了多少次：一个用过一百次的 expert，只要恰好空闲了几步，就可能被一个只用一次的 expert 挤掉。
- **LFU：** 换出被用次数最少的 expert。计数只增不减，所以早期很热门的 expert，在请求不再用它之后仍然长期占着位置。
- **衰减 LFU：** 和 LFU 一样，但计数每过一个*半衰期*的步数就减半。被频繁、并且最近还在用的 expert 留下；以前热门、后来不用的慢慢淡出；只用一次的很快离开。半衰期太短会退化成 LRU，太长会退化成 LFU。这里 8–16 步最好。
  - 它不需要每一步给所有计数打折。每个 slot 存 log2(计数) + 步数 / 半衰期，比较这个值，和比较衰减后的计数得到的顺序完全一样。
- **SLRU（分段 LRU）：** 新 expert 先进入试用区。在试用区里被再次用到的，升级到保护区（这里占 80% 的 slot）。换出时优先从试用区里选。只用过一次的 expert 永远进不了保护区。
- **LIP（冷插入）：** 新 expert 以最低优先级进入，除非下次换出前它又被用到，否则它就是下一个被换出的。这样一次性的 expert 不会挤掉别人，但几步之后本来还会再用的 expert 也会被提前换出。
- **bypass 和"第二次 miss 才准入"：** 被 bypass 的 expert 拷进来用完这一步就丢掉，不占 slot，也不挤掉任何 expert，但字节照样要经过 PCIe。"第二次 miss 才准入"在一个 expert 第一次 miss 时做 bypass，只有在一定窗口内再次 miss 才放进 slot。如果这个 expert 不是一次性的，就多拷了一次。
- **Belady：** 换出下一次使用时间最远的 expert。它需要知道未来，所以只能作为上界。允许 bypass 时，如果一个 expert 的下次使用比所有已驻留 expert 都晚，它就不缓存这个 expert。

## 快速上手

需要 Python 3.11 或更高版本。

```bash
python -m venv .venv
.venv/bin/pip install -e . huggingface_hub

# ECB trace 的 100 个请求样本（14 MB）
.venv/bin/hf download pachi33/ExpertCacheBenchmark --repo-type dataset \
  --revision e57d183b4bf9f0b6bc083c7cf804843b4a7d60a0 \
  --include "router_results_sample100/**" --local-dir dataset

.venv/bin/python -m unittest discover -s tests       # 40 个测试
.venv/bin/python scripts/sweep_fifo.py closed        # FIFO 基线，并发 1/2/4/8/16
.venv/bin/python scripts/sweep_candidates.py         # 替换策略候选（快速回放，可断点续跑）
```

结果写在 `results/` 里。留出验证（`scripts/validate_full.py`）还需要完整数据集：用同样的 `hf download`，改成
`--include "cascade_balanced_4k/router_results_uint8/benchmark.json" --include "cascade_balanced_4k/router_results_uint8/routes/*"`
（约 0.5 GB）。

## 进度

| 步骤 | |
|---|---|
| Paged Experts 缓存模型，和 SGLang 的 GPU、host 两条决策路径一致 | ✅ |
| 请求到达：同时到达、Poisson、成组到达（subagent 扇出） | ✅ |
| 每次 expert 拷贝的字节数（DeepSeek-V4-Flash：MXFP4、INT8、FP8、BF16） | ✅ |
| FIFO 基线：混合请求的代价有多大？ | ✅ |
| 调度 Oracle：admission 和 sub-batching，包括看更远、时间片和枚举整组 | ✅ |
| 缓存侧上界：Paged Experts 约束下的 Belady 替换 | ✅ |
| 可部署的替换策略：K 个 slot 内的钉热门 expert 和 Diff-MoE，以及允许 bypass 的 Belady | ✅ |
| 快速回放（`src/eab/fastsim.py`，和 ECB 完全一致）和适合放进 kernel 的候选策略 | ✅ |
| Belady 差距的来源，按 batch 大小 | ✅ |
| 自适应衰减时钟；在完整 4K 数据上做留出验证，并按任务分开 | ✅ |
| 有到达过程的 admission：多种子、多种利用率，在完整数据上 | ✅ |
| 一条能拿到 Belady 大 batch 收益的 bypass 规则 | ⏳ |
| 在 SGLang Paged Experts 里实现衰减 LFU 原型（先 host 路径，再 `paged_experts_decide`） | ⏳ |
| 可部署的 expert 感知调度器 | 已放弃：Oracle 给出的上界太低（见结论第 2 条） |

## 详细结果

按工作的先后顺序排列，从批处理到替换策略。

下面是 100 个请求样本上的 FIFO 基线。完整表格：[closed](results/fifo-closed-sample100.md) 和 [open](results/fifo-open-sample100.md)。

**混合并发请求的代价很大。** 在固定并发下（所有请求一开始就就绪，FIFO），每个输出 token 的 expert 换入次数相对单个请求的增幅如下：

| K / E | 2 个请求 | 4 个请求 | 8 个请求 | 16 个请求 |
|---|---:|---:|---:|---:|
| 10%（K=26） | +21% | +40% | +62% | +53% |
| 25%（K=64） | +33% | +64% | +88% | +104% |
| 50%（K=128） | +37% | +88% | +133% | +161% |

在 K=25%、16 个请求时，每个输出 token 要拷贝 1.16 GiB 的 MXFP4 expert（单个请求时是 570 MiB）。K=10% 时，从 8 个请求增加到 16 个，代价反而略降：这时几乎每一步都要分多个 wave，大部分 expert 本来就要重新拷贝，请求越多，每次拷贝被分摊得越开。

**有可挑选的余地。** 用 Poisson 或成组到达、负载 16、最多 16 个请求同时 decode 时，35–49% 的 decode 步里就绪请求比能跑的多。批处理策略可以在这些步里选择跑哪些请求。

和单个请求之间的差距并不能全部追回：一次只跑一个请求会损失吞吐。

**能看到未来的 Oracle 也追不回多少。** 下面的 Oracle 能看到每个请求未来的路由，所以可部署的调度器只会更差。完整表格：[admission](results/oracle-admission-sample100.md)、[sub-batching](results/oracle-subbatch-sample100.md)、[更强的 sub-batching Oracle](results/oracle-strong-sample100.md)。

下表是相对 SGLang 现在的做法的每 token 换入变化。admission 和 FIFO admission 比较；sub-batching 和每步跑整个 pool 比较。

| K / E | admission Oracle（batch 4 / 8） | 最好的 sub-batching Oracle（8 选 4 / 16 选 8） |
|---|---:|---:|
| 10% | −3% / −3% | −14% / +3% |
| 25% | −6% / −6% | −9% / −9% |
| 50% | −10% / −11% | −4% / −6% |

- **admission** 没有延迟代价：每个被放进来的请求每一步都会 decode。Oracle 只是根据接下来 128 个 token，重新排列下一批 `batch` 个等待请求的顺序。
- **sub-batching** 每一步只 decode 半个 pool，所以每个请求约每 2 步才出一个 token，而不是每一步都出。最好的变体还会让一组请求连续跑 16 步，最长会让请求等待 33 步。按轮转跑更小的组，比整个 pool 一起跑更贵。枚举整组和贪心的效果一样。按未来 token 打分在 K=50% 时有帮助，在 K=10% 时没有。在 K=10–25% 时，时间片带来的收益大部分在不做 expert 感知时也能拿到（相同 hold 长度的轮转）。

**扩大 admission 的选择窗口有帮助，但有公平性代价。** 完整表格：[window](results/admission-window-sample100.md) 和 [open](results/admission-open-sample100.md)。在所有请求一开始就就绪的情况下，下表是 admission Oracle 往队列后面看得越远时，相对 FIFO 的变化：

| K / E | 窗口 = batch | 16 | 32 | 全部等待请求 |
|---|---:|---:|---:|---:|
| 10%（batch 4 / 8） | −3% / −4% | −6% / −6% | −8% / −8% | −10% / −11% |
| 25%（batch 4 / 8） | −5% / −6% | −9% / −9% | −12% / −12% | −14% / −16% |
| 50%（batch 4 / 8） | −9% / −12% | −15% / −18% | −22% / −22% | −23% / −28% |

只有在 K=50%、窗口 ≥32 时，Oracle 才达到 RFC 的 20–30% 目标。即便如此，它几乎每次放请求都在调换顺序，有些请求会被 75–90 个请求插队。

**有到达过程时，除非系统过载，admission 几乎省不了什么。** 这组实验回放随时间陆续到达的请求（Poisson，或每次 4 个成组到达），最多 16 个同时 decode。用的是完整数据集中留出的 3900 个请求（每 4 层取 1 层）和 3 个种子，跑在按步推进的快速回放上（`src/eab/fastsched.py`），它和 ECB 的结果完全一致。见 [open，完整数据](results/open-full3900.md)（`scripts/sweep_open.py`）。利用率 = 负载 ÷ 16：

| 利用率 | 有请求排队的步（Poisson / 成组） | Oracle 窗口 32 相对 FIFO | p95 排队时间 FIFO → Oracle（Poisson / 成组） |
|---|---:|---:|---:|
| 75% | 12% / 32% | −0.0% 到 −1.6% | 102 → 86 / 538 → 630 步 |
| 87.5% | 38% / 57% | −0.3% 到 −4.1% | 264 → 300 / 1010 → 1385 步 |
| 100% | 89–91% | −3.0% 到 −10.3% | 1236 → 2200 / 3627 → 4240 步 |

这里不同种子的结果相差约 1 个百分点以内。在没有满负荷时，即使知道未来，admission 也最多省 4%（Poisson 到达时只有 0.0–0.8%）。利用率 100% 时队列会随请求数量不断变长，所以这一行的结果取决于回放了多少个请求。

**之前单种子的结果噪声很大。** 最早的 open 实验只用了 100 个请求和一个种子，报告负载 16、最多 16 个同时 decode 时只省 0–1%。用 10 个种子重跑后（[open，样本](results/open-sample100-seeds.md)）：
- 有请求排队的步在不同种子之间从 4% 到 78% 不等。
- Oracle 平均省 0.4–3.8%（排队多的种子最多 12%），p95 排队时间约是 FIFO 的 1.5 倍。
- 最多 8 个同时 decode（过载）时结果很稳定：窗口 8 省 3–9%，窗口 32 省 6–17%，和最初报告的一致。

**为什么重新分组没什么可利用的。** 一个请求会复用自己最近用过的 expert 的一半左右，但另一个请求的窗口只覆盖其中的 24%（同类任务 31%，随机路由的期望是 16%）。按任务挑的 4 个请求和随机挑的 4 个请求，用到的 expert 一样多（分别是 4 个请求各自用量之和的 0.73 和 0.72）。重合的部分很可能主要是所有请求都会用的热门 expert，任何分组都利用不了（这是推断，没有直接测量）。见 [overlap](results/overlap-sample100.md)（`scripts/overlap.py`）。

**缓存侧的空间比调度大。** 在相同的 FIFO 调度和相同的 Paged Experts 约束下（每层 K 个 slot、分 wave、不允许 bypass），下表比较了知道未来的替换策略（Belady）和 LRU。和调度 Oracle 一样，Belady 能看到未来。见 [cache](results/cache-belady-sample100.md)。

| K / E | batch 1 | 4 | 8 | 16 | 最好的调度 Oracle（batch 4 / 8） |
|---|---:|---:|---:|---:|---:|
| 10% | −40% | −14% | −16% | −6% | −10% / −11% |
| 25% | −51% | −46% | −36% | −13% | −14% / −16% |
| 50% | −57% | −59% | −57% | −49% | −23% / −28% |

在 K=25–50% 时，更好地选择换出对象比最好的 admission Oracle 多省 2–3 倍，而且没有公平性代价。K=10% 时两者差不多；16 个请求时 slot 来回颠簸，两者都帮不上什么忙。可部署的策略只能拿到 Belady 差距的一部分；下一步要测的是按频率或按 router 预测的替换策略。

**可部署的替换策略还没缩小差距。** Diff-MoE（SC '25）是已发表方法里最接近 batch 推理场景的：它钉住热门 expert，按优先级分数给其余 expert 排序，并对冷门 expert 做 bypass。我们在同样每层 K 个 slot 的约束下，用论文参数跑了它：80 个请求做评估，另外 20 个留出请求用来统计热门 expert。见 [policies](results/policies-sample100.md)。

| K / E | batch | 钉热门 + LRU | Diff-MoE | Belady（无 bypass / 有 bypass） |
|---|---:|---:|---:|---:|
| 10% | 1 / 4 / 16 | +8% / +6% / −3% | +7% / −0% / −6% | −40% / −14% / −6% · −42% / −32% / −13% |
| 25% | 1 / 4 / 16 | +13% / +4% / +1% | +68% / +0% / −4% | −51% / −46% / −12% · −51% / −49% / −33% |
| 50% | 1 / 4 / 16 | +11% / +5% / +0% | +196% / +53% / −7% | −57% / −59% / −49% · −57% / −60% / −53% |

Diff-MoE 只在 batch 16 时有帮助，省 4–7%；batch 1 时比 LRU 差很多。两个可能的原因：

- 它的分数只让空闲的 expert 保持热度 1–3 步。而 K = 64–128 个 slot 的 LRU 能把 expert 留得久得多。
- DeepSeek-V4-Flash 的热门 expert 远没有 Switch 集中。这里 256 个 expert 里最热门的 6 个只占 13% 的激活，而 Diff-MoE 报告的 Switch 是 128 个里最热门的 6 个占 33–83%。所以钉住它们帮助不大。

Diff-MoE 的参数是按它自己的场景调的，重新调参可能会好一些。LRU 和 Belady 之间的差距仍然存在。

**Belady 差距来自哪里。** 按 expert 上一次被使用的情况，对每次换入做分类。见 [gap breakdown](results/gap-breakdown-sample100.md)（`scripts/gap_breakdown_batched.py`）。Belady 省下的，总是刚好超出 LRU 保留能力的那部分复用，而 batch 越大，这个保留时长越短：

| batch | K=10% | K=25% | K=50% |
|---|---|---|---|
| 1 | 同一请求隔 5–16 步再用（76%） | 隔 17–64 步（79%） | 隔 64 步以上（56%）、被别的请求再用（43%） |
| 4 | 同一请求隔 1–4 步（65%）、别的请求（34%） | 隔 5–16 步（53%）、别的请求（46%） | 别的请求（52%）、隔 17–64 步（40%） |
| 16 | 同一请求隔 1–4 步（58%）、别的请求（42%） | 隔 1–4 步（62%）、别的请求（38%） | 别的请求（71%） |

bypass 在 batch 大、K 小时作用最大。batch 4、K=10% 时，Belady 不允许 bypass 只省 13%，允许 bypass 能省 32%。

**`paged_experts_decide` 的候选策略。** 每个策略每个 slot 只存一个优先级，所以适合放进 kernel；缺失的 expert 占用这一步没用到的、优先级最低的 slot。见 [candidates](results/candidates-sample100.md)（`scripts/sweep_candidates.py`，在快速回放上跑）。标准是在 9 个 (K, batch) 组合里都不比 LRU 差：

| 策略 | 9 个组合里相对 LRU 的变化 | 平均 | 最差一格 |
|---|---|---:|---:|
| 衰减 LFU，半衰期 16 步 | −0.2% 到 −11.2% | −5.2% | −0.2% |
| 衰减 LFU，半衰期 8 步 | −0.2% 到 −12.0% | −4.7% | −0.2% |
| SLRU，80% 保护区 | −0.2% 到 −6.2% | −3.6% | −0.2% |
| 衰减 LFU，半衰期 ≥ 64 步；不衰减的 LFU | | | 最多 +163% |
| 新 expert 以最低优先级进入（LIP） | | | 最多 +53% |
| 第一次 miss 做 bypass，第二次才准入（窗口 16–256） | | | 最多 +41% |

短半衰期（8–16 步）和 SLRU 从不比 LRU 差。它们最多省 12%，最多追回约 1/4 的 Belady 差距。长半衰期会留住过时的 expert，在 K 大时差很多。

"第二次 miss 才准入"只在 batch 16、K 小时有用（−2.5%），在其他地方都有害。bypass 在 batch 16、K=10–25% 时显然有价值：允许 bypass 的 Belady 省 12–33%，不允许时只省 6–12%。这个过滤规则抓不住这部分。

在 batch 16、K=10–25% 时，大部分步都要分多个 wave，所有策略的结果都相差不到几个百分点。在这种情况下，K=25% 时只改变平局处理方式的 LRU 变体就已经让结果差了 2%。可部署的策略离 Belady 仍然很远。

**在完整数据集上的留出验证。** 候选策略是在 sample100 上选出来的，之后在 ECB 完整数据集中另外的 3900 个请求上验证：全部一起跑一次，再按任务类型分别跑。一共 45 个组合：5 组负载 × 3 档 K × 3 档 batch。每 4 层取 1 层。见 [full4k](results/full4k.md)（`scripts/validate_full.py`）。

| 策略 | 相对 LRU 的平均变化（全部 / math / chat / agent / coding） | 45 格中最差 |
|---|---|---:|
| 衰减 LFU，半衰期 16 步 | −5.0% / −6.4% / −5.2% / −5.4% / −6.1% | −0.1% |
| 衰减 LFU，usage 时钟（半衰期为 2 个"K 次使用"） | −4.9% / −5.8% / −5.1% / −5.3% / −5.8% | −0.1% |
| 衰减 LFU，半衰期 8 步 | −4.5% / −5.3% / −4.7% / −5.0% / −5.0% | −0.1% |
| SLRU，80% 保护区 | −3.7% / −3.8% / −3.8% / −3.9% / −3.9% | −0.1% |
| 衰减 LFU，半衰期 32 步 | −3.1% / −5.6% / −3.0% / −3.0% / −5.5% | −0.1% |

这 5 个策略在任何任务、K 或 batch 下都不比 LRU 差。小样本上的结果可以推广：16 步半衰期在小样本上平均 −5.2%，在留出数据上 −5.0%。在 K=50%、batch 16 时最多省约 16%（math、coding）。

固定 16 步半衰期是最简单的选择，只需要 kernel 里现成的步数计数器。usage 时钟在这份数据上并没有更好。Belady 平均仍能省约 37%，所以这些策略大约只追回了 1/7 的差距。

数据的局限见[局限](#局限)：只有 decode、只有一个模型、调度是所有请求一开始就就绪的 FIFO。

## 相关工作

更完整的综述（包括具体数字，以及每篇论文没有覆盖的内容）见 [`docs/related-work.md`](docs/related-work.md)（英文）。

**论文。**
- **Diff-MoE**（SC '25）：batch 场景下的 MoE 卸载，钉住热门 expert，用优先级分数管理缓存，冷门 expert 做 bypass。它说明了 batch 会让 miss 增加（我们的结论 1）。在我们的回放里，放进 Paged Experts 的 slot 约束后，它没有比 LRU 好。
- **MoE 卸载中的 expert 换出**（arXiv 2611.15842）：不改路由，只换出下一次使用最远的 expert，batch 1 时拷贝比 LRU 少 2.1 倍。batch 场景留作未来工作；我们在 batch 下的 Belady 结果是它的延伸。
- **内核管理的 expert 分层**（arXiv 2608.12103）：在万亿参数模型的路由 trace 上比较了 LRU、LFU 和 Belady。把 4 条请求流合并时，去重只有 1.08 倍。
- **CECAR**（arXiv 2611.20119）和**局部路由一致性**（Liang 等，ICLR 2026）：研究单请求的局部性，以及感知缓存的路由。
- **ExpertFlow**（arXiv 2410.17954）、**ELDR**（arXiv 2607.00466）和 **Bevy**（arXiv 2611.04794）：按 expert 局部性来组 batch 或路由请求，是和 RFC 的批处理思路最接近的前人工作。

这些工作都没有评估 expert 感知批处理或 admission 的"知道未来"上界，也没有把这个上界和替换策略的空间放在一起比较（我们的结论 2–4）。

**工程背景。**
- **SGLang：** Paged Experts（[#42557](https://github.com/sgl-project/sglang/pull/42557)）只有 LRU，写死在 `residency.py` 和 `paged_experts_decide` 里。更早一个带 LRU/LFU 开关的 PR（[#29971](https://github.com/sgl-project/sglang/pull/29971)）没有合并就关闭了。
- **XPU 版 Paged Experts 的 RFC**（[#46520](https://github.com/sgl-project/sglang/issues/46520)）：
  - Paged Experts 的作者在里面提到：衰减 LFU（半衰期约 8–64 个 token）在低驻留比例下，比 LRU 少换入 4–7%（Qwen3-Next）和 8–16%（DeepSeek-V4.1-Flash），而长半衰期在混合负载下有害。
  - 该 RFC 计划做一个与设备无关、通过开关启用的 LFRU，并把半衰期敏感性列为优先实验。
  - 它还计划做"第一次访问直接从 host 读、第二次才换入"。
  - 我们的结果和这两项计划直接相关：8–16 步半衰期的衰减 LFU 从不比 LRU 差，而"第二次 miss 才准入"不安全。
- **vLLM：** 一个尚未合并的 PR（[vllm#37190](https://github.com/vllm-project/vllm/pull/37190)）加入了 expert CPU 卸载和 LFRU 的 GPU 缓存。

## 模型说明

### Paged Experts 缓存（`src/eab/policies/paged_lru.py`）

模型对应 SGLang 的 commit `3b46a0c`。每层有 K 个 slot，初始放的是 expert 0..K-1。SGLang 每一步会在两条决策路径中选一条，模型也一样：

| 路径 | 什么时候走 | 规则 |
|---|---|---|
| GPU kernel（`paged_experts_decide`） | 开着 CUDA graph（默认），并且 `tokens × top_k ≤ K` | 缺失的 expert 按路由顺序处理。每个占用这一步没用到、最后使用时间最早的 slot；平局时选编号最小的 slot。 |
| Host（`EagerExecutor`） | 更大的 step，或者关了 graph | 这一步的 expert 按最多 K 个分成若干 wave（已驻留的排前面），每个 wave 跑 LRU。超过 K 个 expert 的 step 会把自己前面 wave 里的 expert 换出去。 |

每个缺失的 expert 都会被拷贝进一个 slot。Paged Experts 没有 bypass，所以每次拷贝算一次主机到显存的传输。测试会把这个模型和 SGLang 自己的 LRU 代码对比，并检查 ECB 的统计和一次独立回放的结果一致。

没有模拟的：pre-copy、磁盘层、耗时，以及拷贝和计算的重叠。回放统计的是拷贝次数，不测吞吐。

### 到达过程（`src/eab/arrivals.py`）

一个 FIFO 连续批处理调度器，按到达顺序把请求放进 batch，直到达到 batch 上限。时间以 decode 步计：每一步给每个活跃请求生成一个 token。

### 字节数（`src/eab/expert_bytes.py`）

DeepSeek-V4-Flash 的一个路由 expert 有 3 × 4096 × 2048 个参数：

- **MXFP4**，官方的 expert 格式：每个 expert 13.4 MB。和 SGLang 文档里 137 GiB 的 expert 总量一致。
- **INT8**，trace 所用的 W8A8 checkpoint：每个 expert 24.1 MB。

## 数据

### trace 从哪里来

所有 trace 都不是我们录的。它们来自 Hugging Face 数据集 [`pachi33/ExpertCacheBenchmark`](https://huggingface.co/datasets/pachi33/ExpertCacheBenchmark)，锁定在 revision `e57d183`。这是 ECB 的配套数据，由 RFC #55997 的作者 pachi-33 发布。

**录制。**
- **模型：** `DeepSeek-V4-Flash-w8a8-mtp`，DeepSeek-V4-Flash 的 W8A8 量化版，带一个 MTP 草稿层。
- **路由怎么 dump 的：** 转换记录里原始 dump 目录名为 `sglang_exprt_dump`，prompt 是用 SGLang 的 DeepSeek-V4 编码函数（`sglang.srt.entrypoints.openai.encoding_dsv4.encode_messages`）渲染的。所以路由很可能是用 SGLang 跑这个模型时 dump 出来的。硬件和 SGLang 版本没有记录。
- **时间：** 路由在 2026-10-18 转成 uint8。

**数据集。**
- 完整版 `cascade_balanced_4k` 有 4000 个请求：math、chat、agent、coding/SWE 各 1000 个。
- `sample100` 是其中的 100 个请求，用种子 20261018 无放回抽取。数据集作者确认过它的数组和完整版完全一致。

**来源。** 请求来自 11 个文件：
- math：无工具 400 个，证明 300 个，带工具 300 个；
- chat：4 个文件，各 250 个；
- agent：对话型 500 个，终端型 500 个；
- coding/SWE：agentic 500 个，agentless 500 个。

原始的 `samples.jsonl`，以及它是由哪些公开数据集构建的，都没有发布。

**每个请求。**
- **prompt：** 最后一条 assistant 回复之前的所有消息。prompt 平均 20 条消息、约 4.7 万字符，最长 55.3 万字符。
- **录了什么：** 模型生成的 512 个回复 token 的路由。每个 token、每一层存 256 个 expert 中的 top-6，形状为 (512, 43, 6) 的 uint8 数组。
- **层：** 第 0–2 层按 token id 路由（哈希层），不计入，所以有路由的层是 3–42。

**我们怎么用。**
- **开发：** sample100，用种子 0 打乱。前 20 个请求用来统计热门 expert 或调参，后 80 个用来评估。
- **验证：** 在 sample100 以外的 3900 个请求上做留出验证，全部一起跑一次，再按任务分别跑。
- **检查：** 两份数据都通过了 `expertcache validate`（形状、expert id 范围、top-k 无重复）。没有逐个文件校验 `SHA256SUMS`。

### 局限

- **只有 decode。** 没有 prefill 的路由。prompt 很长，prefill 时会换入大量 expert，这部分完全没有测。基于 prefill 的签名也没法评估。
- **每个请求正好 512 个生成 token。** 生成长度看起来被截断在 512 个 token。更长的回复（agent 很常见）局部性可能不一样。
- **MTP。** 只录了被接受的 token 的路由。被拒绝的草稿 token，以及 MTP 草稿层自己用到的 expert，都没有录。
- **没有时间信息。** 录制时的并发（4）和到达时间都没有保存。batch 是回放时重新组的，到达过程的实验用的是合成到达。
- **只有一个模型。** 结论能否推广到其他 MoE 模型（Qwen3 MoE、gpt-oss……）没有测过。
- **文件里按任务分组存放。** 请求在文件里按任务类型分组存放，所以扫描时会打乱顺序。不打乱的话，FIFO 会恰好把相似的请求放在一起，基线会被高估。
- **使用条款。** 数据集没有写明许可证，也没有说明上游来源。在分发这些数据或正式引用之前，应先询问数据集作者。

## 仓库结构

```
src/eab/
  policies/paged_lru.py   Paged Experts 缓存模型（ECB 缓存策略插件）
  policies/belady.py      Belady 上界，有 bypass 和无 bypass 两种
  policies/diffmoe.py     Diff-MoE，以及钉热门 expert + LRU
  fastsim.py              按层的快速回放（和 ECB 完全一致）和适合 kernel 的候选策略
  oracle.py               调度 Oracle（admission、sub-batching）
  fastsched.py            有到达过程时 admission 的按步快速回放
  arrivals.py             到达过程 + FIFO 调度器
  expert_bytes.py         每次 expert 拷贝的字节数
  config.py               ECB 运行配置
scripts/                  各种扫描（FIFO、Oracle、策略、候选、验证）和分析脚本
tests/                    模型、调度器、策略和统计的测试
results/                  扫描结果（Markdown + JSON/JSONL）
docs/related-work.md      文献综述（英文）
```

## 许可证

MIT。ECB 作为依赖使用，没有包含在本仓库中。
