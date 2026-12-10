# expert-aware-batching

[English](README.md) | 简体中文

**在 SGLang Paged Experts 里，更聪明的 decode 批处理能省下多少 expert 拷贝？很少。缓存的替换策略更重要。**

[SGLang Paged Experts](https://docs.sglang.io/docs/advanced_features/paged_experts) 在 GPU 上只给每个 MoE 层保留 K 个 expert，其余的放在主机内存里，需要时再拷贝过来。多个并发的 decode 请求放进同一个 batch 时，它们用到的 expert 会叠加，K 个 slot 来回换出换入，主机到显存（H2D）的拷贝就会拖慢 decode。[sglang#55997](https://github.com/sgl-project/sglang/issues/55997) 提议把使用相似 expert 的请求放进同一个 batch。

这个仓库是该 RFC 的 **M0：离线 trace 回放**。在改动 SGLang 的调度器之前，它用真实的路由 trace 和忠实于 Paged Experts 的缓存模型，测算不同批处理策略能省下多少 expert 拷贝。之后又对缓存的替换策略问了同样的问题。

## 结论

下面的数字统计的都是每个输出 token 的 expert 换入次数（H2D 拷贝），对比的是 SGLang 现在的 LRU。数据是 [ExpertCacheBenchmark](https://github.com/pachi-33/ExpertCacheBenchmark) 提供的 DeepSeek-V4-Flash 路由 trace。K/E 是每层 256 个 expert 中留在 GPU 上的比例。

1. **批处理对缓存的代价很大。** 4 个并发请求时，每 token 换入比单个请求多 40–88%；16 个时多 53–161%（K/E 10–50%）。[→](README.md#detailed-results)
2. **即使能看到未来，expert 感知的批处理也追不回多少。**
   - 一个能看到所有请求未来路由的调度 Oracle，如果只在接下来几个等待请求里挑，只能省 3–12%。
   - 如果可以从全部等待请求里任意挑，最多省 23–28%。但这时有些请求会被 75–90 个后来的请求插队。
   - 把正在跑的 batch 拆开轮流跑（sub-batching），最好也只省 4–14%，而且每个请求的单 token 时间翻倍。
3. **原因：局部性在请求内部。** 一个请求会复用自己最近用过的 expert 的一半左右，而别的请求只覆盖其中的 24%。按任务类型分组，并不能缩小这些请求用到的 expert 总数。[→](results/overlap-sample100.md)
4. **替换策略的空间大得多。** 在相同约束下（每层 K 个 slot、不允许 bypass），并发不超过 8 个时，知道未来的 Belady 替换在 K/E 25–50% 下能省 36–59%；最好的批处理 Oracle 只省 14–28%。[→](results/cache-belady-sample100.md)
5. **已发表的方法在这里都不起作用。** Diff-MoE（SC '25）用论文参数时比 LRU 差很多，重新调参后也只是追平 LRU。钉住热门 expert 在每个 K 上都有负作用。[→](results/policies-sample100.md)，[→](results/diffmoe-tuning-b1-sample100.md)
6. **一个小而安全的改动确实有效：半衰期 16 步的衰减 LFU。** 每个 slot 只存一个优先级，可以直接放进现有的 `paged_experts_decide` kernel，用它已有的步数计数器就行。留出验证用了 3900 个请求，全部一起跑一次，再按任务类型（math、chat、agent、coding）分别跑，覆盖 K/E 10/25/50% 和 batch 1/4/16，一共 45 个组合。它**在任何组合下都不比 LRU 差**，**平均省 5.0%**（各任务 5.2–6.4%），在 K/E 50%、batch 16 时最多省 16%。[→](results/full4k.md)

**需要避免的。** 半衰期 64 步以上或不衰减的 LFU，会让旧的 expert 一直占着位置。K 大时它们比 LRU 差很多，在小样本上最多差 163%。"第二次 miss 才准入"和冷插入也不安全。[→](results/candidates-sample100.md)

**还没解决的。**
- Belady 平均省约 37%，所以衰减 LFU 只追回了大约 1/7 的差距。
- 剩下最大的空间是 bypass（让一个 expert 只用一步、不占 slot），集中在 batch 大、K 小的时候：batch 16、K/E 10–25% 时，允许 bypass 的 Belady 能省 12–33%。目前试过的可部署规则都抓不住这部分。[→](results/gap-breakdown-sample100.md)

**局限。** 只测了一个模型；只有 decode；调度是所有请求一开始就就绪的 FIFO（到达过程的测试用的是合成到达）；统计的是换入次数，不是实测的吞吐或 TPOT。

## 原理

一个 token 的路由只取决于它自己，和同一个 batch 里还有哪些请求无关。所以路由录一次，就可以离线重新组合成任意的 batch：

```
录好的路由 ──▶ 调度器 ──▶ Paged Experts 缓存模型 ──▶ 每 token 的 expert 拷贝
（每个请求、     （FIFO、expert 感知、   （每层 K 个 slot、        （次数和字节数）
 token、层）       Oracle……）              SGLang 的 LRU 规则）
```

整个回放在 CPU 上几分钟就能跑完，不需要 GPU，也不需要模型。它建立在 [ExpertCacheBenchmark](https://github.com/pachi-33/ExpertCacheBenchmark)（ECB）之上，ECB 是一个 trace 回放框架，这里作为锁定版本的依赖使用。本仓库以 ECB 插件的形式，补上了 Paged Experts 和批处理相关的部分。另外还有一个直接回放的快速模拟器（`src/eab/fastsim.py`），在 LRU 和 Belady 上和 ECB 的结果完全一致。

## 快速上手

需要 Python 3.11 或更高版本。

```bash
python -m venv .venv
.venv/bin/pip install -e . huggingface_hub

# ECB trace 的 100 个请求样本（14 MB）
.venv/bin/hf download pachi33/ExpertCacheBenchmark --repo-type dataset \
  --revision e57d183b4bf9f0b6bc083c7cf804843b4a7d60a0 \
  --include "router_results_sample100/**" --local-dir dataset

.venv/bin/python -m unittest discover -s tests       # 39 个测试
.venv/bin/python scripts/sweep_fifo.py closed        # FIFO 基线，并发 1/2/4/8/16
.venv/bin/python scripts/sweep_candidates.py         # 替换策略候选（快速回放，可断点续跑）
```

结果写在 `results/` 里。留出验证（`scripts/validate_full.py`）还需要完整数据集：用同样的 `hf download`，改成
`--include "cascade_balanced_4k/router_results_uint8/benchmark.json" --include "cascade_balanced_4k/router_results_uint8/routes/*"`
（约 0.5 GB）。

## 更多内容

以下部分只有英文版：

- [详细结果](README.md#detailed-results)：按工作顺序排列的全部实验，从批处理到替换策略
- [相关工作](docs/related-work.md)：Diff-MoE、expert 换出、内核管理的 expert 分层等论文的整理，以及本项目哪些发现已有前人做过、哪些是新的
- [模型说明](README.md#what-is-modeled)：缓存模型如何对应 SGLang 的 GPU 和 host 两条决策路径
- [数据说明](README.md#data)

## 许可证

MIT。ECB 作为依赖使用，没有包含在本仓库中。
