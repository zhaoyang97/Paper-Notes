---
title: >-
  [论文解读] SAC: Disaggregated KV Cache System for Sparse Attention LLMs with CXL
description: >-
  [ICLR 2027][LLM效率][稀疏注意力] 本文提出 SAC，首个面向稀疏注意力大语言模型的 CXL 解耦 KV 缓存系统，利用 CXL 缓存行粒度的 load/store 内存语义在解码阶段按需实时拉取每层 top-$k$ KV 条目，在 DeepSeek-V3.2 上相比 RDMA 内存池基线实现 2.1× 吞吐提升、9.7× TTFT 降低与 1.8× TBT 降低。
tags:
  - "ICLR 2027"
  - "LLM效率"
  - "稀疏注意力"
  - "KV 缓存"
  - "CXL 池化内存"
  - "长上下文推理"
  - "解耦架构"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_efficiency/sac_disaggregated_kv_cache_system_for_sparse_attention_llms_with_cxl/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_efficiency/sac_disaggregated_kv_cache_system_for_sparse_attention_llms_with_cxl/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SAC: Disaggregated KV Cache System for Sparse Attention LLMs with CXL

**会议**: ICLR 2027  
**arXiv**: [2606.19746](https://arxiv.org/abs/2606.19746)  
**OpenReview**: [https://openreview.net/forum?id=KIsuZ4ObE5](https://openreview.net/forum?id=KIsuZ4ObE5)  
**领域**: LLM 效率  
**关键词**: 稀疏注意力、KV 缓存、CXL 池化内存、长上下文推理、解耦架构  
**网页版**: [https://papernotes.org/ICLR2027/llm_efficiency/sac_disaggregated_kv_cache_system_for_sparse_attention_llms_with_cxl/](https://papernotes.org/ICLR2027/llm_efficiency/sac_disaggregated_kv_cache_system_for_sparse_attention_llms_with_cxl/)  

## 一句话总结
本文提出 SAC，首个面向稀疏注意力大语言模型的 CXL 解耦 KV 缓存系统，利用 CXL 缓存行粒度的 load/store 内存语义在解码阶段按需实时拉取每层 top-$k$ KV 条目，在 DeepSeek-V3.2 上相比 RDMA 内存池基线实现 2.1× 吞吐提升、9.7× TTFT 降低与 1.8× TBT 降低。

## 研究背景与动机
随着大语言模型向 128K 乃至更长上下文演进，推理服务的首要瓶颈已从计算转移至显存与内存容量。为了支撑 TB 级的 KV 缓存需求并实现跨节点前缀共享，Mooncake、LMCache 等主流方案普遍采用基于 RDMA 的解耦内存池：在解码开始前，通过 RDMA 网卡将请求的完整前缀 KV 缓存预取到本地内存，再供后续解码低延迟访问。这一全量预取策略对稠密注意力模型较为合理，但面向 DeepSeek-V3.2、GLM-5.1、DeepSeek-V4 等原生稀疏注意力模型时却暴露出严重失配。这类模型在每层解码时仅访问动态筛选出的极小部分 top-$k$（如 $k=2048$）KV 条目，在 128K 上下文下实际被利用的 KV 缓存仅占 21%，但传统 RDMA 池仍被迫传输并驻留整份高达 9.2 GB/请求的完整前缀 KV 缓存。

这种失配引发了两大系统瓶颈：一是传输瓶颈，高并发长上下文下整块 KV 缓存的 RDMA 拉取与远端 page-first 到本地 layer-first 的布局重排迅速打满网络带宽，引发数十秒排队延迟，严重恶化 TTFT 并限制并发批大小；二是本地内存浪费，为支撑高并发不得不为每个计算节点配置 TB 级本地 DRAM，造成极低的内存利用率与高昂硬件成本。直观的解法是改为按需只拉取每层所需的 top-$k$ KV 条目，但 RDMA 架构无法胜任这一模式：top-$k$ 索引在运行时逐层动态生成，对延迟极度敏感，而 RDMA 的微秒级协议栈开销与消息式 send/recv 语义在处理离散、小粒度片段时会累积到毫秒级延迟（比本地 DRAM 慢 4.0–19.7×），在实时推理中完全不可行。

本文抓住新一代 Compute Express Link（CXL）互连协议基于 PCIe 物理层提供硬件级缓存行粒度 load/store 语义的特性，实测表明其读取稀疏 KV 条目的延迟仅在本地 DRAM 的 1.04–1.64× 范围内，且完全免除消息封装与主机中转拷贝。**核心 idea：构建基于 CXL 交换机池化内存的解耦 KV 缓存系统 SAC，将完整 KV 缓存常驻于全局共享 CXL 内存池，在解码阶段利用原生 load/store 语义与向量化 CUDA 核函数按需实时拉取每层 top-$k$ KV 条目，从根本上消除全量预取带来的传输拥塞与本地内存浪费。**

## 方法详解

### 整体框架
SAC 将稀疏注意力模型的 KV 缓存管理从传统的 RDMA 全量预取范式迁移到 CXL 解耦内存池架构，由 Prefill 实例、Decode 实例与 CXL 解耦 KV 缓存系统三部分组成。Prefill 阶段计算密集，仍在本地 GPU HBM 保留完整 KV 缓存，完成后按层写入全局 CXL 内存池；Decode 实例基于 SGLang 的 HiSparse 分层稀疏推理框架扩展，在每层 Lightning Indexer 动态选出 top-$k$ 索引后，跳过本地全量驻留，直接由 GPU 核函数从 CXL 内存池按需拉取缺失的 top-$k$ KV 条目进入热缓冲区参与 MLA 计算，并将新生成 token 的 KV 写回 CXL 池。整个 CXL 池通过 XConn XC50256 交换机互联多台服务器与多个 Type-3 内存设备，提供统一地址空间与跨设备交错调度。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["长上下文推理请求"] --> B["Prefill 实例计算完整 KV<br/>逐层向量化写回全局池"]
    B --> C["统一 CXL 内存资源与元数据管理<br/>Layer-first 布局 + 共享内存元数据"]
    C --> D["CXL 设备感知交错调度<br/>单请求落单卡 + GPU 轮询映射"]
    D --> E["Decode 实例与按需稀疏拉取<br/>DAX 映射 + HiSparse Swap-in"]
    E -->|缺失 top-k 条目经 ld.global.b64 拉取| F["GPU 热缓冲区与 MLA 注意力计算"]
    F -->|新生成 token 的 KV 写回| C
    F --> G["输出生成 Token"]
```

### 关键设计

**1. 统一 CXL 内存资源与元数据管理：用硬件内存语义消除布局转换与控制面 RPC**

传统 RDMA 解耦系统在远端采用 page-first 布局、本地推理则需要 layer-first 布局，不仅带来额外的布局重排延迟，其集中式元数据服务还需经过高开销的 RDMA 或 TCP/IP 协议同步。SAC 利用 CXL 的字节可寻址与近 DRAM 延迟特性，在全局 CXL 共享内存空间中直接采用与本地 GPU 完全一致的位置透明 layer-first 布局，使 GPU 能够以访问本地内存的相同逻辑按层索引 KV 缓存，彻底免除复杂的本地中转缓冲区与缓存感知调度。

在控制面方面，SAC 将 KV 缓存索引与同步元数据同样托管于专用且全局可访问的 CXL 共享内存区域。跨服务器的状态查询与同步直接通过原生 load/store 内存指令完成，取代了高延迟的网络 RPC、内核态切换与上下文切换，从而在高并发稀疏注意力场景下保持极低延迟的控制面响应。

**2. 零拷贝 CXL 设备映射与向量化读写路径：让 GPU 直接按需拉取离散 top-$k$ 条目**

为了让 GPU 核函数在实时解码路径上直接访问远端 CXL 内存而不经过主机 CPU 中转，SAC 在初始化阶段将操作系统暴露为 DAX（Direct Access）的 CXL 设备通过 `mmap` 映射到主机虚拟地址空间，再调用 `cudaHostRegister` 注册为 GPU 可直接寻址的锁页内存，使 GPU 能用访问普通 DRAM 的指令直接读写 CXL 池（同时实验环境中关闭 DDIO 以绕过 LLC，确保跨节点一致性与直达内存访问）。

在数据路径上，SAC 分别针对预填充写入与解码读取设计了内存合并（memory-coalesced）CUDA 核函数：Prefill 写入路径采用逐层卸载策略，每个 warp 负责一组指定 KV 索引，通过向量化存储指令 `st.global.b64` 单次高带宽写入全局 CXL 地址空间；Decode 读取路径与 SGLang 的 HiSparse 框架深度集成，先在 GPU 热缓冲区中识别缺失的 top-$k$ 索引并按 LRU 淘汰旧条目，随后利用向量化加载指令 `ld.global.b64` 直接从 CXL 池批量拉取离散、固定长度的 latent KV 向量（DeepSeek-V3.2 中每条含 512 维 latent KV 与 64 维 RoPE 向量，bf16 格式），满足逐层稀疏注意力的实时延迟要求。

**3. CXL 设备感知交错调度：消除多 GPU 并发访问下的单链路带宽拥塞**

CXL 内存池由多个 Type-3 内存设备组成，每块设备通过独立的 PCIe 5.0 x8 链路接入 XConn XC50256 交换机（总带宽 512 GB/s，可连多达 8 台服务器）。在采用数据并行注意力（DP Attention）配置以避免 KV 缓存冗余副本的 MLA 稀疏模型中，每个请求的注意力由单一 GPU 负责；若多个并发 GPU 集中访问同一块 CXL 设备，会迅速触发单链路带宽争用。

为此，SAC 将单个请求的完整 KV 缓存存放在同一块 CXL 设备内，并在请求调度至模型执行器时引入设备感知的交错策略：调度器以轮询（round-robin）方式将不同 GPU rank 映射到不同的 CXL 物理设备。这种映射把多 GPU 并行稀疏读取的流量均匀分散到多条物理 PCIe 链路上，有效缓解了单设备链路拥塞，显著降低了高并发长上下文下的读取延迟。

### 一个完整示例
以 DeepSeek-V3.2 处理一条 128K 上下文、生成 1K token 的请求为例：其完整前缀 KV 缓存占用约 9.2 GB。在 Prefill 实例上，GPU 先在本地 HBM 完成整段前缀计算，随后通过 `st.global.b64` 合并核函数按 layer-first 布局将该请求的全部 KV 写入调度器指定的某块 CXL Type-3 设备，并在 CXL 共享元数据区更新指针。进入 Decode 实例后，系统无需把 9.2 GB 的前缀搬到本地 DRAM；在每一层解码时，常驻 GPU 的 Lightning Indexer 先计算相关性并选出 top-$k$（$k=2048$）索引，HiSparse 的 Swap-in 核函数检查容量为 6144 条目的 GPU 热缓冲区，对未命中的条目通过 `ld.global.b64` 直接从对应 CXL 设备以缓存行粒度拉取（仅耗约 1.04–1.64× 本地 DRAM 延迟），随后完成 MLA 注意力计算并将新 token 的 KV 写回 CXL 池。整个 1K token 解码过程实际仅动用约 21% 的前缀 KV，既避免了 RDMA 场景下数十秒的全量拉取排队，也省去了节点本地 TB 级 DRAM 预留。

## 实验关键数据

### 主实验
实验基于 8×NVIDIA H20（96 GB）服务器、2 TB CXL 内存池（XConn XC50256 交换机 + 2 块 CXL Type-3 设备）与 8×ConnectX-7 100 Gbps RDMA 网卡（采用本地 DRAM loopback 模拟，作为 RDMA 的理想化强基线），在 SGLang + HiSparse（TP=8, DP Attention=8, top-$k$=2048, device buffer=6144）上评测 AWQ 4-bit 量化的 DeepSeek-V3.2，采样 512 条 ShareGPT 请求（上下文 16K–128K，输出 1K token；Round-1 并发 8 测 Prefill 写入，Round-2 并发 64 测 Decode 缓存命中，结果均为 3 次重复均值，吞吐 CV < 2.1%，延迟 CV < 3.5%）。

| 评测维度 / 场景 | 对比对象 | SAC（CXL）表现 | 相对对比对象变化 | 说明 |
|---|---|---|---|---|
| 稀疏 KV 检索微基准（128K 上下文随机抽样） | 本地 DRAM | 1.04–1.64× DRAM 延迟 | 远优于 RDMA（4.0–19.7× DRAM） | RDMA 随条目增多达毫秒级，不可用于实时 top-$k$ 拉取 |
| Round-2 解码平均输出吞吐（16K–128K，并发 64） | RDMA 内存池 | 显著领先 | **2.1× 更高吞吐** | 达到本地 DRAM 上界基线平均 **91%** 的吞吐（仅低 9%） |
| Round-2 平均 TTFT（16K–128K，并发 64） | RDMA 内存池 | 极低排队延迟 | **9.7× 更低 TTFT** | RDMA 全量预取打满带宽引发严重排队与布局重排开销 |
| Round-2 平均 TBT（16K–128K，并发 64） | RDMA 内存池 | 接近本地 DRAM | **1.8× 更低 TBT** | 避免 RDMA 传入流量与 HiSparse swap-in 争抢 PCIe 总线 |
| 并发可扩展性峰值吞吐（32K / 64K / 128K） | RDMA 内存池 | 随并发持续攀升 | 最高 **2.0× / 2.5× / 3.1×** | RDMA 受全量传输带宽限制迅速陷入吞吐平台期 |
| 硬件单位带宽成本（64 GB/s 交换机维度） | Mellanox RoCE | $218.75 / (64 GB/s) | 显著低于 RDMA 的 $800 | 主机接口卡亦从 $1,745（ConnectX-7）降至 $210（CXL 适配器） |

### 消融实验
论文在解码阶段针对两项核心系统配置进行了消融与敏感性分析：一是多 CXL 设备交错调度（对比单块 CXL 设备 vs. 双设备轮询交错），二是 HiSparse 的 GPU 热缓冲区容量 `device_buffer_size`（4K vs. 6K）。

| 配置项 | 对比配置 | 关键指标变化 | 说明 |
|---|---|---|---|
| CXL 设备交错调度 | 双 CXL 设备交错 vs. 单 CXL 设备 | 解码吞吐平均 **+9.2%**，128K 下峰值 **+14.2%** | 轮询分散多 GPU 并行访问流量，缓解单 PCIe 5.0 x8 链路争用 |
| GPU 热缓冲区大小 | `device_buffer_size` = 6K vs. 4K | 解码吞吐平均 **+10.4%** | 更大热缓冲区降低 KV 缓存未命中率，直接减少 CXL 链路传输量 |
| 存储后端对照（非解耦基线） | SAC（CXL）vs. Local DRAM / GPU HBM-only | 吞吐达 Local DRAM 的 **91%**；高并发远超 HBM-only | HBM-only 在低并发占优，但高并发迅速触及显存容量上限导致批大小停滞 |

### 关键发现
- **长上下文与短输出场景优势最大**：随着上下文从 32K 增至 128K，SAC 相对 RDMA 的峰值吞吐优势从 2.0× 扩大到 3.1×；在输出长度 1K–8K 的扩展实验中，输出越短（如当前主流的 100:1 长输入短输出 Agent 负载），RDMA 固定全量预取的「传输税」占比越高，SAC 的收益越显著。
- **非解耦 HBM 方案在高并发下失效**：纯 GPU HBM 虽在低并发下因极致带宽略快于 SAC，但随着并发度升高很快被显存容量卡死最大批大小；CXL 池化内存几乎以本地 DRAM 的性能提供了弹性 TB 级容量。
- **高并发下的尾延迟挑战**：附录尾延迟分析显示，随着并发度增加，CXL 池的 p99 TTFT 与 p99 TBT 与均值之间的差距拉大速度高于本地 DRAM，反映出 CXL 交换机与内存侧的仲裁争用在高负载下呈非线性增长。
- **更多 CXL 设备可进一步逼近 DRAM 上界**：仅从 1 块扩展到 2 块 CXL 设备便在 128K 上下文带来 14.2% 的吞吐跃升，说明继续增加通道与设备数有望进一步缩小 SAC 与本地 DRAM 之间仅剩的 9% 差距。

## 亮点与洞察
- **精准揭示稀疏注意力与 RDMA 池化的结构性矛盾**：作者没有泛泛讨论 CXL 比 RDMA 快，而是通过 DeepSeek-V3.2 的实测画像（128K 上下文下仅 21% KV 被实际访问、单请求 9.2 GB）以及随机稀疏读取微基准（CXL 为 1.04–1.64× DRAM，RDMA 为 4.0–19.7× DRAM），清晰证明了在稀疏注意力时代 CXL 从「性能优化器」变成了「架构必需品」。
- **用理想化 loopback 基线建立可信下界**：实验用本地 DRAM + ConnectX-7 loopback 模拟 RDMA 内存池，刻意省略了真实跨节点网络跳数与线缆传播延迟，使得 SAC 测得的 2.1× 吞吐与 9.7× TTFT 优势成为真实生产环境收益的保守下界。
- **极简的位置透明与零拷贝软件栈**：通过 DAX `mmap` + `cudaHostRegister` 配合与本地 GPU 一致的 layer-first 布局以及 `ld.global.b64`/`st.global.b64` 向量化核函数，将原本需要复杂远端通信协议、中转缓冲区与布局重排的解耦缓存访问，收敛为 GPU 原生内存读写与轻量设备交错调度。
- **向异构稀疏与超长上下文模型的迁移潜力**：这种基于内存语义的细粒度按需拉取范式，不仅可直接服务于 DeepSeek-V4（1M 上下文混合压缩稀疏注意力）和 GLM-5.1，也可迁移至推荐系统超大稀疏嵌入表检索或 KV 缓存分层异构存储等任何具有细粒度随机访存特征的 AI 推理系统。

## 局限与展望
- **模型覆盖范围单一**：论文实证仅围绕 AWQ 4-bit 量化的 DeepSeek-V3.2 展开，尚未在 GLM-5.1、DeepSeek-V4 或不同稀疏度（非 $k=2048$）与非 MLA 架构（如标准 GQA 稀疏注意力）上验证性能表现。
- **多节点真实集群与高并发尾延迟验证不足**：尽管拓扑设计支持 8 服务器共享 CXL 池，但评测主要在单台 8×H20 服务器连接 2 块 CXL 设备的环境完成，缺乏多台 Prefill/Decode 节点并发争用同一 CXL 交换机时的跨节点一致性开销与真实集群扩展性实测；且附录已暴露出 CXL 在高并发下的 p99 尾延迟放大问题。
- **未充分协同多级存储层次**：当前配置将全部 KV 缓存直接卸载至 CXL 池，尚未引入 HBM–本地 DRAM–CXL 池的三级分层缓存与自适应预取/晋升策略，进一步利用节点剩余 DRAM 缓存高频跨层热点有望同时压低平均与尾部延迟。

## 相关工作与启发
- **vs Mooncake / LMCache（RDMA 解耦 KV 缓存）**: 二者通过 CPU 驱动的 RDMA 内存池实现跨节点 KV 扩展与前缀共享，依赖解码前全量预取；SAC 将底层互连换为 CXL 并转为解码期逐层按需拉取 top-$k$ 条目，在稀疏注意力模型上彻底避免了传输带宽瓶颈与本地 TB 级 DRAM 浪费，但受限于 CXL 交换机的机架级互联范围，跨机架规模化能力不如 RDMA。
- **vs Beluga / TraCT（面向稠密模型的 CXL KV 缓存系统）**: Beluga 与 TraCT 同样使用 CXL 2.0 交换机与 GPU 直接访问消除 RDMA 中转拷贝，但二者主要面向稠密注意力，把 KV 缓存当作整块连续数据在 Prefill 与 Decode 间整块搬运或前缀缓存；SAC 则与 SGLang HiSparse 运行时深度耦合，利用 CXL 缓存行粒度语义直接承载动态、非连续的逐层 top-$k$ 稀疏读取，将 CXL 从「更快的块传输层」推进为「GPU 显存层次的直接延伸」。
- **vs SGLang HiSparse（单机分层稀疏推理）**: HiSparse 通过将非活跃 KV 卸载到本地主机 DRAM 并用 Swap-in 核函数按需换入，突破了单机 GPU HBM 容量墙；SAC 继承其核心换入机制，将容量层进一步解耦至多机共享的 CXL 内存池并补齐了 CXL 共享元数据、向量化读写核与多设备交错调度，实现跨节点前缀复用与解耦扩缩容。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次将 CXL 缓存行粒度内存语义与原生稀疏注意力按需 top-$k$ 访存深度结合，问题切入极其精准。
- 实验充分度: ⭐⭐⭐⭐☆ 基于真实 CXL 2.0 交换机硬件与 SGLang 端到端集成，包含微基准、多输出长度、尾延迟与硬件成本分析，但仅测单一模型且缺多节点并发实测。
- 写作质量: ⭐⭐⭐⭐⭐ 动机剖析层层递进、图表与系统设计清晰直观，工程细节（DAX/CUDA 指令/实验环境）交代扎实。
- 价值: ⭐⭐⭐⭐⭐ 对 DeepSeek-V3.2/V4 等原生稀疏大模型时代的推理基础设施演进具有极强的工业落地与架构指导意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Scaling Parameter and Context in Attention: Native Sparse Attention from Mixture-of-Head](scaling_parameter_and_context_in_attention_native_sparse_attention_from_mixture-.md)
- [\[ICLR 2027\] CISA: Retrofitting Dense Attention Models with Chunk-Indexed Sparse Attention](cisa_retrofitting_dense_attention_models_with_chunk-indexed_sparse_attention.md)
- [\[ICLR 2027\] EchoPress: Query-Agnostic KV Cache Pruning via Virtual Context Reconstruction](echopress_query-agnostic_kv_cache_pruning_via_virtual_context_reconstruction.md)
- [\[ICLR 2026\] Attention Is All You Need for KV Cache in Diffusion LLMs](../../ICLR2026/llm_efficiency/attention_is_all_you_need_for_kv_cache_in_diffusion_llms.md)
- [\[ICLR 2026\] Cache What Lasts: Token Retention for Memory-Bounded KV Cache in LLMs](../../ICLR2026/llm_efficiency/cache_what_lasts_token_retention_for_memory-bounded_kv_cache_in_llms.md)

</div>

<!-- RELATED:END -->
