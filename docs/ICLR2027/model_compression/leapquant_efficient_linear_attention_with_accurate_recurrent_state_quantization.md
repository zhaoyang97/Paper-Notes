---
title: >-
  [论文解读] LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization
description: >-
  [ICLR 2027][模型压缩][循环状态量化] LeapQuant 提出了一种无需训练、无需校准数据的线性注意力循环状态量化方法，通过按窗口量化、高精补偿 Token 与残差平滑协同消除误差累积与行列离群值，在 8-bit 乃至 6-bit 状态精度下追平 FP32 准确率，同时取得平均 2.05–3.70× 的核函数加速和 1.51× 的端到端推理加速。
tags:
  - "ICLR 2027"
  - "模型压缩"
  - "循环状态量化"
  - "线性注意力"
  - "训练后量化"
  - "推理加速"
  - "离群值抑制"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/model_compression/leapquant_efficient_linear_attention_with_accurate_recurrent_state_quantization/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/model_compression/leapquant_efficient_linear_attention_with_accurate_recurrent_state_quantization/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization

**会议**: ICLR 2027  
**arXiv**: [2609.38166](https://arxiv.org/abs/2609.38166)  
**OpenReview**: [https://openreview.net/forum?id=9a4dEL5xo8](https://openreview.net/forum?id=9a4dEL5xo8)  
**领域**: 模型压缩  
**关键词**: 循环状态量化, 线性注意力, 训练后量化, 推理加速, 离群值抑制  
**网页版**: [https://papernotes.org/ICLR2027/model_compression/leapquant_efficient_linear_attention_with_accurate_recurrent_state_quantization/](https://papernotes.org/ICLR2027/model_compression/leapquant_efficient_linear_attention_with_accurate_recurrent_state_quantization/)  

## 一句话总结
LeapQuant 提出了一种无需训练、无需校准数据的线性注意力循环状态量化方法，通过按窗口量化、高精补偿 Token 与残差平滑协同消除误差累积与行列离群值，在 8-bit 乃至 6-bit 状态精度下追平 FP32 准确率，同时取得平均 2.05–3.70× 的核函数加速和 1.51× 的端到端推理加速。

## 研究背景与动机
近期主流长上下文大语言模型（如 Qwen3.5/3.8、Kimi-Linear 与 GLM-5.3 系列）普遍采用混合架构，将大部分标准 Softmax 注意力替换为 Gated DeltaNet（GDN）或 Kimi Delta Attention（KDA）等线性注意力层。尽管线性注意力把历史上下文压缩进固定大小的循环状态矩阵，避免了随上下文线性增长的计算与 KV 缓存开销，但在自回归解码阶段，每生成一个 token 都必须从 HBM 读取完整状态矩阵、执行轻量级秩一更新并写回 HBM。由于读写字节数远高于算术计算量，这一过程严重受限于 HBM 带宽；在开启前缀缓存的服务场景下，系统还需为每段缓存前缀保存独立的状态检查点，进一步放大显存占用。

对循环状态做低比特量化是缓解带宽与显存压力的直接手段，但朴素的逐 token 量化会带来灾难性的精度退化，在长推理链任务上尤为突出。作者通过分析指出，这种退化由两类叠加误差共同驱动：一是循环误差累积，每步更新都建立在已被量化的状态之上，新引入的舍入误差与历史误差相干叠加，导致长生成轨迹逐步偏离 FP32 参考状态——即便将状态从 FP32 降到 BF16，Qwen3.5-9B 在 AIME 2026 上的得分也会从 87.9% 跌至 72.1%，而逐 token INT8/FP8 甚至跌破 4%；二是结构性离群值，状态矩阵的能量高度集中在少数奇异分量以及个别行、列中（峰值可达中位数的 176×），强行拉伸量化动态范围，迫使绝大多数常规元素落入粗糙的量化刻度。

要实现近无损的低比特状态量化，必须同时压缩「量化引入误差的频率」与「单次量化的误差幅值」。**核心 idea：将状态量化从逐 token 改为跨窗口跳跃执行，在窗口内固定低比特边界态并缓存高精秩一更新；在窗口末端重建状态后，先用若干与真实 token 同构的高精补偿 Token 剥离主导离群结构，再对剩余残差做逐行平滑量化。**

## 方法详解

### 整体框架
LeapQuant 面向具有对角衰减与秩一 Delta 规则更新的线性注意力层（覆盖 GDN、KDA，并可扩展至 RetNet、Mamba2、GLA、RWKV6/7 等变体）。在推理阶段，LeapQuant 将连续的解码 token 划分为固定长度 $p$ 的窗口：窗口起点以低比特残差、高精补偿 Token 与缩放因子共同表示边界状态；窗口内所有解码步不改写也不重定量化主状态，而是把每步产生的轻量级秩一更新缓存在 BF16 缓冲区中并直接完成输出读出；当解码抵达窗口末尾第 $p$ 步时，系统重建完整状态矩阵，重新拟合补偿 Token、平滑残差并量化为下一窗口的边界态。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["上一窗口量化残差 +<br/>高精补偿 Token"] --> B["按窗口量化<br/>固定低比特边界态，缓存 p 步高精更新"]
    B --> C["窗口内各步直接读出输出 o_t"]
    B -->|到达第 p 步| D["窗口末端重建完整状态 S_p"]
    D --> E["补偿 Token<br/>幂迭代拟合前 r 阶外积，剥离主离群结构"]
    E --> F["残差平滑<br/>按 key 行均值开方缩放后对称量化残差"]
    F --> G["下一窗口边界表示<br/>低比特残差 + 新补偿 Token + 缩放因子"]
```

### 关键设计

**1. 按窗口量化：以跳跃式边界重定量化切断逐 token 误差相干累积**

逐 token 量化之所以连 BF16 都会严重掉点，是因为每一步的增量更新相对主状态幅值很小，逐步舍入会在每一步截断相近方向的小更新，形成相干累积误差。LeapQuant 借鉴线性注意力训练与预填充阶段的分块展开形式，将每步状态递推统一写成对角衰减加秩一修正向量更新，其中修正向量由旧状态读出后与当前值向量作差得到。

在一个长度为 $p$（默认 $p=16$）的窗口内，LeapQuant 冻结起始量化状态 $\hat{S}_0$，仅在 BF16 缓冲区中记录这 $p$ 个 token 的衰减因子、键向量与修正向量三元组。窗口内任意第 $\ell$ 步的状态都可由边界状态与已缓存更新经由累积对角衰减矩阵 $\Gamma_{a:b}$ 线性展开：

$$S_{\ell} = \Gamma_{1:\ell}\hat{S}_0 + \sum_{j=1}^{\ell}\Gamma_{j+1:\ell} k_j u_j^{\top}, \qquad \hat{S}_p = \operatorname{\mathtt{quant}}_b(S_p)$$

读出输出 $S_\ell^\top q_\ell$ 时，只需对固定低比特边界态做一次矩阵-向量乘，再叠加最多 $p$ 次 $O(d_k+d_v)$ 复杂度的向量内积与加权累加，全程无需在显存中物化或重写中间稠密状态。直到第 $p$ 步才重建一次 $S_p$ 并执行量化，不仅将量化频率降低 $p$ 倍，更把微小的单步更新先在高精度下聚合成显著增量再统一舍入，在 PG-19 的 64K 长生成测试中将 BF16 状态 MSE 降低 100×、INT8 状态 MSE 降低 39×。

**2. 补偿 Token：用与真实更新同构的低秩高精外积吸收状态离群值**

即便将量化降频到窗口边界，重建后的状态 $S_p$ 仍包含集中在少数奇异方向与行列上的大幅值离群值，会撑大整张矩阵的量化范围。LeapQuant 在量化 $S_p$ 之前，通过张量核上的幂迭代提取前 $r$ 个主导秩一外积 $\tilde{K}\tilde{U}^\top = \sum_{h=1}^r \tilde{k}_h \tilde{u}_h^\top$（8-bit 默认 $r=4$、6/4-bit 默认 $r=6$，以 FP16 存储）来逼近 $S_p$ 的主能量，仅对减去该低秩成分后的残差 $R_p = S_p - \tilde{K}\tilde{U}^\top$ 进行低比特量化。

这一设计最巧妙之处在于形式统一：每个补偿向量对 $(\tilde{k}_h, \tilde{u}_h)$ 配合单位衰减后，与真实 token 的秩一更新记录具有完全一致的代数形态。它们不来自输入文本也不产生输出，仅作为虚拟更新拼接在下一窗口真实 token 记录之前，从而直接复用同一个解码核函数完成状态读出，无需额外维护低秩分支或改动模型结构。每到下一个窗口末端，系统重建完整状态后丢弃旧的补偿 Token 并重新拟合，在 $r \le 8$ 时重拟合开销不超过 7%（在 B200 上 $r=4$ 的计算可完全被访存掩盖），并将实测注意力头中的最大离群值倍数从 176× 压降至 47×。

**3. 残差平滑：逐 key 行动态重缩放平衡剩余通道幅值**

剥离前 $r$ 阶低秩离群结构后，残差矩阵 $R_0$ 在不同 key 行之间仍存在明显的量级失衡，少量高幅值行仍会主导按值通道（per-value-channel）对称量化的缩放步长。为此，LeapQuant 在每个窗口边界统计残差各 key 行的平均绝对值，取其平方根（加小正下界防除零）构成对角平滑矩阵 $C = \mathrm{Diag}(c)$，先左乘 $C^{-1}$ 均衡各行幅值再执行对称量化，并将 FP32 平滑向量 $c$ 随量化残差一并保存：

$$\hat{R}_0^C = \operatorname{\mathtt{quant}}_b(C^{-1}R_0), \qquad S_p = \Gamma_{1:p}\bigl[C\,\operatorname{\mathtt{dequant}}_b(\hat{R}_0^C) + \tilde{K}\tilde{U}^{\top}\bigr] + \sum_{j=1}^{p}\Gamma_{j+1:p} k_j u_j^{\top}$$

由于 $C$ 与累积衰减 $\Gamma_{1:\ell}$ 均为作用在 key 维度的对角矩阵，解码读出时可直接先合并作用于查询向量，再与低比特整数残差相乘并用值通道缩放因子还原；真实 token 与补偿 Token 仍保持在原始坐标系下，不受平滑变换影响。这一步将实测注意力头的残差峰值离群倍数从 47× 进一步压低至 5.3×，彻底弥合 8-bit 量化与 FP32 之间的最后一点精度差距。

## 实验关键数据

### 主实验
作者在 Qwen3.5-9B、GLM-5.3-Flash、Qwen3.8-Flash-Next 三个混合模型（覆盖 GDN 与 KDA 两种线性注意力）以及 AIME 2026、BeyondAIME、GPQA-Diamond、LiveCodeBench v6 四个长推理/代码基准上进行了三随机种子平均评测（表 1）；附录还补充了 Qwen3.5-35B-A3B 与 Kimi-Linear-48B-A3B 以及 HMMT、MMLU-Pro、USACO、OJBench 的结果。

| 精度 / 方法 | Qwen3.5-9B (AIME / Beyond / GPQA / LCB) | GLM-5.3-Flash (AIME / Beyond / GPQA / LCB) | Qwen3.8-Flash-Next (AIME / Beyond / GPQA / LCB) | 12 项均分 |
|---|---|---|---|---|
| FP32 基线 | 87.9 / 63.3 / 81.3 / 64.1 | 92.2 / 80.7 / 92.1 / 85.2 | 98.5 / 85.1 / 91.4 / 86.8 | 84.0 |
| BF16 逐 token | 72.1 / 33.7 / 66.2 / 49.6 | 76.7 / 57.2 / 90.6 / 74.6 | 96.8 / 78.8 / 90.2 / 84.0 | 72.5 |
| **8-bit LeapQuant (本文)** | **87.9 / 64.0 / 81.8 / 64.1** | **91.1 / 83.2 / 91.2 / 87.5** | **99.0 / 85.3 / 91.6 / 85.8** | **84.4** |
| 8-bit KVQuant | 70.3 / 39.9 / 66.8 / 55.5 | 87.9 / 72.8 / 90.6 / 83.0 | 94.7 / 74.2 / 87.2 / 79.9 | 75.2 |
| 8-bit TurboQuant | 67.9 / 43.2 / 62.0 / 42.2 | 83.8 / 67.3 / 89.9 / 73.8 | 95.4 / 78.4 / 89.9 / 84.7 | 73.2 |
| 8-bit QuaRot | 11.4 / 7.4 / 38.2 / 35.6 | 91.0 / 76.2 / 90.9 / 78.6 | 88.3 / 61.0 / 84.7 / 72.0 | 61.3 |
| 8-bit INT8 / FP8 (最佳粒度) | 3.9 / 1.8 / 17.2 / 10.7 (INT8) | 87.4 / 66.8 / 90.4 / 67.4 (INT8) | 82.5 / 52.8 / 76.8 / 71.5 (FP8) | 47.7 / 45.1 |
| **6-bit LeapQuant (本文)** | **87.9 / 63.6 / 81.0 / 65.4** | **92.9 / 82.7 / 91.2 / 86.3** | **98.8 / 85.8 / 89.9 / 86.8** | **84.4** |
| 6-bit TurboQuant | 19.3 / 7.2 / 33.2 / 13.0 | 88.1 / 66.8 / 88.0 / 66.2 | 94.4 / 73.1 / 88.2 / 83.7 | 60.1 |
| **4-bit LeapQuant (本文)** | **85.0 / 60.1 / 80.0 / 61.3** | **85.0 / 67.6 / 91.6 / 72.8** | **92.5 / 72.6 / 90.6 / 79.9** | **78.3** |
| 4-bit TurboQuant / MXFP4 | 3.5 / 1.4 / 26.8 / 11.5 (Turbo) | 59.7 / 43.2 / 77.9 / 49.4 (Turbo) | 79.3 / 49.8 / 74.9 / 62.8 (Turbo) | 45.0 / 16.7 |

在系统效率方面，基于 TileLang 实现的 vLLM 解码核在 NVIDIA B200、RTX PRO 6000 和 RTX 5090 上平均提速 2.05–3.70×（批大小 512 时，GDN 提速 2.68× / 3.95× / 4.25×，KDA 提速 2.41× / 3.38× / 3.64×）；单步解码吞吐在 B200 上提升 1.22–1.29×、RTX PRO 6000 上提升 1.22–1.57×。每个状态元素由 4 字节降至 1.19 字节（3.4× 访存压缩），在默认前缀缓存（每 1K token 保存一个检查点）下使 Qwen3.5-9B / Qwen3.5-35B-A3B / Kimi-Linear-48B-A3B 端到端显存分别减少 41% / 51% / 56%。结合更高并发度与更快单步解码，端到端离线推理平均提速 1.51×（B200 上 1.23–2.17×，RTX PRO 6000 上 1.31–1.65×），在长输出的 GPQA 上 GLM-5.3-Flash 平均并发请求数从 24 提升至 50，Qwen3.8-Flash-Next 从 63 提升至 115。

### 消融实验
以下消融均在最敏感的 Qwen3.5-9B（AIME 2026、LiveCodeBench v6）上完成，核函数加速比相对批大小 256 的 FP32 FLA 核测得。

| 配置（组件消融） | AIME 2026 (%) | LiveCodeBench v6 (%) | 核函数加速比 | 说明 |
|---|---|---|---|---|
| FP32 逐 token | 87.9 | 64.1 | 1.00× | 全精度基线 |
| BF16 逐 token | 72.1 | 49.6 | 1.64× | 仅降到 BF16 即严重掉点 |
| BF16 + 按窗口量化 | 87.8 | 62.9 | 1.71× | 按窗口显著抑制 BF16 误差累积 |
| INT8 逐 token | 7.1 | 9.2 | 2.43× | 逐 token 8-bit 几乎崩溃 |
| + 按窗口量化 ($p=16$) | 82.4 | 60.6 | 2.64× | 最大单步精度跃升，同时提速 |
| + 补偿 Token ($r=4$) | 86.6 | 61.5 | 2.56× | 剥离主导离群值，开销极小 |
| + 残差平滑（完整 LeapQuant） | 87.9 | 64.1 | 2.52× | 完整追平 FP32 精度 |

| 超参消融（窗口 $p$ / 补偿数 $r$） | AIME 2026 (%) | LiveCodeBench v6 (%) | 核函数加速比 | 说明 |
|---|---|---|---|---|
| $p=4$ ($r=4$) | 86.2 | 62.8 | 1.59× | 边界重建过于频繁 |
| $p=8$ ($r=4$) | 87.1 | 63.2 | 2.13× | 精度与速度均提升 |
| $p=16$ ($r=4$, 默认) | 87.9 | 64.1 | 2.52× | 精度饱和且速度最优 |
| $p=32$ ($r=4$) | 87.9 | 64.2 | 2.20× | 缓冲区访存变大，挤占共享内存 |
| $r=2$ ($p=16$) | 85.7 | 63.4 | 2.57× | 离群吸收不充分 |
| $r=4$ ($p=16$, 默认) | 87.9 | 64.1 | 2.52× | 精度饱和且计算被访存掩盖 |
| $r=8$ ($p=16$) | 88.1 | 64.0 | 2.37× | 精度无额外收益，开销显现 |
| $r=16$ ($p=16$) | 87.9 | 62.8 | 0.74× | 幂迭代与重建开销反超 FP32 |

### 关键发现
- 按窗口量化是精度挽回的最大功臣：仅此一项就将 INT8 在 AIME 上的得分从 7.1% 拉升至 82.4%，且因为减少全状态写回反而使核函数比逐 token INT8 更快（2.43× → 2.64×）；随后的补偿 Token 与残差平滑以不到 5% 的核函数代价补齐最后 5.5% 的精度缺口。
- 超参数存在清晰的硬件甜点：$p=16, r=4$ 同时处于精度饱和点与吞吐峰值。窗口过短会频繁触发状态重建，过长则会扩大每步读取的更新缓冲区并挤压共享内存流水线；补偿 Token 超过 4 个后幂迭代算力无法再被访存延迟隐藏。
- 架构互补性强：在搭配稠密全注意力的混合模型上，随着上下文拉长到 8K，全注意力占比上升会略微稀释端到端加速（Kimi-Linear 仍保持 1.18×）；而在搭配稀疏注意力的新一代混合模型（GLM-5.3-Flash、Qwen3.8-Flash-Next）上，即便上下文拉到 128K / 96K，单步解码加速比仍稳守 1.23× 与 1.20×。

## 亮点与洞察
- 精准诊断「循环状态量化≠静态 KV 缓存量化」的本质差异：作者通过 64K 轨迹 MSE 实验证明，逐 token 舍入导致的小更新相干截断才是崩溃主因（连 BF16 和随机舍入都无力回天），从而把问题从「单步量化器设计」自然转向「跨窗口低频量化」。
- 补偿 Token 的「同构复用」设计非常优雅：把低秩离群分解的每个外积伪装成带单位衰减的虚拟 token，直接塞进窗口更新缓冲区复用同一套解码核，既避免了 SVDQuant/GEAR 类方法维护独立低秩路径的工程复杂度，又天然适配各类 Delta 规则变体。
- 思路可直接迁移至更广义的递归状态系统：凡是具有「固定大小状态 + 轻量秩一更新」结构的模型（如 Mamba2、RWKV7、在线 Fast Weight 记忆或视觉流式状态模型），都可以采用「冻结低比特检查点 + 短期高精增量缓冲 + 边界低秩吸收」的范式来换取显存与带宽收益。

## 局限与展望
- 4-bit 极端压缩在部分强推理模型上仍有可见掉点：虽然 Qwen3.5-9B 在 4-bit 下各任务与 FP32 差距均在 3.2% 以内，但 GLM-5.3-Flash 与 Qwen3.8-Flash-Next 在 BeyondAIME 和 LiveCodeBench 上分别下滑约 7–13%，如何在 4-bit 下结合非均匀量化或更精细的分组平滑进一步保真值得探索。
- 离线长上下文评测中部分 8 层稀疏注意力实验采用了截断层数配置，且非推理模型 Kimi-Linear 的端到端吞吐模拟借用了 Qwen3.5-9B 的输出长度分布；未来可在完整大规模部署与真实在线请求到达分布（含动态抢占与前缀树复用）下做更全面的延迟-吞吐权衡评估。
- 窗口大小 $p$ 与补偿数 $r$ 目前在所有层和所有注意力头上全局共享；考虑到不同层状态奇异值衰减速度差异明显，引入按层/按头自适应分配补偿 Token 数量有望在相同字节预算下进一步逼近 4-bit 无损。

## 相关工作与启发
- **vs KVQuant / QuaRot / TurboQuant**：它们主要针对标准注意力的静态 KV 缓存或激活离群值设计，一旦迁移到每步覆写的循环状态，逐 token 重定量化会导致误差迅速发散（8-bit 均分最高仅 75.2%，6-bit 跌至 60.1% 以下）；LeapQuant 通过按窗口延迟量化与同构补偿 Token，在 6-bit 下仍达 84.4%。
- **vs Quamba2 / Q-Mamba**：二者针对 Mamba 选择性状态空间模型设计了专用状态量化方案，依赖 Mamba 特有的更新形式；LeapQuant 面向 GDN/KDA 等现代 Delta 规则线性注意力，并通过通用秩一展开框架覆盖主流线性 RNN 变体，且完全无需训练或校准集。
- **vs ReplaySSM / Marconi**：ReplaySSM 通过保存检查点并重放近期输入来支持推测解码的状态回滚，Marconi 通过保存前缀状态检查点实现混合模型前缀缓存；LeapQuant 借用了类似的「边界态 + 近期更新重放」结构来解决量化精度问题，同时反过来为 Marconi 类前缀缓存大幅压低 41%–56% 的显存开销。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将线性注意力分块展开与低秩离群补偿 Token 融为统一解码路径，直击循环状态量化核心难题。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 5 个主流混合模型、9 个高难度推理/代码基准及三款 GPU 的核函数与 vLLM 端到端实测。
- 写作质量: ⭐⭐⭐⭐⭐ 问题诊断、数学推导与硬件开销分析层层递进，图表数据翔实清晰。
- 价值: ⭐⭐⭐⭐⭐ 无需训练与校准即可作为混合线性注意力 LLM 服务系统的默认低比特状态方案，工程落地价值极高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] On State Reduction in Linear Attention](on_state_reduction_in_linear_attention.md)
- [\[ICLR 2027\] MatGPTQ: Efficient and Accurate Inference over Nested Quantized Models](matgptq_efficient_and_accurate_inference_over_nested_quantized_models.md)
- [\[ICLR 2026\] SSDi8: Accurate and Efficient 8-bit Quantization for State Space Duality](../../ICLR2026/model_compression/ssdi8_accurate_and_efficient_8-bit_quantization_for_state_space_duality.md)
- [\[ICLR 2027\] LinQuant: Functional Invariances for Low-Precision Linear Recurrences](linquant_functional_invariances_for_low-precision_linear_recurrences.md)
- [\[NeurIPS 2025\] Linear Attention for Efficient Bidirectional Sequence Modeling](../../NeurIPS2025/model_compression/linear_attention_for_efficient_bidirectional_sequence_modeling.md)

</div>

<!-- RELATED:END -->
