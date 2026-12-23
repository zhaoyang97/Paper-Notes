---
title: >-
  [论文解读] LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers
description: >-
  [ICLR 2027][LLM效率][自推测解码] 本文提出免训练的流水线式自推测解码框架 LoopSpec，利用循环 Transformer 的浅层循环状态提前起草后续 token，并结合深层门控残差第二提案、无损级联验证与闭式最优深度选择，在多类循环 Transformer 上实现最高 6.83× 的无损解码加速。
tags:
  - "ICLR 2027"
  - "LLM效率"
  - "自推测解码"
  - "Transformer"
  - "流水线解码"
  - "推理加速"
  - "残差采样"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_efficiency/loopspec_pipelined_self-speculative_decoding_for_looped_transformers/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_efficiency/loopspec_pipelined_self-speculative_decoding_for_looped_transformers/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers

**会议**: ICLR 2027  
**arXiv**: [2609.17184](https://arxiv.org/abs/2609.17184)  
**OpenReview**: [https://openreview.net/forum?id=4skcCpqFmE](https://openreview.net/forum?id=4skcCpqFmE)  
**代码**: [https://github.com/kaist-flexml-lab/loopspec](https://github.com/kaist-flexml-lab/loopspec)  
**领域**: LLM 效率  
**关键词**: 自推测解码, 循环 Transformer, 流水线解码, 推理加速, 残差采样  
**网页版**: [https://papernotes.org/ICLR2027/llm_efficiency/loopspec_pipelined_self-speculative_decoding_for_looped_transformers/](https://papernotes.org/ICLR2027/llm_efficiency/loopspec_pipelined_self-speculative_decoding_for_looped_transformers/)  

## 一句话总结
本文提出免训练的流水线式自推测解码框架 LoopSpec，利用循环 Transformer 的浅层循环状态提前起草后续 token，并结合深层门控残差第二提案、无损级联验证与闭式最优深度选择，在多类循环 Transformer 上实现最高 6.83× 的无损解码加速。

## 研究背景与动机
循环 Transformer（Looped Transformers，如 Ouro 与 Raven 系列）通过在 $R$ 个循环深度上反复复用同一组共享 Transformer 块，以极小的参数规模换取更深的有效计算深度，在数学与代码推理任务上能够匹配甚至超越同参数量的标准 Transformer。然而，这种参数复用在自回归解码阶段带来了严重的延迟瓶颈：每生成一个 token 都要将同一组共享权重反复从显存搬运到计算单元 $R$ 次，使解码过程高度受限于内存带宽，推理速度明显慢于同规模的标准 Transformer。

推测解码（Speculative Decoding）虽然能在不改变目标分布的前提下加速生成，但基于独立草稿模型的方法（如 EAGLE-3、DFlash）需要额外训练成本、占用额外显存，且容易与目标模型产生分布偏移；现有面向循环 Transformer 的加速工作则往往需要修改注意力结构、引入动态路由头或重新训练（如 LT2、Think-at-Hard、SPEED，且 SPEED 仅支持贪心解码）。与此同时，循环 Transformer 存在一个天然的结构优势：其中间循环深度对应的隐状态经过共享输出头后，就已经能给出逐步逼近最终目标分布的预测——例如在 $R=32$ 的 `Raven-Llama-3.2` 上，仅第 1 步循环的贪心 top-1 一致率在 GSM8K 上就超过 86%，第 8 步超过 99%，且中间分布与目标分布的总变差（TV）距离随深度呈幂律衰减。

这说明循环 Transformer 的「深度串行」本身就可以转化为「token 位置并行」：由于解码受内存带宽限制，把处于不同循环深度的多个 token 分支合并到同一次共享块前向计算中几乎不增加延迟。**核心 idea：在不修改模型、不额外训练的前提下，利用浅层循环状态提前起草下一个 token 并立即启动子分支流水线计算，同时在更深层通过门控残差分布生成备用第二提案，最后在终点深度执行无损级联验证，并依据幂律误差包络以闭式解确定最优提案深度。**

## 方法详解

### 整体框架
任意循环 Transformer 的单步前向都可抽象为前置层 $\mathcal{P}$（含词嵌入及可选前段块）、反复执行 $R$ 次的共享循环块 $\mathcal{B}$ 与后置层 $\mathcal{C}$（含可选后段块、LM Head 与采样归一），在任意中间深度 $r$ 都能读出中间分布 $p_r(\cdot \mid X) = \mathcal{C}(H_X^{(r)})$。LoopSpec 在完成 prompt 预填充并提交首个 token 后，维护一个活跃分支集合：所有处于不同循环深度的活跃分支在每个时钟步通过一次批处理调用共同推进一层 $\mathcal{B}$；到达浅层深度 $d_1$ 时起草主候选并派生主子分支，到达较深深度 $d_2$ 时经门控判断按需生成残差备用子分支，到达最终深度 $R$ 时对主备提案做无损级联验证并剪枝无关子树，从而持续保持流水线满载。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入前缀与初始活跃分支<br/>(预填充并提交首个 token)"] --> B["流水线式单提案自推测解码<br/>全分支批处理推进 B；深度 d1 起草主分支"]
    B --> C["门控残差第二提案<br/>深度 d2 检查置信度下降；开闸时按 q2 采样备分支"]
    C --> D["无损级联验证与分支剪枝<br/>深度 R 依次验证主/备提案，否则残差重采样"]
    D -->|接受主/备分支：保留对应子树<br/>全拒：剪枝并从深度 0 重启| E["提交确认 token 并重设根分支"]
    E -->|继续生成下一 token| B
    F["闭式最优深度选择与系统级优化<br/>幂律 TV 拟合定 (d1,d2) + 分支 KV / CUDA Graph"] -.->|提供深度配置与执行引擎| B
```

### 关键设计

**1. 流水线式单提案自推测解码：把循环深度串行转化为跨位置并行**

标准循环 Transformer 必须等当前 token 走完全部 $R$ 步循环后才能启动下一个 token，导致共享权重反复加载却只服务单个位置。LoopSpec 将每个待预测前缀的循环计算视为一条「分支」，所有活跃分支在每个步长通过同一次批处理调用共同执行共享块 $\mathcal{B}$——即便它们分别处于不同的循环深度，也能共享这次权重搬运。

当某条分支推进到浅层提案深度 $d_1$（$d_1 < R$）时，立即通过后置层读出第一提案分布 $q_1 = p_{d_1}$，采样主候选 token 并立刻以扩展后的前缀在深度 $0$ 启动一条子分支，而父分支继续向深度 $R$ 推进。当父分支抵达终点并接受该草稿时，子分支实际上已经提前完成了 $R - d_1$ 步循环，只需再走 $d_1$ 步即可提交下一个 token。因此在持续接受的情况下，平均每 $d_1$ 步就能提交一个 token，而非原本的 $R$ 步。

**2. 门控残差第二提案：在控制分支膨胀的前提下挽救浅层拒收**

仅靠单提案流水线存在明显短板：一旦浅层草稿在深度 $R$ 被拒，其所有后代分支的计算都会作废，流水线被迫停顿并从深度 $0$ 重新走完完整的 $R$ 步。利用更深层的中间状态 $d_2$（$d_1 < d_2 < R$）生成备用候选可以缓解这一问题，但直接存在两个隐患：一是不经筛选地在每条分支都分叉会导致活跃分支数按延迟递推 $s_k = s_{k-1} + s_{k-d_2/d_1}$ 爆炸（在 $R=32, d_1=2, d_2=8$ 时最大分支数高达 $B=249$）；二是若直接从深层分布 $\widetilde{q}_2 = p_{d_2}$ 采样，目标分布并未对齐主提案被拒后的条件残差分布 $p_R \ominus q_1$。

为此，LoopSpec 在深度 $d_2$ 引入两项协同机制。首先用残差算子 $(\mu \ominus \nu)(v) \coloneqq \frac{\max(\mu(v)-\nu(v), 0)}{\sum_u \max(\mu(u)-\nu(u), 0)}$ 构造第二提案分布 $q_2 = \widetilde{q}_2 \ominus q_1$，以 $\widetilde{q}_2$ 作为 $p_R$ 的估计量来逼近真实残差目标 $p_R \ominus q_1$。其次引入置信度门控，仅当深层状态对主候选的置信度低于浅层时才开闸生成备用子分支：

$$\widetilde{q}_2\!\left(\widetilde{x}_b^{(1)}\right) < q_1\!\left(\widetilde{x}_b^{(1)}\right)$$

在贪心解码下，该门控条件自然退化为深层预测与浅层主候选不一致（$\arg\max \widetilde{q}_2 \neq \widetilde{x}_b^{(1)}$）。此外，只要门控打开，主候选在残差分布 $q_2$ 上的概率天然为零，无需额外掩码即可保证备用候选与主候选互异，从而在大幅压缩活跃分支数的同时，把备用算力精准集中在浅层可能出错的位置。

**3. 无损级联验证与分支剪枝：保证贪心与随机采样下与目标分布严格一致**

为了在引入双提案和门控后仍严格保持输出分布与目标模型 $p_R$ 一致，LoopSpec 在分支到达最终深度 $R$ 时执行三阶段级联验证。第一阶段按标准拒绝采样，以概率 $\min\{1, p_R(\widetilde{x}_b^{(1)}) / q_1(\widetilde{x}_b^{(1)})\}$ 检验主候选；若接受，则提交主候选、保留其子树并剪掉备用子树。第二阶段仅在主候选被拒且存在备用分支时触发，以精确残差目标 $\rho_1 = p_R \ominus q_1$ 为基准，按概率 $\min\{1, \rho_1(\widetilde{x}_b^{(2)}) / q_2(\widetilde{x}_b^{(2)})\}$ 检验备用候选；一旦接受，该备用子树已经提前完成了 $R - d_2$ 步循环，只需再推进 $d_2$ 步即可提交下一 token，大幅减轻流水线停顿。第三阶段在双提案均被拒（或主提案被拒且门控关闭）时触发，分别从 $\rho_1 \ominus q_2$（或 $\rho_1$）重采样并提交，剪除所有推测后代，从深度 $0$ 重启新分支。

论文定理 1 从理论上证明，在残差第二提案与级联验证下，单个位置触发完全重启的概率上界仅为 $\varepsilon_2 = \mathrm{TV}(p_{d_2}, p_R)$，**完全不依赖于浅层深度 $d_1$**；加入门控后该上界仅放大常数倍至 $2\varepsilon_2$。这意味着可以把 $d_1$ 压得很浅以拉满理想吞吐，同时依靠 $d_2$ 兜底重启率。

**4. 闭式最优深度选择与系统级优化：理论指导配置并落地 SGLang 高效执行**

提案深度 $(d_1, d_2)$ 的选择需要权衡浅层加速收益与深层重启代价。基于中间分布与目标分布的总变差距离满足幂律上包络 $\mathbb{E}_X[\mathrm{TV}(p_r(\cdot \mid X), p_R(\cdot \mid X))] \le \beta r^{-\alpha}$ 的经验规律，论文将提交单个 token 的期望循环步数上界写为 $\mathbb{E}[C] \le d_1 + \beta d_1^{-\alpha} d_2 + 2\beta d_2^{-\alpha} R$，并通过求解驻点与验证 Hessian 正定性（定理 2）给出全局最优深度的闭式解：

$$d_1^\star = (\alpha\beta)^{\frac{\alpha+1}{\alpha^2+\alpha+1}}(2\alpha R)^{\frac{1}{\alpha^2+\alpha+1}}, \qquad d_2^\star = (\alpha\beta)^{\frac{\alpha}{\alpha^2+\alpha+1}}(2\alpha R)^{\frac{\alpha+1}{\alpha^2+\alpha+1}}$$

在 `Raven-Llama-3.2`（$R=32, \alpha=1.03, \beta=0.175$）上该式预测 $(1.26, 8.85)$，在 `Raven-OLMo-2-0425`（$\alpha=1.08, \beta=0.207$）上预测 $(1.41, 9.17)$，均与实测最优整数配置 $(2, 8)$ 高度吻合。在工程实现上，作者基于 SGLang 解决了动态多分支的三大痛点：要求 $d_2$ 和 $R$ 为 $d_1$ 的整数倍，使不同分支对 $\mathcal{P}$ 和 $\mathcal{C}$ 的调用时间步对齐并可批处理；为每条分支在每个循环深度独立维护 KV 缓存，派生子分支时仅拷贝父前缀的 KV 索引而非实际张量，剪枝时安全回收无引用槽位；针对 $\mathcal{P}$、$\mathcal{B}$、$\mathcal{C}$ 分别按可能出现的批大小预先录制 CUDA Graph，并在图内完成新 KV 槽分配与索引更新，消除动态分支变化带来的 kernel 启动开销。

### 一个完整示例
以论文图 1(c) 中 $R=4, d_1=1, d_2=2$ 的解码过程为例：
1. 第 1 步，父分支在深度 $d_1=1$ 读出主候选 `"France"`，立即在第 2 步以深度 0 启动 `"France"` 子分支。
2. 第 2 步，父分支抵达深度 $d_2=2$，深层预测认为 `"Paris"` 更合理（门控开启），于是按残差分布生成备用候选 `"Paris"` 并在第 3 步启动备用子分支；同一时刻，`"France"` 分支也在并行推进。
3. 第 4 步，父分支抵达深度 $R=4$，目标分布拒绝 `"France"`、接受备用提案 `"Paris"`；系统立即剪掉 `"France"` 及其整棵后代子树，并保留已经推进了 $R - d_2 = 2$ 步的 `"Paris"` 分支，因此只需再走 2 步（而非 4 步）即可完成下一个 token 的验证。
4. 后续在 `"and"` 分支到达 $d_2=2$ 时，深层与浅层预测一致，门控保持关闭，不派生多余备用分支；而在 `"it"` 分支的验证中，主候选 `"it"` 直接通过，系统随即剪除其在 $d_2$ 派生的备用分支 `"the"`，保持极小的有效批大小与高吞吐。

## 实验关键数据

实验在单张 NVIDIA RTX PRO 6000 Blackwell GPU（BF16，SGLang + Triton attention + FlashInfer TinyGEMM，单 batch，`lm-evaluation-harness`）上进行，覆盖两大循环 Transformer 家族共 7 个模型：`Ouro` 系列（$R=4$，含 Base 与 Thinking 版本）和 `Raven` 系列（$R=32$）。除端到端解码阶段墙钟加速比（Speedup）外，论文定义平均接受长度 $\gamma$ 为每执行一次完整 $R$ 步循环平均产出的 token 数（理论上界为 $R/d_1$）：

$$\gamma := \frac{N_{\text{decode}} \cdot R}{N_{\text{accept},1}\cdot d_1 + N_{\text{accept},2}\cdot d_2 + (N_{\text{decode}} - N_{\text{accept},1} - N_{\text{accept},2})\cdot R}$$

### 主实验

**表 1：Base 模型（贪心解码 $T=0.0$）解码加速比与平均接受长度 $\gamma$**

| 模型（总深度 $R$） | 提案深度 $(d_1, d_2)$ | GSM8K Speedup / $\gamma$ | MATH-500 Speedup / $\gamma$ | BBH Speedup / $\gamma$ | HumanEval+ Speedup / $\gamma$ | MBPP+ Speedup / $\gamma$ |
|---|---|---|---|---|---|---|
| `Ouro-1.4B` ($R=4$) | 1 | 2.64× / 3.13 | 2.64× / 3.25 | 2.66× / 3.30 | **3.17×** / 3.73 | 2.79× / 3.36 |
| `Ouro-1.4B` ($R=4$) | 1, 2 | **2.85×** / **3.50** | **2.78×** / **3.55** | **2.79×** / **3.59** | 3.16× / **3.86** | **2.92×** / **3.64** |
| `Ouro-2.6B` ($R=4$) | 1 | 3.03× / 3.43 | 2.93× / 3.50 | 2.89× / 3.49 | **3.36×** / 3.78 | 3.00× / 3.44 |
| `Ouro-2.6B` ($R=4$) | 1, 2 | **3.12×** / **3.68** | **2.99×** / **3.72** | **2.98×** / **3.72** | 3.33× / **3.89** | **3.09×** / **3.69** |
| `Raven-Llama-3.2` ($R=32$) | 2 | 3.04× / 7.62 | 4.77× / 11.56 | 4.19× / 10.35 | 4.93× / 11.73 | 3.96× / 9.70 |
| `Raven-Llama-3.2` ($R=32$) | 4, 8 | 4.33× / 7.51 | 4.90× / 7.83 | 4.76× / 7.74 | 5.01× / 7.84 | 4.72× / 7.70 |
| `Raven-Llama-3.2` ($R=32$) | 2, 8 | **4.49×** / **12.50** | **5.82×** / **14.60** | **5.39×** / **13.98** | **5.88×** / **14.55** | **5.14×** / **13.44** |
| `Raven-OLMo-2-0425` ($R=32$) | 2, 8 | **5.20×** / **13.35** | **4.29×** / **13.11** | **4.66×** / **13.60** | **5.86×** / **14.74** | **5.97×** / **14.86** |
| `Raven-TinyLlama-3T` ($R=32$) | 2, 10 | 5.38× / 12.43 | —（超长） | —（超长） | **6.83×** / 14.49 | **5.96×** / 13.37 |
| `Raven-TinyLlama-3T` ($R=32$) | 2, 8 | **5.53×** / **12.89** | —（超长） | —（超长） | 6.81× / **14.70** | 5.76× / **13.55** |

**表 2：推理模型（开启 Thinking 模式）在贪心与随机采样下的表现**

| 模型与采样设置 | 提案深度 | GSM8K Speedup / $\gamma$ | MATH-500 Speedup / $\gamma$ | AIME 2024 Speedup / $\gamma$ | AIME 2025 Speedup / $\gamma$ |
|---|---|---|---|---|---|
| `Ouro-1.4B-Thinking` ($T=0.0$) | 1, 2 | **2.70×** / **3.36** | **2.65×** / **3.50** | 2.52× / **3.54** | **2.59×** / **3.55** |
| `Ouro-2.6B-Thinking` ($T=0.0$) | 1, 2 | **2.95×** / **3.55** | **2.78×** / **3.64** | **2.58×** / **3.63** | **2.66×** / **3.64** |
| `Ouro-1.4B-Thinking` ($T=1.0, p=0.7$) | 1 | 2.11× / 2.64 | 2.17× / 2.88 | 2.07× / 2.77 | 2.05× / 2.76 |
| `Ouro-1.4B-Thinking` ($T=1.0, p=0.7$) | 1, 2 | **2.42×** / **3.21** | **2.41×** / **3.35** | **2.34×** / **3.31** | **2.27×** / **3.28** |
| `Ouro-2.6B-Thinking` ($T=1.0, p=0.7$) | 1 | 2.62× / 3.11 | 2.52× / 3.21 | 2.37× / 3.14 | 2.39× / 3.10 |
| `Ouro-2.6B-Thinking` ($T=1.0, p=0.7$) | 1, 2 | **2.83×** / **3.54** | **2.70×** / **3.61** | **2.51×** / **3.54** | **2.65×** / **3.53** |

此外，在 `Ouro-1.4B-Thinking` 与 `Ouro-2.6B-Thinking` 上，免训练的 LoopSpec 与经 OpenR1-Math-220k 训练的 5 层 DFlash 草稿模型（block size=16）在相同 SGLang 环境下对比，在贪心与随机采样下均持续领先，解码速度最高超出 DFlash **1.7×**。

### 消融实验

**表 3：第二提案设计与门控机制消融（`Raven-Llama-3.2`，随机采样 $T=1.0, \text{top-}p=0.7$，$d_1=2, d_2=8$）**

| 配置 | GSM8K | MATH-500 | HumanEval+ | MBPP+ | 说明 |
|---|---|---|---|---|---|
| Standard Autoregressive Decoding | 1.00× | 1.00× | 1.00× | 1.00× | 标准自回归基线 |
| + First & Non-residual Second Proposal | 3.24× | 4.49× | 4.59× | 4.07× | 直接从 $\widetilde{q}_2$（屏蔽主候选）采样第二提案 |
| + Residual Second Proposal | 3.52× | 4.73× | 4.76× | 4.57× | 改用残差分布 $q_2 = \widetilde{q}_2 \ominus q_1$，全基准稳步提速 |
| + Gating Mechanism（完整 LoopSpec） | **3.74×** | **4.85×** | **5.00×** | **4.71×** | 加入门控减少无效分叉，达到最高加速比 |

### 关键发现
- **浅层主提案 + 深层备提案形成高效互补**：附录 E 的 token 来源统计显示，在贪心解码下第一提案直接贡献了 91.59%–96.31%（`Raven-Llama-3.2`）和 86.57%–95.35%（`Ouro-1.4B`）的提交 token，第二提案进一步挽回了 3.50%–7.93% 与 3.74%–10.48% 的浅层拒收，使需要完全重启流水线的比例被压缩至 0.19%–0.48% 和 0.90%–2.95%。
- **随机采样下残差第二提案收益尤为突出**：在 `Ouro-2.6B-Thinking` 的 GSM8K 随机采样测试中，引入 $(1, 2)$ 双提案使 $\gamma$ 从 3.11 跃升至 3.54；在 `Raven-Llama-3.2` 消融中，残差分布与门控分别带来持续的墙钟加速。
- **门控显著压低有效批大小**：随机采样下 `Raven-Llama-3.2` 的门控开启率仅为 18.75%–27.10%（`Raven-OLMo-2-0425` 为 20.11%–40.40%），在 GSM8K 上将平均有效批大小从 43.75 降至 34.06（峰值 239 → 176），直接转化为实测墙钟提速。
- **$\gamma$ 高不必然等于墙钟最快**：$\gamma$ 只衡量串行循环步数的缩减，不计入前置层 $\mathcal{P}$ 与后置层 $\mathcal{C}$ 的开销。在 $\mathcal{P}$、$\mathcal{C}$ 较重的 `Raven` 模型上，过小的 $d_1$ 或更频繁的分叉会放大 $\mathcal{P}/\mathcal{C}$ 占比，解释了为何 `Raven-TinyLlama-3T` 上 $(2, 10)$ 在部分任务中 $\gamma$ 略低于 $(2, 8)$ 却获得更高的实测加速比（6.83× vs 6.81×）。

## 亮点与洞察
- **利用「同权重不同深度可合批」的自然契合**：标准 Transformer 各层权重不同，跨层流水线难以直接合批；而循环 Transformer 共享块 $\mathcal{B}$ 的特性使不同深度的 token 天然能在一次权重加载中并行前向，精准击中内存带宽瓶颈。
- **残差提案 + 门控的数学与系统双赢**：残差分布 $q_2 = \widetilde{q}_2 \ominus q_1$ 不仅在理论上让重启率上界与 $d_1$ 解耦（定理 1），而且与门控条件 $\widetilde{q}_2(\widetilde{x}^{(1)}) < q_1(\widetilde{x}^{(1)})$ 严丝合缝——开闸即自动保证 $q_2(\widetilde{x}^{(1)})=0$，省去掩码与重归一化步骤的同时避免无谓的分支树爆炸。
- **幂律 TV 衰减导出免网格搜索的闭式深度公式**：将经验观察抽象为 $\phi(r) = \beta r^{-\alpha}$ 后直接解析求解最优 $(d_1^\star, d_2^\star)$，并且理论预测与两套不同骨干的 `Raven` 实测最优配置高度一致，这一分析框架也可迁移至其他多级早退或渐进式精炼模型（如扩散语言模型或迭代推理头）的跳步深度规划。

## 局限与展望
- **聚焦单请求（batch size = 1）低并发场景**：所有主实验均在单 batch 下测试。当线上服务进入高并发大 batch 阶段、计算从内存带宽受限转向算力受限时，多分支并行带来的额外批大小（峰值仍可达 176–191）可能挤占算力并削弱加速收益。
- **闭式理论模型未计入 $\mathcal{P}/\mathcal{C}$ 层的额外开销**：定理 2 仅最小化共享块 $\mathcal{B}$ 的期望循环步数，忽略了 `Raven` 类模型中较重的前置/后置层开销以及分支 KV 显存占用；将 $\mathcal{P}/\mathcal{C}$ 耗时与显存预算纳入目标函数有望进一步提升实际墙钟最优性。
- **整数倍约束与多级扩展空间**：当前系统实现要求 $d_2$ 与 $R$ 为 $d_1$ 的整数倍以对齐批处理调度，且仅支持两级提案；未来可探索更灵活的异步调度、面向超深循环（如 $R \ge 64$）的三级提案，以及按输入难度动态自适应调整 $(d_1, d_2)$。

## 相关工作与启发
- **vs DFlash / EAGLE-3**：外部草稿模型需要额外数据与数万步训练（如 DFlash 需在 OpenR1-Math-220k 上训练 5 层草稿头）并占用额外显存；LoopSpec 完全免训练、无分布失配，且在循环 Transformer 上因充分利用共享权重复用，实测速度反超 DFlash 最高 1.7×，但仅适用于循环/共享权重架构。
- **vs SPEED**：SPEED 最早在循环共享解码器组上探索推测流水线，但依赖定制训练且仅支持贪心解码；LoopSpec 免训练，并通过残差第二提案与级联拒绝采样同时保证贪心与随机采样下的严格无损性。
- **vs LayerSkip / Draft & Verify**：二者针对标准非循环 LLM 通过跳层或早退生成草稿，通常仍按「先起草一段再批量验证」的串行节拍运行；LoopSpec 借助共享块把起草与验证彻底重叠在同一批前向中，实现了更细粒度的跨 token 流水线并行。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 精准抓住循环 Transformer 共享权重的硬件特性，将流水线自推测、门控残差提案与闭式深度理论有机统一。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 Ouro 与 Raven 两大家族 7 个模型、贪心与随机采样及 DFlash 对比，若补充多 batch 并发与显存开销评测会更完整。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、图示直观、数学推导严谨且工程细节（KV 管理与 CUDA Graph）交代透彻。
- 价值: ⭐⭐⭐⭐⭐ 免训练、无损、可直接在 SGLang 部署，为循环 Transformer 走向实际高效推理提供了标杆级方案。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] LT2: Linear-Time Looped Transformers](lt2_linear-time_looped_transformers.md)
- [\[ICLR 2027\] Variable-Width Transformers](variable-width_transformers.md)
- [\[ICLR 2027\] DEdit: Iterative Draft Editing for Speculative Decoding](dedit_iterative_draft_editing_for_speculative_decoding.md)
- [\[ICLR 2027\] LiLiCorr: Lightweight Likelihood Correlation of Parallel Drafts for Speculative Decoding](lilicorr_lightweight_likelihood_correlation_of_parallel_drafts_for_speculative_d.md)
- [\[AAAI 2027\] RIVET: Router-Informed, Verifier-Guided Expert Tailoring for MoE Self-Speculative Decoding](../../AAAI2027/llm_efficiency/rivet_router-informed_verifier-guided_expert_tailoring_for_moe_self-speculative_.md)

</div>

<!-- RELATED:END -->
