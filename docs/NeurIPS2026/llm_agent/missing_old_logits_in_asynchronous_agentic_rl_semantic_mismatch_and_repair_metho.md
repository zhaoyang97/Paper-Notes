---
title: >-
  [论文解读] Missing Old Logits in Asynchronous Agentic RL: Semantic Mismatch and Repair Methods for Off-Policy Correction
description: >-
  [NeurIPS 2026][LLM Agent][Asynchronous RL] 针对异构异步大语言模型智能体强化学习中因延迟更新与部分采样丢失历史训练侧 Logits（Missing Old Logits）导致解耦异策修正语义失效的问题，本文系统揭示了插值代理策略的重参数化本质，对比了三种精确恢复历史 Logits 的系统架构权衡，并提出了基于失配感知衰减与自动重置的轻量修订版 PPO-EWMA 算法。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "Asynchronous RL"
  - "Agentic RL"
  - "Off-Policy Correction"
  - "PPO"
  - "Training-Inference Discrepancy"
  - "Policy Staleness"
  - "PPO-EWMA"
  - "Old Logits Mismatch"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/missing_old_logits_in_asynchronous_agentic_rl_semantic_mismatch_and_repair_metho/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/missing_old_logits_in_asynchronous_agentic_rl_semantic_mismatch_and_repair_metho/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Missing Old Logits in Asynchronous Agentic RL: Semantic Mismatch and Repair Methods for Off-Policy Correction

**会议**: NeurIPS 2026  
**arXiv**: [2605.12070](https://arxiv.org/abs/2605.12070)  
**论文**: [https://arxiv.org/abs/2605.12070](https://arxiv.org/abs/2605.12070) [https://openreview.net/forum?id=xJMTeTnYj4](https://openreview.net/forum?id=xJMTeTnYj4)  
**代码**: 待确认  
**领域**: llm_agent  
**关键词**: Asynchronous RL, Agentic RL, Off-Policy Correction, PPO, Training-Inference Discrepancy, Policy Staleness, PPO-EWMA, Old Logits Mismatch  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/missing_old_logits_in_asynchronous_agentic_rl_semantic_mismatch_and_repair_metho/](https://papernotes.org/NeurIPS2026/llm_agent/missing_old_logits_in_asynchronous_agentic_rl_semantic_mismatch_and_repair_metho/)  

---

## 一句话总结
针对异构异步大语言模型智能体强化学习中因延迟更新与部分采样丢失历史训练侧 Logits（Missing Old Logits）导致解耦异策修正语义失效的问题，本文系统揭示了插值代理策略的重参数化本质，对比了三种精确恢复历史 Logits 的系统架构权衡，并提出了基于失配感知衰减与自动重置的轻量修订版 PPO-EWMA 算法。

## 研究背景与动机

在大语言模型（LLM）与智能体（Agent）的大规模强化学习训练中，近端策略优化（PPO）及其变体（如 GRPO）被广泛采用。然而，智能体长程交互任务（Multi-turn Agentic Tasks）需要高频与复杂环境交互，同步训练流水线受限于生成与训练的屏障同步，GPU 利用率极低。为了最大化硬件吞吐量，现代分布式智能体强化学习框架（如 Verl、HybridFlow、ROLL、SLIME 等）普遍采用计算与采样物理分离的异步架构：采样端部署在高度优化的高并发推理引擎（如 vLLM、SGLang）上，而梯度优化则运行于分布式训练引擎（如 Megatron-LM、FSDP）。

这种异构解耦系统带来了两个相互交织的分布偏移效应：
1. **训练-推理差异（Training-Inference Discrepancy）**：即使推理端与训练端名义上运行相同的参数版本，算子精度、张量并行通信、量化策略以及 MoE 路由实现上的数值计算差异，也会导致同一 token 在推理采样与训练前向传播中的概率发生偏差；
2. **策略陈旧度（Policy Staleness）**：由于异步采样队列排队、部分轨迹收集（Partial Rollout）跨越多个更新步以及 Actor 多步梯度更新，环境交互行为策略天然滞后于当前 Actor 优化策略。

理想情况下，总重要性采样比率应当严谨分解为两个语义独立的因子：
$$r(\theta) = \frac{\pi_\theta(y|x)}{\mu_{\text{old}}(y|x)} = r_d \cdot r_s, \quad r_d = \frac{\pi_{\text{old}}(y|x)}{\mu_{\text{old}}(y|x)}, \quad r_s = \frac{\pi_\theta(y|x)}{\pi_{\text{old}}(y|x)}$$
其中，$r_d$ 衡量同版本下的训练-推理数值一致性，应通过严格且对称的掩码（Masking）剔除数值异常 Token；而 $r_s$ 衡量策略陈旧更新幅度，通过符号相关的非对称 PPO-Clip 机制进行约束。

然而，在异步智能体 RL 的实际落地中，出现了一个致命的系统与算法断层——**旧 Logits 缺失（Missing Old Logits）**。在多轮交互与部分采样机制下，同一条轨迹生成时对应的历史训练侧策略 $\pi_{\text{old}}$ 可能早已在显存中被覆盖或丢弃。此时系统无法获得 $\pi_{\text{old}}(y|x)$，导致现有解耦修正算法被迫使用当前策略或粗糙插值策略充当代用基准，彻底破坏了解耦修正的数学与语义独立性，引发掩码与截断阈值恶性耦合乃至训练崩塌。

**核心 idea**：将异步智能体强化学习中的异策修正统一建模为“数值差异约束”与“陈旧度更新约束”的双重正交约束框架；证明传统插值代理策略本质仅是对总比率有效截断边界的重参数化；系统性权衡快照回溯、专属模型、中断同步三种精确旧 Logits 获取路线的硬件开销，并设计出结合陈旧窗口中心质心衰减与掩码崩溃自愈重置的修订版 PPO-EWMA 低开销近端近似策略。

## 方法详解

### 整体框架

整个异步智能体强化学习异策修正体系由环境采样层、系统调度与旧 Logits 恢复层、以及双约束异策优化层构成。其整体执行数据流与算法机制如下图所示：

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'fontSize': '13px' }, 'flowchart': { 'rankSpacing': 35, 'nodeSpacing': 25 }}}%%
flowchart TD
    subgraph RolloutStage ["采样端 (Inference Engine: vLLM / SGLang)"]
        A["智能体环境交互 (Prompt x, Action/Token y)"] --> B["生成采样概率 μ_old(y|x)"]
        B --> C["跨步部分采样队列 (Partial Rollouts, 跨越版本 v)"]
    end

    subgraph MismatchProblem ["核心痛点: 历史训练侧 Logits 缺失"]
        C --> D{"当前 Actor 版本 θ 已演进<br/>历史 π_old(y|x) 是否存在?"}
        D -- "缺失" --> E["语义失配: r_d 与 r_s 混叠, 掩码与截断互相干扰"]
    end

    subgraph SolutionPathways ["解决方案路线"]
        E --> F["路线一: 精确获取 π_old(y|x)"]
        E --> G["路线二: 低开销近似 (Revised PPO-EWMA)"]
        
        F --> F1["快照版本追踪 (Snapshot CPU Storage)"]
        F --> F2["专属模型并行计算 (Dedicated Old-Logit Model)"]
        F --> F3["中断采样现场计算 (Partial Rollout Interruption)"]
        
        G --> G1["陈旧感知衰减 β_prox ≈ W_stale / (W_stale + 2)"]
        G --> G2["掩码比率阈值监控 (ρ_t < τ 触发自愈重置)"]
    end

    subgraph OptimizationStage ["训练端双约束异策修正 (Dual-Constraint Actor Update)"]
        F1 & F2 & F3 --> H["精确构建比率: r_d = π_old / μ_old, r_s = π_θ / π_old"]
        G1 & G2 --> I["近似构建比率: r_d = π_prox / μ_old, r_s = π_θ / π_prox"]
        H & I --> J["对称掩码约束 M_[1/c, c](r_d) 过滤数值漂移"]
        H & I --> K["符号相关非对称截断 PPO-Clip(r_s, 1-ε, 1+ε)"]
        J & K --> L["掩码重要性采样梯度更新: MIS · r_t(θ) A_t ∇log π_θ"]
    end
```

### 关键设计

#### 1. 解耦修正的语义失配与插值代用策略的重参数化本质（Proposition 1）
标准解耦修正依赖于掩码重要性采样（Masked Importance Sampling, MIS）目标：
$$\text{MIS} = M_{[1/c, c]}(r_d) \left( \mathbb{I}\{A_t \ge 0\} \mathbb{I}\{r_s \le 1+\epsilon\} + \mathbb{I}\{A_t < 0\} \mathbb{I}\{r_s \ge 1-\epsilon\} \right)$$
其中 $M_{[1/c, c]}(r) = \mathbb{I}\{1/c \le r \le c\}$ 为对称区间截断。

在 $\pi_{\text{old}}$ 缺失时，许多现有框架采用概率空间插值构建代理策略 $\pi_{\text{prox}}$，如算术线性插值 $\pi_{\text{prox}} = \alpha \mu_{\text{old}} + (1-\alpha) \pi_\theta$ 或对数线性插值 $\log \tilde{\pi}_{\text{prox}} = \alpha \log \mu_{\text{old}} + (1-\alpha) \log \pi_\theta$（$\alpha \in (0, 1)$ 为行为策略权重）。

论文在 **命题 1 (Proposition 1)** 中给出了严格的理论剖析：对总重要性采样比率 $r_\theta = \pi_\theta / \mu_{\text{old}}$，无论采用算术插值还是对数线性插值，解耦比率上的截断与掩码均**退化为对单一总比率 $r_\theta$ 有效截断区间的代数重参数化**，并未引入任何独立于当前策略和采样策略的历史基准信息：
- **对数线性插值**：$r_d = r_\theta^{1-\alpha}$ 且 $r_s = r_\theta^\alpha$。此时掩码条件 $1-\epsilon_1 \le r_d \le 1+\epsilon_1$ 等价于 $(1-\epsilon_1)^{\frac{1}{1-\alpha}} \le r_\theta \le (1+\epsilon_1)^{\frac{1}{1-\alpha}}$；一阶泰勒展开下，有效阈值呈现缩放关系 $\epsilon_{1, \text{eff}} \approx \frac{\epsilon_1}{1-\alpha}$ 与 $\epsilon_{2, \text{eff}} \approx \frac{\epsilon_2}{\alpha}$。
- **算术插值**：$r_d = \alpha + (1-\alpha)r_\theta$，$r_s = \frac{r_\theta}{\alpha + (1-\alpha)r_\theta}$。一阶展开同样表现为有效截断半径的收缩与拉伸。
论文实验证实，在去掉插值后直接使用重参数化后的阈值截断单一大比率，其训练曲线与插值方法完全重合。这证明插值代用策略无法真正修复“旧 Logits 缺失”。

#### 2. 精确获取历史 Logits 的三种系统级实现路线
针对需要严格精确异策修正的高可靠场景，论文设计并对比了三种系统级架构：
- **快照版本追踪（Snapshot-based Version Tracking）**：在宿主机/CPU 内存中持久化保存每个更新版本的参数快照。当包含跨版本历史 Token 的采样数据到达 Actor 时，重新加载对应版本计算 $\pi_{\text{old}}$ 前向传播。该方案数学最纯粹，但面临极高的 CPU 内存占用（MoE 模型达 76.4 GB）和跨版本重载切换延迟（步均耗时剧增 95~178 秒）。
- **专属旧 Logits 模型（Dedicated Old-Logit Model）**：分配专门的模型实例或异构节点，完全专注于异步消费轨迹并计算 $\pi_{\text{old}}$ 前向推理，与执行梯度更新的主 Actor 流水线并行重叠（Overlap）。在 1:2 资源划分下可实现端到端训练耗时下降 6.8%，但需要额外切分宝贵的集群显卡资源。
- **部分采样中断同步（Synchronization via Partial Rollout Interruption）**：在 Actor 即将把参数从版本 $v$ 推进至 $v+1$ 之前，主动向 Rollout 节点发送中断信号返回部分采样片段；利用 Ray 调度释放推理 Placement 并临时切换至训练侧前向计算，利用原位驻留的 $v$ 版本参数一次性计算完毕旧 Logits，随后切回推理继续采样。该方案无需外部存储，但引入了全局同步气泡。

#### 3. 修订版 PPO-EWMA：基于陈旧感知衰减与自动重置的轻量近似策略
为了在无额外系统开销的前提下最大化保留解耦修正优势，论文提出了修订版 PPO-EWMA（Exponentially-Weighted Moving Average）。通过维护参数空间的指数移动平均：
$$\theta_{\text{prox}}^{(t)} = \frac{\sum_{k=0}^t \beta_{\text{prox}}^{t-k} \theta^{(k)}}{\sum_{k=0}^t \beta_{\text{prox}}^{t-k}}$$
论文做出了两项关键针对性改进：
- **陈旧感知衰减因子设计（Staleness-Aware Decay）**：传统 EWMA 常采用固定的较大衰减（如 $\beta=0.9$），导致参考策略严重滞后于异步采样队列。论文利用平稳极限下的质心（Center of Mass）分析：
  $$\text{COM}_{\text{prox}} = \frac{\sum_{k=0}^\infty k \beta_{\text{prox}}^k}{\sum_{k=0}^\infty \beta_{\text{prox}}^k} = \frac{\beta_{\text{prox}}}{1-\beta_{\text{prox}}}$$
  令质心精确对齐异步版本窗口宽度 $W_{\text{stale}}$ 的中点 $\frac{W_{\text{stale}}}{2}$，导出最优衰减率：
  $$\beta_{\text{prox}} \approx \frac{W_{\text{stale}}}{W_{\text{stale}} + 2}$$
  例如当版本延迟上界为 3~6 时，自适应选取 $\beta \in [0.6, 0.75]$，保证参考策略始终锚定在异步版本演进的中心。
- **训练-推理掩码自愈重置机制（Auto-Reset Mechanism）**：当参考策略由于历史累积偏移逐渐脱离最新采样分布时，训练-推理掩码留存率 $\rho_t$（通过差异过滤与截断后存活的 Token 比例）会骤降。论文引入动态熔断重置：
  $$\text{若 } \rho_t < \tau \quad (\text{默认 } \tau = 0.9), \quad \text{则执行 } \theta_{\text{prox}}^{(t)} \leftarrow \theta^{(t)}$$
  该机制在全训练周期仅触发 2~3 次，便能彻底消除长记忆引起的后期掩码崩溃（从原本退化至 <2% 恢复至正常区间）。

### 损失函数 / 训练策略

基于修订版 PPO-EWMA 的最终优化目标采用掩码重要性采样代理损失：
$$\ell_{\text{MIS}}(\theta) = \mathbb{E}_t \left[ \text{MIS} \cdot r_t(\theta) A_t \right]$$
其中梯度形式为：
$$\mathbf{g} = \mathbb{E}_t \left[ \text{MIS} \cdot r_t(\theta) A_t \nabla_\theta \log \pi_\theta(y_t | x, y_{<t}) \right]$$
解耦比率分别定义为：
$$r_d = \frac{\pi_{\text{prox}}(y_t|x, y_{<t})}{\mu_{\text{old}}(y_t|x, y_{<t})}, \quad r_s = \frac{\pi_\theta(y_t|x, y_{<t})}{\pi_{\text{prox}}(y_t|x, y_{<t})}$$
掩码判据采用联合约束：
$$\text{MIS} = \mathbb{I}\left\{ \frac{1}{c} \le r_d \le c \right\} \cdot \left( \mathbb{I}\{A_t \ge 0\} \mathbb{I}\{r_s \le 1+\epsilon\} + \mathbb{I}\{A_t < 0\} \mathbb{I}\{r_s \ge 1-\epsilon\} \right)$$
在工程实现中，基础框架采用开源 Agentic RL 库 ROLL，版本延迟上限严格控制为 3。

---

## 实验关键数据

实验评测在包含密集模型 **Qwen3-4B** 和稀疏混合专家模型 **Qwen3-30B-A3B** 两个代表性基座上进行。评测基准选用两套权威长程多轮 Agentic RL 测试集：
1. **$\tau^2$-Bench**：涵盖 Retail（零售）、Airline（航空）、Telecom（电信）领域；
2. **VitaBench**：涵盖 In-store（店内交互）与 Delivery（外卖派送）高交互难度环境。

### 1. 核心基准评测结果（主实验）

下表完整对比了理想上限 Snapshot†、基线 Decoupled PPO、Linear_prox 以及本文提出的实用方法 PPO-EWMA 在各领域上的表现：

| 模型基座 | 算法方法 | $\tau^2$-Bench Retail (avg@4 / pass@4) | $\tau^2$-Bench Airline (avg@4 / pass@4) | $\tau^2$-Bench Telecom (avg@2 / pass@2) | VitaBench In-store (avg@2 / pass@2) | VitaBench Delivery (avg@2 / pass@2) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-4B** (Dense) | Decoupled PPO | 63.96 / 88.60 | 53.50 / 72.00 | 40.00 / 50.00 | 19.83 / 37.00 | 19.56 / 33.00 |
| | Linear_prox | 64.40 / 86.84 | 54.00 / 72.00 | 37.50 / 50.00 | 22.37 / 40.00 | 19.10 / 28.00 |
| | **PPO-EWMA (Ours)** | **65.72** / **90.35** | **54.00** / **74.00** | **42.50** / **52.50** | **25.00** / **50.00** | **25.88** / **39.00** |
| | *Snapshot† (Oracle)* | *66.23 / 89.47* | *56.00 / 76.00* | *42.50 / 52.50* | *28.89 / 47.00* | *27.33 / 42.00* |
| **Qwen3-30B-A3B** (MoE) | Decoupled PPO | 65.43 / 89.47 | 57.00 / 76.00 | 44.75 / 55.00 | 18.28 / 32.00 | 25.88 / 39.00 |
| | Linear_prox | 65.80 / 87.70 | 53.50 / 74.00 | 44.00 / 55.00 | 31.47 / 47.00 | 20.74 / 33.00 |
| | **PPO-EWMA (Ours)** | **67.82** / **92.10** | **60.00** / **82.00** | **45.00** / **57.50** | **33.41** / **48.00** | **28.49** / **43.00** |
| | *Snapshot† (Oracle)* | *69.70 / 92.10* | *59.00 / 80.00* | *45.00 / 57.50* | *34.62 / 50.00* | *30.74 / 45.00* |

**核心发现**：
- PPO-EWMA 在两个模型规模、全部 5 个场景中全面超越了现有的 Decoupled PPO 和 Linear_prox；
- 在 VitaBench In-store 复杂任务中，Qwen3-4B 的 pass@2 从 37.00% 跃升至 50.00%（+13.00%），Qwen3-30B-A3B 的 pass@2 从 32.00% 跃升至 48.00%（+16.00%）；
- PPO-EWMA 的效果高度逼近甚至在部分指标上超越了依赖真实精确历史快照的 Snapshot† 理想基准。

### 2. 系统开销评测与消融分析

下表记录了精确快照恢复、专属模型流水线并行与 PPO-EWMA 之间的真实物理资源与时间开销：

| 评估维度 | 评测细项 | Qwen3-4B | Qwen3-30B-A3B (MoE) |
| :--- | :--- | :---: | :---: |
| **Snapshot 硬件开销** | 单快照体积 (GB) | 8.04 GB | 15.29 GB |
| | 常驻快照最大内存占用 (5 Snapshots) | 40.22 GB | **76.43 GB** |
| | 单步快照保存耗时 / 加载耗时 / 恢复耗时 | 3.95s / 7.11s / 3.01s | 6.07s / 14.22s / 5.66s |
| | 历史版本前向传播计算耗时 (Historical Forward) | 45.05s | **147.18s** |
| | **单步总增加开销 (Total Extra Time / Step)** | **95.20s** | **178.22s** |
| **Dedicated Model 资源切分** | 1:2 资源划分 (Old-logit 243s, Update 272s, Overlap 284s) | 训练耗时降低 **-6.8%** | 需额外卡池支持 |
| | 1:3 资源划分 (Old-logit 243s, Update 206s, Overlap 254s) | 瓶颈转移，耗时增加 **+7.17%** | 出现计算饥饿 |
| **PPO-EWMA 真实系统开销** | 额外宿主机 CPU 存储占用 | **7.9 GB** | **15.2 GB** (仅单一平滑参数) |
| | 单步额外时间消耗 | **8s** | **34s** (极低开销) |

在消融实验中：
- **衰减率影响**：$\beta=0.9$ 导致参考策略严重陈旧化，最终步 Train-Infer 掩码留存率跌入 0% 导致训练彻底停止；$\beta=0.5$ 内存自适应快但缺乏近端约束；理论质心推导值 $\beta=0.75$ 在前期任务成功率提升最快；
- **自愈重置有效性**：在 $\beta=0.75$ 下若不加重置，后期掩码留存率暴跌至 2% 以下；引入 $\tau=0.9$ 自动重置后，仅触发 3 次重置操作即维持全程 >90% 活跃 Token，并平稳收敛至最高性能。

---

## 亮点与洞察

1. **揭示异策修正的“双重语义正交性”**：澄清了传统单值 PPO-Clip 无法兼顾异构系统的本质原因——数值一致性过滤（Training-Inference Discrepancy）必须是对称且以 1 为中心的硬过滤；而策略陈旧度控制（Policy Staleness）依赖于符号敏感的非对称方向截断。混用同一比率或共享单一阈值会导致过早筛选掉有效梯度或引入严重噪声崩溃。
2. **揭开插值策略的理论迷思（Proposition 1）**：当前学术界与工业界广泛使用的概率插值或对数线性插值，被严谨证明为只是对原始比率有效区间的代数变换，并未真正填补历史信息的空缺。这为后续算法设计排除了“虚假有效性”的误区。
3. **架构与算法权衡的系统性标杆**：首次完整给出了分布式 Agentic RL 中针对历史 Logits 缺失的工程全景图，量化了 Snapshot 对大模型（尤其 MoE）造成的显存/内存毁灭性膨胀（步均增加 178 秒），确立了 PPO-EWMA 作为兼顾理论优雅性与工业落地实用性的最佳折衷方案。

---

## 局限性 / 可改进方向

1. **千亿级超大模型泛化性待验证**：当前实验集中在 4B 密集模型与 30B（激活 3B）的 MoE 模型上，尚未在数百甚至数千亿参数规模的超级智能体基座上进行端到端验证，超大集群下的路由漂移与通信拓扑可能呈现更复杂的动态。
2. **极度非平稳异步延迟下的代用脆弱性**：PPO-EWMA 仍是一种参数空间的平滑近端代用方案，而非精确重建 $\pi_{\text{old}}$。当智能体环境跨步延迟极度不平稳（如某些长任务版本间隔骤增至数十步）时，简单的标量自适应衰减与重置可能无法完全消除分布偏移。
3. **未结合通信压缩与量化缓存**：对于精确恢复路线中的 Snapshot，未来可进一步探索量化快照存储（如 4-bit/8-bit 参数或低秩增量 LoRA 差分记录），以压缩快照跨节点恢复的带宽与显存开销。

---

## 评分
- 新颖性: 4.5 / 5.0
- 实验充分度: 4.5 / 5.0
- 写作质量: 4.5 / 5.0
- 价值: 4.5 / 5.0

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Missing Old Logits in Asynchronous Agentic RL: Semantic Mismatch and Repair](https://papernotes.org/NeurIPS2026/llm_agent/missing_old_logits_in_asynchronous_agentic_rl_semantic_mismatch_and_repair_/)
- [\[NeurIPS 2026\] Learning Agentic Policy from Action Guidance](https://papernotes.org/NeurIPS2026/llm_agent/learning_agentic_policy_from_action_guidance/)
- [\[NeurIPS 2026\] Closing the Reflection Gap: A Free Calibration Bonus for Agentic RL](https://papernotes.org/NeurIPS2026/llm_agent/closing_the_reflection_gap_a_free_calibration_bonus_for_agentic_rl/)
- [\[NeurIPS 2026\] Autoregressive Diffusion World Models for Off-Policy Evaluation of LLM Agents](https://papernotes.org/NeurIPS2026/llm_agent/autoregressive_diffusion_world_models_for_off_policy_evaluation_of_llm_agents/)
- [\[NeurIPS 2026\] FlashEvolve: Accelerating Agent Evolution with Asynchronous Stage Orchestration](https://papernotes.org/NeurIPS2026/llm_agent/flashevolve_accelerating_agent_self_evolution_with_asynchronous_stage_orchestrat/)

</div>

<!-- RELATED:END -->
