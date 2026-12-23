---
title: >-
  [论文解读] DivOPD: Spread Wide, Look Close for Asynchronous On-Policy Distillation of Multi-turn Agents
description: >-
  [ICLR 2027][LLM Agent][在策略蒸馏] 针对异步多轮智能体在策略蒸馏中“按到达顺序组批导致少数长轨迹垄断训练槽位、大量有效轨迹过期浪费”的问题，本文提出训练端批次构建方法 DivOPD，在不改动单轮损失与优化器的前提下过滤无效轮次、按轨迹先铺开覆盖再聚焦高分歧轮次，在三个基准六个设置上将平均峰值成功率从 77.4% 提升至 84.4%，并带来 1.84× 训练 token 加速与 1.87× 训练端 GPU 加速（加入有界教师恢复后末五轮平均成功率进一步升至 82.4%）。
tags:
  - "ICLR 2027"
  - "LLM Agent"
  - "在策略蒸馏"
  - "异步多轮智能体"
  - "批次构建"
  - "轨迹覆盖"
  - "教师介入恢复"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_agent/divopd_spread_wide_look_close_for_asynchronous_on-policy_distillation_of_multi-t/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_agent/divopd_spread_wide_look_close_for_asynchronous_on-policy_distillation_of_multi-t/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# DivOPD: Spread Wide, Look Close for Asynchronous On-Policy Distillation of Multi-turn Agents

**会议**: ICLR 2027  
**arXiv**: [2609.34838](https://arxiv.org/abs/2609.34838)  
**OpenReview**: [https://openreview.net/forum?id=UVPZsieErl](https://openreview.net/forum?id=UVPZsieErl)  
**代码**: [https://github.com/HanyangWang0418-oss/DivOPD](https://github.com/HanyangWang0418-oss/DivOPD)  
**领域**: LLM Agent  
**关键词**: 在策略蒸馏, 异步多轮智能体, 批次构建, 轨迹覆盖, 教师介入恢复  
**网页版**: [https://papernotes.org/ICLR2027/llm_agent/divopd_spread_wide_look_close_for_asynchronous_on-policy_distillation_of_multi-t/](https://papernotes.org/ICLR2027/llm_agent/divopd_spread_wide_look_close_for_asynchronous_on-policy_distillation_of_multi-t/)  

## 一句话总结
针对异步多轮智能体在策略蒸馏中“按到达顺序组批导致少数长轨迹垄断训练槽位、大量有效轨迹过期浪费”的问题，本文提出训练端批次构建方法 DivOPD，在不改动单轮损失与优化器的前提下过滤无效轮次、按轨迹先铺开覆盖再聚焦高分歧轮次，在三个基准六个设置上将平均峰值成功率从 77.4% 提升至 84.4%，并带来 1.84× 训练 token 加速与 1.87× 训练端 GPU 加速（加入有界教师恢复后末五轮平均成功率进一步升至 82.4%）。

## 研究背景与动机
在策略蒸馏（On-Policy Distillation, OPD）让学生智能体在真实环境交互中自主生成轨迹，再由冻结教师对学生实际访问的状态给出 token 级打分，天然契合多轮智能体后训练并缓解暴露偏差。随着长程推理与工具调用轨迹耗时差异拉大，大规模训练普遍转向异步探索-训练架构：探索器持续产出变长轨迹并写入队列，训练器周期性同步权重并淘汰超过策略版本滞后上限的旧轮次。然而，异步执行虽消除了同步屏障，却在训练端引入了被忽视的配额分配难题——与单轮问答样本相互独立不同，多轮智能体的轮次以强相关、变长的轨迹为单位成批涌入队列，而标准 OPD 仍将轨迹拍平为单轮行并严格按到达顺序填满固定批次。

这种拍平式按序读取在有限过期窗口下会引发严重的经验浪费。作者的训练日志审计显示，标准 OPD 每个批次平均仅覆盖 3.9–8.3 条有效轨迹，单条最长轨迹就占去 24%–40% 的批次 token；在 ALFWorld 和 WebShop 上，5.0%–27.8% 的槽位被没有有效教师打分的“死行”占满；共享缓冲区回放更表明，49%–59% 的有效轨迹直到过期也从未进入过一次梯度更新。现有的智能体 OPD 改进（如 TCOD、TurnOPD、Guided-OPD 等）多在探索侧调节轨迹深度或改造打分，异步 OPD 工作（如 AsyncOPD、Open-MOPD）则聚焦样本新鲜度校正或跨领域配比，均未解决“如何在队列中将固定批次预算分配给相互竞争的变长多轮轨迹”这一训练端核心矛盾。

本文的切入角度是把训练端组批从“对单轮样本的平铺采样”重塑为“面向易过期、强相关轨迹的在线配额分配”，复用已缓存的师生对数概率而不引入额外前向计算或新损失函数。**核心 idea：提出两阶段解耦的训练端批次构建器 DivOPD——先用有效性门控剔除死行，再通过轨迹优先的首轮上限把批次预算铺开到更多等待轨迹，随后在各轨迹配额内按累积师生分歧度挑选最具信息量的轮次；对持续无进展的轨迹则辅以可选的有界教师恢复（DivOPD++R）帮助学生脱困。**

## 方法详解

### 整体框架
DivOPD 仅作用于异步 OPD 训练器从经验队列消费样本的环节，不改动探索器的轨迹生成、单轮蒸馏损失或优化器。每次更新前，采样器先按最大策略滞后 $\delta$ 清理过期轮次，将上次未选中的待处理轮次与队列新到达轮次合并为规模不超过 $cB$ 的候选池，再依次通过有效性门控、轨迹优先覆盖与轨迹内分歧聚焦三个阶段组装出 $B$ 条有效轮次送入标准 OPD 更新；针对反复卡死的轨迹，可选扩展 DivOPD++R 在探索侧引入短暂的教师接管以产生新状态。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["异步经验队列 + 待处理轮次<br/>合并为 cB 候选池并清除过期行"] --> B["有效性门控<br/>剔除截断提示与无教师打分的死行"]
    B --> C["轨迹优先覆盖<br/>按轨迹分组、最久等待优先、首轮上限 k"]
    C --> D["轨迹内分歧聚焦<br/>按累积师生分歧 s(u) 降序选轮"]
    D --> E["输出 B 条有效轮次<br/>送入标准 OPD 损失更新"]
    D -.->|未选中有效轮次暂存至多 W 步| A
    F["探索侧连续 p 轮无进展"] -->|可选扩展 ++R| G["有界教师恢复<br/>教师接管至多 m 轮后交还学生"]
    G -->|学生后续轮次入队| A
```

### 关键设计

**1. 有效性门控：在组批前彻底剔除无监督信号的死行**

标准 OPD 损失对批次内所有 $B$ 行取平均，但部分响应因提示词超长被截断或掩码对齐失败而没有任何有效教师打分 token；这类死行梯度为零却仍留在分母中，不仅浪费宝贵的批次槽位，还会稀释有效梯度并增大方差。有效性门控在进入轨迹分配前直接检查每条轮次的提示完整性、token 序列、教师对数概率以及动作掩码与教师有效掩码的交集，只要有效打分位置为空便永久丢弃，因为等待更新并不会让缺失的教师监督恢复。在四份 ALFWorld 回放缓冲区的审计中，被拦截的行全部来自失败轨迹中提示被截断的轮次；清除这些死行相当于将有效批次规模从受稀释的 $(1-d)B$ 恢复回完整的 $B$。

**2. 轨迹优先覆盖：用首轮配额上限打破长轨迹对批次的垄断**

多轮轨迹的轮次成组到达队列，按到达顺序读取时，一条长轨迹很容易一次吃掉十几个槽位，迫使后到的有效轨迹在等待中过期。DivOPD 将通过门控的有效轮次按轨迹 ID 分组，并按各组首次进入候选池的时间从旧到新排序。首轮扫描依次访问等待最久的轨迹，每条轨迹最多贡献 $k$ 条轮次；只要候选池中有效轨迹充足，就能确保单批次至少覆盖 $\lceil B/k \rceil$ 条不同轨迹（例如 $B=64, k=4$ 时至少覆盖 16 条）。若首轮扫描尚未填满 $B$ 个槽位，后续轮次逐步将单轨迹上限加一并继续补齐，因此 $k$ 约束的是“首轮覆盖门槛”而非死板的硬截断。未被选中的有效轮次会留在待处理池中最多保留 $W$ 次更新（且不超过最大策略滞后 $\delta$），使更多轨迹在过期前获得参与梯度的机会，从按轮次均匀采样转向更接近按轨迹均匀的覆盖。

**3. 轨迹内分歧聚焦：复用缓存对数概率定位高信息量决策轮**

轨迹优先覆盖决定了每条轨迹分到多少槽位，但轨迹内部并非每一轮交互都同等重要——后期重复试错往往不如早期关键分叉点有学习价值。DivOPD 在每条轨迹内部按累积师生分歧度对有效轮次降序排列，优先填入该轨迹获配的槽位：

$$s(u) = \sum_{i \in V_u} \left[ \log \pi_{\theta_{v(u)}}(y_i \mid h_{u,<i}) - \log \pi_{\phi}(y_i \mid h_{u,<i}) \right]$$

其中 $V_u$ 是轮次 $u$ 中同时属于学生响应且拥有有效教师打分的 token 集合，$\theta_{v(u)}$ 为生成该轮时的学生策略版本，$\phi$ 为冻结教师。该指标直接复用探索阶段已缓存的师生对数概率，不增加任何 GPU 前向推理；当响应掩码完整时，其期望对应生成策略处的序列级逆向 KL 散度。它同时刻画了单位 token 分歧与有效长度，且仅在单轨迹内部排序，既不会抢占其他轨迹的配额，也不会在损失中额外引入长度加权。离线滞后检验表明，在两步策略版本滞后窗口内，缓存分数与当前模型重算分数的 Spearman 相关系数高达 0.984–0.997，轨迹内 top-$k$ 选中重叠率达 93.5%–99.6%，说明缓存排序足够稳健。

**4. 有界教师恢复：面向无进展轨迹的可选探索侧脱困扩展**

当学生智能体在环境中陷入无效动作或状态不变的重复循环时，单纯在已有轮次里做批次筛选无法创造新的有效状态。为此，可选扩展 DivOPD++R 在探索阶段监测轨迹进展：若学生连续 $p$ 轮出现非法动作或可选动作集未变化的重复动作，则短暂交由教师接管执行至多 $m$ 轮，再将控制权交还学生继续交互。教师接管产生的动作轮次不计入蒸馏损失，仅用于把学生带出局部死胡同；学生恢复掌控后的后续轮次照常进入 DivOPD 批次构建器，且评测阶段完全关闭该机制，保持纯学生推理。

### 损失函数 / 训练策略
DivOPD 完全沿用标准 OPD 的单轮目标函数与优化器，不引入重要性采样权重、熵正则、KL 惩罚或 critic 模型。对批次内第 $t$ 条轮次的第 $i$ 个有效 token，停止梯度的优势项定义为：

$$A_{t,i} = \beta \, \operatorname{sg}\!\left[\log \pi_{\phi}(y_{t,i} \mid h_{t,<i}) - \log \pi_{\theta_{\mathrm{old}}}(y_{t,i} \mid h_{t,<i})\right], \qquad i \in V_t$$

其中 $\theta_{\mathrm{old}}$ 为当前更新前重新计算的训练器快照（而非旧生成策略），单批次仅执行一次优化步，因此 PPO 比率恒为 1 且裁剪不激活；损失先在每行有效 token 内取均值，再对全部 $N=B$ 行取均值（seq-mean-token-mean），蒸馏系数 $\beta=1$ 且行权重恒为 1。作者通过引理指出，虽然单轮损失未变，但门控、覆盖与聚焦通过改变样本入选概率改变了期望批次梯度。核心共享超参固定为：批次大小 $B=64$，候选池倍率 $c=4$（最多 256 条轮次），最大策略滞后 $\delta=2$ 个版本，最大待处理轮龄 $W=8$ 次更新，首轮单轨迹上限 $k$ 为 4 或 5（ALFWorld 1.7B/4B 与 WebShop 7B、ScienceWorld 1.5B 为 4，WebShop 3B 与 ScienceWorld 3B 为 5）；优化器采用 AdamW，学习率恒定 $10^{-6}$、权重衰减 $0.01$、梯度范数裁剪 $1.0$，训练端统一使用 2 张 GPU。

## 实验关键数据

### 主实验
实验在 ALFWorld（教师 GiGPO-Qwen2.5-7B，SR 87.86%）、WebShop（教师 GiGPO-Qwen2.5-7B，SR 85.94%）和 ScienceWorld（教师 Embodied-Planner-R1，SR 93.75%，训练与评测任务类型完全互斥）三个模拟智能体基准上覆盖六组师生配置。评测指标包括峰值成功率（Peak）、末五次评测平均成功率（Final-5），以及首次达到环境目标成功率 $\tau$ 所需的训练 token 加速比（Tok.）和训练端 GPU 小时加速比（GPU，相对 Vanilla OPD，越大越好；`–` 表示未达到 $\tau$）。

| 环境与学生模型（$\tau$） | 方法 | Peak (%)↑ | Final-5 (%)↑ | Tok.↑ | GPU↑ |
|---|---|---|---|---|---|
| ALFWorld Qwen3-1.7B（70） | Vanilla OPD | 77.86 | 74.00 ± 3.18 | 1.00× | 1.00× |
| ALFWorld Qwen3-1.7B（70） | TCOD-F2B | 72.86 | 68.43 ± 3.09 | 1.62× | 1.63× |
| ALFWorld Qwen3-1.7B（70） | TurnOPD | 78.57 | 75.71 ± 2.72 | 1.77× | 1.76× |
| ALFWorld Qwen3-1.7B（70） | DivOPD-base | 74.29 | 72.86 ± 1.43 | 1.35× | 1.35× |
| ALFWorld Qwen3-1.7B（70） | DivOPD | 79.29 | 71.86 ± 7.29 | 2.05× | 2.07× |
| ALFWorld Qwen3-1.7B（70） | DivOPD++R | **82.86** | **78.29 ± 1.20** | **2.17×** | **2.19×** |
| ALFWorld Qwen3-4B（80） | Vanilla OPD | 86.43 | 84.57 ± 1.48 | 1.00× | 1.00× |
| ALFWorld Qwen3-4B（80） | TCOD-F2B | 87.14 | 83.00 ± 1.28 | 1.49× | 1.51× |
| ALFWorld Qwen3-4B（80） | TurnOPD | 87.14 | 86.43 ± 0.51 | 1.57× | 1.59× |
| ALFWorld Qwen3-4B（80） | DivOPD-base | **92.14** | 88.86 ± 2.29 | 1.27× | 1.27× |
| ALFWorld Qwen3-4B（80） | DivOPD | 91.43 | 88.00 ± 2.74 | **1.92×** | **1.94×** |
| ALFWorld Qwen3-4B（80） | DivOPD++R | **92.14** | **89.00 ± 2.51** | 1.90× | 1.91× |
| WebShop Qwen2.5-3B（60） | Vanilla OPD | 60.94 | 43.44 ± 13.02 | 1.00× | 1.00× |
| WebShop Qwen2.5-3B（60） | TCOD-F2B | 67.19 | 61.72 ± 4.42 | 1.64× | 1.64× |
| WebShop Qwen2.5-3B（60） | TurnOPD | 68.75 | 58.59 ± 8.80 | 1.86× | 1.84× |
| WebShop Qwen2.5-3B（60） | DivOPD-base | 78.12 | 73.12 ± 4.64 | 1.88× | 1.88× |
| WebShop Qwen2.5-3B（60） | DivOPD | 78.12 | 67.81 ± 3.96 | 2.22× | 2.22× |
| WebShop Qwen2.5-3B（60） | DivOPD++R | **79.69** | **76.41 ± 4.04** | **2.60×** | **2.61×** |
| WebShop Qwen2.5-7B（85） | Vanilla OPD | 87.50 | 82.50 ± 3.11 | 1.00× | 1.00× |
| WebShop Qwen2.5-7B（85） | TCOD-F2B | 89.06 | 83.59 ± 3.79 | 1.27× | 1.40× |
| WebShop Qwen2.5-7B（85） | TurnOPD | 89.84 | 85.94 ± 2.47 | 1.30× | 1.41× |
| WebShop Qwen2.5-7B（85） | DivOPD-base | 88.28 | 78.44 ± 4.37 | 1.11× | 1.22× |
| WebShop Qwen2.5-7B（85） | DivOPD | **90.62** | 82.66 ± 5.25 | **1.77×** | **1.92×** |
| WebShop Qwen2.5-7B（85） | DivOPD++R | 89.84 | **88.28 ± 2.71** | 1.52× | 1.67× |
| ScienceWorld Qwen2.5-1.5B（65） | Vanilla OPD | 66.02 | 63.75 ± 2.49 | 1.00× | 1.00× |
| ScienceWorld Qwen2.5-1.5B（65） | TCOD-F2B | 71.88 | 66.33 ± 3.77 | 1.21× | 1.27× |
| ScienceWorld Qwen2.5-1.5B（65） | TurnOPD | 71.48 | 68.75 ± 3.65 | 1.49× | 1.54× |
| ScienceWorld Qwen2.5-1.5B（65） | DivOPD-base | 70.31 | 67.50 ± 2.20 | 1.00× | 0.99× |
| ScienceWorld Qwen2.5-1.5B（65） | DivOPD | **78.91** | 76.09 ± 2.23 | **1.54×** | **1.54×** |
| ScienceWorld Qwen2.5-1.5B（65） | DivOPD++R | 78.12 | **77.42 ± 0.75** | 1.29× | 1.30× |
| ScienceWorld Qwen2.5-3B（85） | Vanilla OPD | 85.55 | 80.78 ± 4.09 | 1.00× | 1.00× |
| ScienceWorld Qwen2.5-3B（85） | TCOD-F2B | 87.89 | 83.98 ± 2.58 | 1.21× | 1.20× |
| ScienceWorld Qwen2.5-3B（85） | TurnOPD | 83.20 | 80.86 ± 2.72 | – | – |
| ScienceWorld Qwen2.5-3B（85） | DivOPD-base | 86.72 | 82.66 ± 1.50 | 1.00× | 0.99× |
| ScienceWorld Qwen2.5-3B（85） | DivOPD | 88.28 | **85.47 ± 2.49** | **1.62×** | **1.63×** |
| ScienceWorld Qwen2.5-3B（85） | DivOPD++R | **90.23** | 85.08 ± 2.92 | 1.03× | 1.07× |

跨六个设置汇总，DivOPD 将平均峰值成功率从 77.4% 提至 84.4%，末五次平均成功率从 71.5% 提至 78.6%，达到目标 $\tau$ 的几何平均加速比为 1.84×（训练 token）与 1.87×（训练端 GPU 时间）。DivOPD++R 进一步把末五次均值推升至 82.4%，并维持约 1.7× 的训练端 GPU 加速（不含探索侧教师生成开销）。在相同更新预算的无目标 nAUC 对比中，DivOPD 也在六个设置中的五个超过 Vanilla OPD。

### 消融实验
为剥离“候选池扩大”“首轮覆盖上限 $k$”与“轨迹内聚焦”各自的贡献，作者在完全一致的候选池规模（$cB=256$）、门控、最久等待排序、待处理机制与轨迹内均匀采样条件下，对比有限上限（DivOPD-base）与无上限控制组（$k=\infty$）；同时在 ALFWorld 1.7B 上改变探索器并发负载测试队列压力的影响。

| 控制消融（固定候选访问与均匀采轮） | ALF 1.7B Peak / Final-5 | ALF 4B Peak / Final-5 | WS 3B Peak / Final-5 | WS 7B Peak / Final-5 | SciW 1.5B Peak / Final-5 | SciW 3B Peak / Final-5 |
|---|---|---|---|---|---|---|
| $k=\infty$（无首轮上限） | 73.57 / 65.14 | 90.00 / 87.71 | 75.00 / 65.47 | 87.62 / **81.09** | 67.97 / 62.89 | 83.33 / 80.67 |
| 有限 $k$（DivOPD-base） | **74.29** / **72.86** | **92.14** / **88.86** | **78.12** / **73.12** | **88.28** / 78.44 | **70.31** / **67.50** | **86.72** / **82.66** |

| 异步生产负载压力测试（ALFWorld 1.7B, 150 步） | 读取策略 | Rollout bs | 到达/消费比 | Final SR (%)↑ | nAUC@150 (%)↑ | 过期行数↓ |
|---|---|---|---|---|---|---|
| 低负载（Low） | Vanilla OPD | 2 | 0.77 | **52.1** | 25.0 | 240 |
| 低负载（Low） | DivOPD-base | 2 | 0.55 | 52.0 | **25.4** | **53** |
| 中负载（Medium） | Vanilla OPD | 6 | 1.35 | 53.6 | 25.3 | 8,035 |
| 中负载（Medium） | DivOPD-base | 6 | 0.88 | **56.5** | **26.0** | **4,237** |
| 高负载（High） | Vanilla OPD | 16 | 2.27 | 49.3 | 26.9 | 30,175 |
| 高负载（High） | DivOPD-base | 16 | 0.89 | **59.3** | **27.8** | **9,766** |

### 关键发现
- **覆盖与聚焦分工明确**：固定候选访问时，有限首轮上限 $k$ 在全部六个设置上提升峰值成功率（均值 +2.1 个百分点）并在五个设置上提升 Final-5（均值 +3.4 个百分点），共享缓冲区回放中从未被选中的有效轨迹比例从 49%–59% 降至 7%–14%；在此基础上叠加轨迹内聚焦，峰值成功率再涨 2.8 个百分点，且在全部六个设置上相对 DivOPD-base 额外提速 1.38×–1.60×，主要因为聚焦挑出了更早期、梯度范数占比更高的分歧决策轮（在全部 24 次审计更新中都提高了选中梯度在候选池平均梯度上的投影）。
- **异步生产过载越严重，收益越大**：低负载（到达/消费比 < 1）下 DivOPD-base 与 Vanilla OPD 末期成功率基本打平（52.0% vs 52.1%）；当探索器并发拉高至中、高负载时，DivOPD-base 的末期成功率分别高出 2.9 和 10.0 个百分点，同时把过期废弃行数砍掉一半以上（高负载从 30,175 降至 9,766），精准印证了“队列供大于求时的在线配额分配”定位。
- **训练端加速不等于端到端墙钟加速，且上限 $k$ 具敏感性**：尽管训练端 GPU 几何平均加速达 1.87×，但包含经验读取的训练循环墙钟几何平均加速仅 1.14×（WebShop 3B 与 7B 甚至为 0.99× 和 0.83×），原因是单步训练变快后，探索生成与数据读取成为新瓶颈；此外在 $k \in \{3,4,5,6\}$ 扫描中，同一设置内峰值成功率波动可达 7.9 个百分点（如 ALFWorld 1.7B 在 $k=3$ 时达 87.14%，高于默认 $k=4$ 的 79.29%），说明 $k$ 需随环境轨迹长度特征选择。

## 亮点与洞察
- **把“数据队列消费”提升为算法层一等公民**：多数异步 RL/OPD 工作把经验队列当成中性的系统管道，本文用详实的日志审计证明按序组批会浪费近半有效轨迹，并证明只改训练端选样规则就能在不碰损失函数和模型结构的情况下撬动 7 个百分点的峰值提升。
- **零额外前向开销的两阶段解耦设计**：先“铺广”（轨迹上限 $k$ 控覆盖）再“看细”（缓存累积逆向 KL 控轮次），两个旋钮正交清晰，且离线滞后审计验证了两步版本滞后下缓存排序几乎不失真，这种“先按实体限流、再在实体内按缓存信息量排序”的思路可直接迁移到异步多轮 GRPO/PPO 训练、代码修复与工具调用长轨迹筛选等场景。
- **对效率边界的诚实拆解**：论文没有把训练端 token/GPU 加速混同为全系统加速，而是明确拆出训练 token、训练 GPU、墙钟时间以及探索侧“每训练 1 个 token 实际打分了 2.44 个教师 token”的冗余开销，为后续异步系统的瓶颈定位提供了清晰基准。

## 局限与展望
- **评测范围与模型家族受限**：所有实验均在文本/模拟环境（ALFWorld、WebShop、ScienceWorld）与 Qwen2.5/Qwen3 系列 1.5B–7B 学生模型上完成，尚未在真实代码仓库、开放网页浏览或更大规模、异构模型家族的异步智能体训练中验证。
- **缺乏全系统资源账本与自适应调度**：报告的加速比主要衡量训练端 GPU 与训练 token，未完整计入探索器 GPU、教师打分（DivOPD 下仍有约 59.1% 的教师已打分 token 从未进入训练）以及 DivOPD++R 的教师生成成本；同时首轮上限 $k$ 需按设置手动指定且敏感度较高，未来可结合队列到达/消费比与实时轨迹长度分布做自适应 $k$ 调节，并探索“先选轮再由教师按需打分”以消除冗余教师推理。
- **长响应偏好与显式去偏权衡**：聚焦指标 $s(u)$ 是未归一化的 token 累加和，在 ScienceWorld 等全有效轮次环境里会天然偏向较长响应；论文未与均值分歧或长度归一化打分做系统对比，也未探讨引入温和重要性权重以平衡末期稳定性（例如 ALFWorld 1.7B 上 DivOPD 的 Final-5 方差较大）。

## 相关工作与启发
- **vs TCOD / TurnOPD**：两者从探索侧或轮次加权侧切入，通过时间课程截断轨迹或重平衡轮次监督来改善多轮 OPD；本文则保持轨迹生成与单轮损失不变，专攻异步队列中的训练端批次配额分配，且在六个设置上整体峰值与训练端加速均优于两者，理论上二者可正交叠加。
- **vs AsyncOPD / Near-Policy / f-OPD / Open-MOPD**：这些异步或多教师 OPD 工作关注策略滞后修正、样本新鲜度过滤或跨领域 token 预算均衡；本文指出即便在有限滞后窗口内，同队列中变长轨迹之间的槽位竞争仍会导致严重覆盖坍塌，补齐了轨迹级在线分配的空白。
- **vs Guided-OPD / FutureBridge-OPD**：这类方法通过计划式或前瞻验证的教师介入主动改变学生访问的状态分布；本文的核心方法 DivOPD 不改动探索策略，仅在可选扩展 DivOPD++R 中针对连续无进展轮次触发有界教师接管，代价更克制且评测时完全去教师化。

## 评分
- 新颖性: ⭐⭐⭐⭐ 问题抓得非常准，首次系统剖析并解决了异步多轮 OPD 中轨迹级批次配额分配这一被忽视的算法-系统交叉瓶颈。
- 实验充分度: ⭐⭐⭐⭐⭐ 跨三基准六配置、配对候选访问消融、队列负载压力测试、梯度投影审计与资源拆解非常扎实，且对墙钟瓶颈与 $k$ 敏感性坦诚披露。
- 写作质量: ⭐⭐⭐⭐⭐ 叙事克制清晰、图表信息密度高、断言与证据边界严密，没有夸大训练端加速的适用范围。
- 价值: ⭐⭐⭐⭐⭐ 实现极简、零额外 GPU 前向开销、不改损失与优化器，对当下主流异步多轮智能体后训练管线具有直接落地价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Beyond On-Policy vs. Off-Policy: At What Level Should LLM Agent Distillation Follow the Student?](beyond_on-policy_vs_off-policy_at_what_level_should_llm_agent_distillation_follo.md)
- [\[NeurIPS 2026\] Skill-SD: Skill-Conditioned Self-Distillation for Multi-turn LLM Agents](../../NeurIPS2026/llm_agent/skill-sd_skill-conditioned_self-distillation_for_multi-turn_llm_agents.md)
- [\[ACL 2026\] When Agents Look the Same: Quantifying Distillation-Induced Similarity in Tool-Use Behaviors](../../ACL2026/llm_agent/when_agents_look_the_same_quantifying_distillation-induced_similarity_in_tool-us.md)
- [\[AAAI 2026\] Towards Trustworthy Multi-Turn LLM Agents via Behavioral Guidance](../../AAAI2026/llm_agent/towards_trustworthy_multi-turn_llm_agents_via_behavioral_guidance.md)
- [\[ICLR 2027\] Agent-Reflex: Teaching Language Agents to Act Reflectively](agent-reflex_teaching_language_agents_to_act_reflectively.md)

</div>

<!-- RELATED:END -->
