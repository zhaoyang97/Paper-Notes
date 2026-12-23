---
title: >-
  [论文解读] Co-Evolving Acting and Forecasting for Language Agents
description: >-
  [ICLR 2027][LLM Agent][语言智能体] 本文提出 CoPE，在 GRPO 策略优化的同时利用同一 LLM 骨干对成功轨迹进行多步未来动作预测，使执行与预测通过轨迹采集和隐式时序集成协同演化，在不增加推理开销的前提下显著提升了长程语言智能体的任务表现与样本效率（在 ScienceWorld 上较 GRPO 提升 2.0 倍样本效率与 8.0 个百分点成功率）。
tags:
  - "ICLR 2027"
  - "LLM Agent"
  - "语言智能体"
  - "强化学习"
  - "多步动作预测"
  - "GRPO"
  - "样本效率"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_agent/co-evolving_acting_and_forecasting_for_language_agents/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_agent/co-evolving_acting_and_forecasting_for_language_agents/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Co-Evolving Acting and Forecasting for Language Agents

**会议**: ICLR 2027  
**arXiv**: [2610.20597](https://arxiv.org/abs/2610.20597)  
**OpenReview**: [https://openreview.net/forum?id=cESlRJI2Yk](https://openreview.net/forum?id=cESlRJI2Yk)  
**代码**: [https://github.com/ulab-uiuc/CoPE](https://github.com/ulab-uiuc/CoPE)  
**领域**: LLM Agent  
**关键词**: 语言智能体, 强化学习, 多步动作预测, GRPO, 样本效率  
**网页版**: [https://papernotes.org/ICLR2027/llm_agent/co-evolving_acting_and_forecasting_for_language_agents/](https://papernotes.org/ICLR2027/llm_agent/co-evolving_acting_and_forecasting_for_language_agents/)  

## 一句话总结
本文提出 CoPE，在 GRPO 策略优化的同时利用同一 LLM 骨干对成功轨迹进行多步未来动作预测，使执行与预测通过轨迹采集和隐式时序集成协同演化，在不增加推理开销的前提下显著提升了长程语言智能体的任务表现与样本效率（在 ScienceWorld 上较 GRPO 提升 2.0 倍样本效率与 8.0 个百分点成功率）。

## 研究背景与动机
大语言模型驱动的自主智能体在网页导航、代码执行与科学实验等长程交互任务中展现出潜力，但训练这类智能体的环境交互成本极高：每条轨迹往往包含数十轮工具调用与长文本观测。标准智能体强化学习（如 GRPO）仅依赖轨迹末端的单个二值标量奖励，同一条轨迹中的所有中间步骤只能共享同一个组内优势值，导致过程本身的时序决策信息几乎被白白浪费。为了从有限交互中榨取更密集的过程监督，已有方法主要构造两类辅助目标：一类是价值目标（如过程奖励模型 PRM 或步级信用分配），另一类是观测目标（如 RWML、ECHO 等世界模型方法，预测环境返回的下一步观测）。

然而，这两类目标在复杂智能体环境中都面临根本瓶颈。价值目标本质上仍从单一末端成败信号派生，步骤本身的优劣被后续动作与环境随机性严重淹没，要区分步级贡献往往需要额外标注或中间状态重采样。观测目标则受困于长而嘈杂的文本反馈——网页 DOM 树或终端日志中绝大多数 token 与决策无关，预测损失被大量无关细节主导；而且它只覆盖单步环境转移，要想延伸到更远视界必须逐步级联预测，误差会迅速累积。

本文跳出「拟合价值」和「拟合观测」的二选一框架，转而提出第三类过程监督目标——多步动作目标。动作序列本身精简且直接与决策相关，而在成功轨迹中，历史状态之后实际发生的连续动作天然构成对中间观测边缘化后的后见动作分布样本，无需显式建模环境动力学即可直接监督跨步规划。**核心 idea：在共享 LLM 骨干上将 GRPO 与成功过滤、组归一化的多步动作预测联合优化，让策略既从成败信号学习当前执行，又通过预测未来动作块把多延迟时序集成隐式吸收进策略表征中，推理时仍保持单步零开销执行。**

## 方法详解

### 整体框架
CoPE 在单个 LLM 骨干 $\theta$ 上同时实例化执行策略 $\pi_\theta$ 与动作预测器 $p_\theta$，并在每轮在线 RL 迭代中联合优化。策略先与环境交互采集一组轨迹并计算标准的 GRPO 损失；随后从同组轨迹中筛选出最终成功的子集，在每个历史步 $h_t$ 后拼接规划提示词，要求同一骨干自回归预测随后实际执行的 $K+1$ 步动作块 $a_{t:t+K}$，跳过中间观测，并通过组归一化加权计入总损失。随着迭代推进，更好的执行策略为预测器提供更多高质量成功轨迹，而预测器则通过共享参数将多步前瞻信号反哺给执行策略；推理阶段移除规划提示词，仅用 $\pi_\theta$ 逐轮单步决策。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["任务输入与历史 h_t"] --> B["共享骨干的双模式动作与预测<br/>策略 π_θ 采样 G 条轨迹"]
    B --> C["GRPO 策略梯度损失<br/>利用末端二值奖励计算优势"]
    B -->|筛选成功轨迹 Y=1| D["成功过滤与组归一化的<br/>多步动作预测损失 L_AF"]
    C --> E["执行与预测的协同演化<br/>联合更新共享参数 θ"]
    D -->|隐式时序集成反哺| E
    E -->|新策略采集更优轨迹| B
    E -->|推理阶段移除预测提示| F["单步零开销推理输出"]
```

### 关键设计

**1. 共享骨干的双模式动作与预测：零额外模型与零推理开销地融合前瞻表征**

在语言智能体中单独训练外部世界模型或独立规划器不仅带来显存与部署负担，还会切断辅助预测与策略表征之间的直接梯度通路。CoPE 让执行策略 $\pi_\theta(a_t \mid h_t)$ 与动作预测器 $p_\theta(a_{t:t+K} \mid h_t)$ 完全共享同一个 LLM 骨干参数 $\theta$，仅通过在当前历史 $h_t$ 末尾追加一段合成规划指令（如要求按行列出从当前步开始的未来若干步动作）来区分两种模式。对于原生工具调用协议的 $\tau^2$-bench，CoPE 将动作块拆成多轮助手回复并用固定的 `"Next action?"` 用户轮次分隔，仅在助手动作轮次计算损失，且过滤掉整个窗口内均不含工具调用的纯对话片段。

由于规划指令的存在，$p_\theta$ 与 $\pi_\theta$ 即使在当前步偏移 $k=0$ 处也构成不同分布，从而避免直接覆盖策略分布；同时多步动作结构通过反向传播直接写入策略决策所依赖的共享表征中。推理时不再拼接规划指令，智能体完全沿用 $\pi_\theta$ 逐轮输出单步动作，不引入任何额外前向计算或延迟。

**2. 成功过滤与组归一化的多步动作预测：把单步后见分布拓展到多步动作块**

论文首先指出一个关键理论联系：在二值稀疏奖励下，理想化的在线 GRPO 更新梯度正比于最小化策略与单步后见分布 $q(a_t \mid h_t) \triangleq \Pr^+(a_t \mid h_t)$（即条件在轨迹成功 $Y=1$ 下的动作分布）之间的交叉熵。也就是说，标准 GRPO 虽然能借由 $Y=1$ 传递长期信用，但每个历史状态 $h_t$ 只被单步边际动作（$K=0$）监督，从未被要求表征后续多步动作规划。CoPE 将监督目标拓展为跨 $K+1$ 步的后见动作块 $q(a_{t:t+K} \mid h_t) \triangleq \Pr^+(a_{t:t+K} \mid h_t)$——只要轨迹成功，该历史之后真实执行的动作序列 $a_{t:t+K}$ 本身就是边缘化掉中间观测后的精确样本，无需世界模型模拟即可直接做最大似然训练。

为了保证辅助目标与主 RL 目标一致且训练稳定，CoPE 引入两项约束。第一是严格成功过滤：只在成功子集 $\mathcal{S}_x = \{\tau \in \mathcal{G}_x : Y(\tau)=1\}$ 上计算预测损失，否则模型会去拟合失败轨迹的无条件分布，与 GRPO 产生严重目标冲突（实验显示去掉成功过滤后奖励在几步内即坍塌为零）。第二是组内成功数归一化：随着策略变强，每组采样中成功轨迹数量 $|\mathcal{S}_x|$ 不断上升，若直接求和会导致预测梯度线性膨胀并压过策略梯度；除以 $\max(1, |\mathcal{S}_x|)$ 后，单任务的期望预测目标仍与理论后见目标成正比，不改变最优解且显著平滑了后期梯度范数。

$$\hat{\mathcal{L}}_{\mathrm{AF}}(\theta) = -\,\mathbb{E}_{x,\,\mathcal{G}_{x}}\!\left[\sum_{\tau\in\mathcal{G}_{x}}\frac{Y(\tau)}{\max(1,|\mathcal{S}_{x}|)}\sum_{t}\log p_{\theta}(a_{t:t+K}\mid h_{t})\right]$$

**3. 执行与预测的协同演化及隐式时序集成：用训练期多延迟预测替代测试期集成**

CoPE 的核心动力来自执行与预测的双向正反馈。在「执行促预测」方向上，由贝叶斯公式可知最优后见动作块满足 $q(a_{t:t+K} \mid h_t) \propto \Pr_\pi(a_{t:t+K} \mid h_t)\Pr_\pi(Y=1 \mid h_t, a_{t:t+K})$，成功过滤相当于按成功概率对当前策略提出的动作块做拒绝采样重加权，使预测目标始终领先于当前采集策略；策略越强，供给预测器的成功样本越丰富。

在「预测促执行」方向上，换一个维度（按目标动作而非按历史步）观察预测损失会发现：成功轨迹中的每一个动作 $a_t$ 不仅在执行时刻 $h_t$（延迟 $0$）被监督，还会作为延迟 $k$ 步的预测目标，同时接受来自前 $K$ 个历史 $h_{t-1}, \dots, h_{t-K}$ 的监督。由于它们同属一个后见分布 $\Pr^+$ 的条件分布，这些预测互不冲突，且能越过局部无效或绕路动作直指真正促成成功的恢复步骤。这与机器人学习中 Action Chunking 的「多延迟预测器集成」机理解释高度一致，但 CoPE 不必在测试时显式平均多个延迟预测，而是通过共享骨干把这种时序集成在训练期隐式蒸馏进单步策略 $\pi_\theta$。

### 一个完整示例
以 ScienceWorld 中一条包含 $a_0, a_1, a_2, a_3$ 的成功轨迹为例，设预测视界 $K=2$（每次预测 3 步动作）。按历史步展开时，CoPE 会从 $h_0$ 预测 $(a_0, a_1, a_2)$，从 $h_1$ 预测 $(a_1, a_2, a_3)$，从 $h_2$ 预测 $(a_2, a_3, \text{EOS})$。假设 $a_1$ 是一个绕路或无效尝试，而 $a_2$ 是后续让任务重回正轨的关键动作：如果只做 $K=0$ 的成功过滤模仿，历史 $h_1$ 只会被强行监督去复现绕路动作 $a_1$；而在 CoPE 中，关键动作 $a_2$ 会同时从 $h_0$（延迟 $2$ 步）、$h_1$（延迟 $1$ 步）和 $h_2$（延迟 $0$ 步）三个不同时间视角的上下文中获得梯度监督，促使共享表征在早期状态就学会向有效决策收敛。

### 损失函数 / 训练策略
总训练目标将标准 GRPO 损失与多步动作预测损失线性结合：

$$\mathcal{L}(\theta) = \hat{\mathcal{L}}_{\mathrm{GRPO}}(\theta) + \lambda\,\hat{\mathcal{L}}_{\mathrm{AF}}(\theta)$$

全基准统一设置预测权重 $\lambda = 10^{-2}$、预测视界 $K=2$。所有环境均采用纯二值末端奖励 $Y(\tau) \in \{0, 1\}$（例如 WebShop 仅在原始分等于 1.0 时记为成功，ScienceWorld 在分数 $\ge 100$ 时记为成功）。训练框架基于 `verl`，模拟环境与 $\tau^2$-bench 使用 Qwen2.5-7B-Instruct，AppWorld 使用 Qwen2.5-14B-Instruct；通用超参为学习率 $1\times 10^{-6}$、每任务采样组大小 $G=8$、batch size $16$、rollout 温度 $1.0$、熵系数 $10^{-3}$，KL 系数在模拟环境与 $\tau^2$-bench 为 $10^{-3}$、在 AppWorld 为 $10^{-2}$。

## 实验关键数据

### 主实验
在三大模拟智能体基准（ALFWorld、WebShop、ScienceWorld，均使用 Qwen2.5-7B-Instruct）上，CoPE 的聚合指标全面超越 GRPO 以及基于观测预测的世界模型辅助 RL 基线（RWML、ECHO）：

| 方法 | ALFWorld All (%) | WebShop Score | WebShop Succ. (%) | ScienceWorld Score | ScienceWorld Succ. (%) |
|------|-----------------|---------------|-------------------|--------------------|------------------------|
| Qwen2.5-7B (Prompting) | 34.00 | 25.28 | 2.50 | -13.34 | 2.50 |
| GPT-5.5 (Prompting) | 93.50 | 66.10 | 56.50 | 66.77 | 79.00 |
| RFT | 77.00 | 51.40 | 16.00 | -11.00 | 4.50 |
| GRPO | 90.50 | 84.07 | 64.50 | 52.78 | 64.50 |
| GRPO + EMPG | 89.50 | 84.33 | 67.50 | 48.17 | 46.50 |
| RWML + GRPO | 92.00 | 81.16 | 64.00 | 39.35 | 65.00 |
| ECHO | 94.50 | 85.00 | 71.50 | 44.77 | 67.50 |
| **CoPE (本文)** | **95.50** | **89.40** | **77.00** | **53.40** | **72.50** |

在两个真实应用基准 $\tau^2$-bench（Qwen2.5-7B-Instruct，Avg@4）和 AppWorld（Qwen2.5-14B-Instruct）的同配置受控对比中，CoPE 同样取得整体提升（注：AppWorld 论文表格中标注了已发表基线与本文受控实验的评测子集不同，故直接对比对象为本文实现的 GRPO）：

| 基准与指标 | GRPO (ours) | CoPE (本文) | 提升 |
|-----------|-------------|------------|------|
| $\tau^2$-bench Telecom (%) | 38.8 | **40.6** | +1.8 |
| $\tau^2$-bench Retail (%) | 17.5 | **29.4** | +11.9 |
| $\tau^2$-bench Airline (%) | **26.2** | 16.2 | -10.0 |
| $\tau^2$-bench Overall (%) | 27.5 | **28.7** | +1.2 |
| AppWorld Test Normal (%) | 41.67 | **55.36** | +13.69 |
| AppWorld Test Challenge (%) | 18.71 | **22.54** | +3.83 |

### 消融实验
在 ScienceWorld 上对不同动作监督变体及跨骨干模型（Qwen2.5-7B vs. Qwen3-8B）的消融结果如下：

| 配置 / 变体 | ScienceWorld Succ. (%) | 相对 GRPO 变化 | 说明 |
|------------|------------------------|---------------|------|
| GRPO (基线) | 64.5 | 0.0 | 无辅助动作预测 |
| GRPO + success-filtered SFT | 57.0 | -7.5 | 直接在 $\pi_\theta$ 上做延迟 0 模仿，后期受绕路动作拖累 |
| $K=0$（无无效动作过滤） | 66.5 | +2.0 | 通过预测指令隔离分布，仅监督延迟 0 |
| $K=0$（含无效动作过滤） | 69.5 | +5.0 | 将无效动作替换为下一有效动作，构成单延迟预测 |
| **CoPE ($K=2$)** | **72.5** | **+8.0** | 无需环境特定信号，覆盖 $0\sim 2$ 全部延迟集成 |

为验证「隐式时序集成」，作者在 ScienceWorld 上训练独立 LoRA 预测器，在测试时对 8 个候选动作做显式重排（$\eta=0.75$ 对比 $\eta=0$）：GRPO 在第 150 步和第 250 步的检查点分别获得 **+7.5**（62.5% $\to$ 70.0%）和 **+3.0**（69.0% $\to$ 72.0%）个百分点提升，而 CoPE 自身仅变化 **-0.5**（73.5% $\to$ 73.0%），说明显式多延迟预测所携带的额外决策信息已被 CoPE 吸收进单步策略中。此外，更换为 Qwen3-8B 骨干后，CoPE 仍在 WebShop（64.0% $\to$ 72.5%）和 ScienceWorld（61.5% $\to$ 71.5%）上保持显著增益。

### 关键发现
- **样本效率与墙钟时间双赢**：在 ScienceWorld 上，CoPE 的样本效率最高可达 GRPO 的 $2.0\times$、ECHO 的 $1.7\times\sim 1.9\times$，第 86 步即达到 0.6 奖励（两基线 150 步内均未达到）；在 AppWorld 上较 GRPO 提升 $1.6\times$。虽然额外预测前向平均增加 11% 的单步训练开销，但策略收敛更快带来更短的 rollout，反而使端到端每步耗时比 GRPO 降低了 9%。
- **视界 $K$ 与权重 $\lambda$ 稳健性**：$K \in \{1, 2, 4\}$ 均优于 GRPO 与 $K=0$，其中 $K=2$ 表现最优，$K=4$ 因远期动作强依赖未观测的环境反馈导致噪声增加而略有回落；$\lambda \in [10^{-4}, 10^{-1}]$ 全区间均优于 GRPO，$\lambda=10^{-2}$ 收敛最快且峰值最高。
- **成功过滤的负例诊断（$\tau^2$-bench Airline）**：Airline 领域有 38% 的任务要求数据库保持不变（Retail 仅 4.4%），训练初期拒绝类任务成功率高达 52%，而需改库任务仅 8.9%。由于成功过滤仅从成功样本学习，且「该拒绝」与「该执行」任务的历史极为相似，预测器将拒绝偏好泛化到本该执行的任务上，造成 Airline 掉点 10.0 个百分点。

## 亮点与洞察
- **用「后见动作块」绕过噪声观测建模**：相比在长网页 DOM 或终端日志上拟合世界模型，CoPE 直接在紧凑的动作空间做多步预测，既避免了无关 token 主导损失，又自然边缘化了中间环境转移，省去了级联模拟误差。
- **把机器人 Action Chunking 的延迟集成视角迁移到 LLM Agent**：论文最精妙的洞察是将多步动作预测重新解释为对同一动作的多延迟监督，并通过独立 LoRA 重排实验干净地证明共享骨干确实在训练期完成了「隐式时序集成」，从而实现测试时单步零开销。
- **可迁移的通用插件范式**：CoPE 不依赖环境特定的中间状态重置、过程奖励标注或动作有效性反馈，任何具备稀疏末端成败信号的多轮工具调用或代码智能体 RL 管线都可以低成本接入该辅助损失。

## 局限与展望
- **简单任务的过采样偏差**：如 $\tau^2$-bench Airline 失败案例所示，纯二值成功过滤天然倾向于放大早期容易成功的任务模式（如拒绝请求），当难易任务共享高度相似前缀时会引发策略偏斜；未来可引入按任务难度或动作类型重加权的过滤机制，或结合负样本对比约束。
- **高随机性长视界下的预测上限**：当环境转移高度不可预测（例如多轮真实用户对话或高度动态的外部 API）时，跨多步动作预测的条件熵迅速增大，导致有效视界 $K$ 难以进一步拉长；按状态不确定性自适应截断视界 $K$ 是值得探索的方向。
- **探索冷启动依赖**：由于 $\hat{\mathcal{L}}_{\mathrm{AF}}$ 只在存在成功轨迹时才产生非零梯度，在初始策略成功率极低的超难长程任务上，CoPE 在早期仍依赖基础 RL 探索出首批成功样本，与课程学习或离线热启动结合有望进一步释放潜力。

## 相关工作与启发
- **vs ECHO / RWML（观测预测类辅助 RL）**：它们通过预测下一步环境观测为策略提供密集监督，但受限于观测冗余噪声和单步视界；CoPE 转向多步动作空间预测，在三大模拟基准的聚合指标和样本效率上均占优，且无需 RWML 的两阶段预训练。
- **vs GRPO / EMPG（纯结果奖励类 RL）**：GRPO 仅用单步后见边际分布监督每个历史，EMPG 则按策略熵重调步级梯度；CoPE 与它们正交，通过显式拓展多步后见动作块监督大幅提升长程规划能力与样本效率。
- **vs ACT / Diffusion Policy（机器人动作分块）**：机器人动作分块通常在离线模仿学习中预测动作块并在推理时分块执行或显式平均；CoPE 将同样的多延迟预测思想引入在线 RL，且仅作用于训练期辅助目标，保留了语言智能体逐轮响应环境反馈的灵活性。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 提出多步动作目标作为价值目标与观测目标之外的第三类过程监督，理论联系与隐式时序集成视角极具启发性。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 5 个模拟与真实基准、多骨干验证、详尽消融以及极具说服力的显式重排对照实验，同时坦诚剖析了 Airline 负面结果。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、推导简洁严密，对关键机制与失效边界的讨论条理分明。
- 价值: ⭐⭐⭐⭐⭐ 实现极简、零额外模型与零推理开销，对长程 LLM Agent 的在线 RL 训练具有很强的工程实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] The Red Queen Gödel Machine: Co-Evolving Agents and Their Evaluators](the_red_queen_gödel_machine_co-evolving_agents_and_their_evaluators.md)
- [\[ICLR 2027\] Agent-Reflex: Teaching Language Agents to Act Reflectively](agent-reflex_teaching_language_agents_to_act_reflectively.md)
- [\[ICLR 2027\] Context Language Models](context_language_models.md)
- [\[ICLR 2026\] K²-Agent: Co-Evolving Know-What and Know-How for Hierarchical Mobile Device Control](../../ICLR2026/llm_agent/k²-agent_co-evolving_know-what_and_know-how_for_hierarchical_mobile_device_contr.md)
- [\[AAAI 2026\] Co-EPG: A Framework for Co-Evolution of Planning and Grounding in Autonomous GUI Agents](../../AAAI2026/llm_agent/co-epg_a_framework_for_co-evolution_of_planning_and_groundin.md)

</div>

<!-- RELATED:END -->
