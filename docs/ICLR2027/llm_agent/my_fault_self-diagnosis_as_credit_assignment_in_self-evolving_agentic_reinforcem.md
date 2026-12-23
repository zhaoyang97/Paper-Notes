---
title: >-
  [论文解读] My Fault: Self-Diagnosis as Credit Assignment in Self-Evolving Agentic Reinforcement Learning
description: >-
  [ICLR 2027][LLM Agent][智能体强化学习] 本文提出 FAULT 框架，通过可验证的结构化自我诊断定位智能体轨迹中的错误步骤，并依据终端任务结果在线学习各类错误的相对代价，将有界惩罚预算守恒分配至对应步骤，在 ALFWorld 上将有效训练信号覆盖率提升至 95% 并将 Qwen3-4B 成功率提高到 91.0%。
tags:
  - "ICLR 2027"
  - "LLM Agent"
  - "智能体强化学习"
  - "信用分配"
  - "自我诊断"
  - "错误定价"
  - "长程规划"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_agent/my_fault_self-diagnosis_as_credit_assignment_in_self-evolving_agentic_reinforcem/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_agent/my_fault_self-diagnosis_as_credit_assignment_in_self-evolving_agentic_reinforcem/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# My Fault: Self-Diagnosis as Credit Assignment in Self-Evolving Agentic Reinforcement Learning

**会议**: ICLR 2027  
**arXiv**: [2610.01161](https://arxiv.org/abs/2610.01161)  
**OpenReview**: [https://openreview.net/forum?id=UtOpoFqHdi](https://openreview.net/forum?id=UtOpoFqHdi)  
**代码**: [https://github.com/SKYLENAGE-AI/FAULT_Agentic_RL](https://github.com/SKYLENAGE-AI/FAULT_Agentic_RL)  
**领域**: LLM Agent  
**关键词**: 智能体强化学习, 信用分配, 自我诊断, 错误定价, 长程规划  
**网页版**: [https://papernotes.org/ICLR2027/llm_agent/my_fault_self-diagnosis_as_credit_assignment_in_self-evolving_agentic_reinforcem/](https://papernotes.org/ICLR2027/llm_agent/my_fault_self-diagnosis_as_credit_assignment_in_self-evolving_agentic_reinforcem/)  

## 一句话总结
本文提出 FAULT 框架，通过可验证的结构化自我诊断定位智能体轨迹中的错误步骤，并依据终端任务结果在线学习各类错误的相对代价，将有界惩罚预算守恒分配至对应步骤，在 ALFWorld 上将有效训练信号覆盖率提升至 95% 并将 Qwen3-4B 成功率提高到 91.0%。

## 研究背景与动机
大语言模型智能体在多步交互任务中常采用以终端结果奖励为监督的强化学习，尤其是以 GRPO 为代表的组相对策略优化方法。终端结果虽然易于验证，但在长程交互轨迹中会暴露出两个严重的信用分配瓶颈：其一，当同一任务采样的整组轨迹全部成功或全部失败时，组内归一化的终端优势完全归零，导致大量采样无法提供有效梯度（在 ALFWorld 预实验中，同结果组占训练组的 59%–64%，训练后期甚至升至约 75%）；其二，即便组内同时存在成功与失败轨迹，轨迹级优势也会均匀广播到每一步，无法区分究竟是哪一步的关键失误导致了失败，长程任务中尤为突出。

为弥补终端奖励的稀疏性，已有过程监督方法主要分为两条路线。数值路线依赖独立训练的过程奖励模型（PRM）、蒙特卡洛估计或状态锚点比较（如 GiGPO），但神经网络 PRM 容易遭遇 reward hacking，而基于结果回传的状态比较在全失败组中依然退化为零信号。语言分析路线（如 Reflexion、Agent-R、SEED）则通过自然语言反思或错误诊断指出轨迹问题，但这类反思停留在非结构化文本层面，既缺乏针对具体步骤的证据核验，也没有回答“不同错误对最终成败到底有多大代价”的量化问题，因而难以直接转化为可靠的步级信用。

本文由此将问题拆解为“错误定位”与“错误定价”两个独立环节：前者交给可验证的结构化自我诊断去识别发生了什么错误以及发生在哪一步，后者继续以唯一可信的终端结果作为监督源，通过统计回归校准不同错误类别的相对代价。**核心 idea：提出自我诊断引导的终端信用重分配框架 FAULT，先将轨迹诊断约束在冻结错误分类表与原文逐字引用核验之下，再用组内条件回归从终端结果在线估计错误价格，并将不破坏成败排序的有界惩罚预算守恒分配到被诊断的错误步骤，实现策略、诊断器与错误价格的协同自演化。**

## 方法详解

### 整体框架
FAULT 分为一次性冷启动（Stage I）与自演化强化学习（Stage II）两个阶段。冷启动阶段利用教师模型（GPT-5.6 Sol）对初始策略轨迹进行诊断、证据核验并归纳冻结错误分类表，随后在核验通过的诊断文本上做监督微调（Diagnosis SFT），得到共享权重的初始策略与自我诊断器，同时基于终端结果拟合初始错误价格。进入 Stage II 后，模型在每个更新步先采样多条轨迹并自行生成多次结构化诊断，经证据核验与门控聚合为错误率向量；接着按当前批次冻结的错误价格计算有界轨迹惩罚预算，守恒地分配到被引用的错误步骤上，输入回合与步级双通道优势更新策略（仅对动作响应 token 反传梯度，不对诊断 token 更新）；最后将近期核验记录存入滑动窗口，周期性在线重拟合错误价格，形成“策略—诊断器—价格”闭环。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["任务采样与策略轨迹生成<br/>每任务 G 条轨迹"] --> B["可验证结构化自我诊断<br/>冷启动 SFT / 在线 M 次诊断与引用核验"]
    B --> C["终端结果锚定的错误定价<br/>组内条件回归 + 滑动窗口在线重拟合"]
    B --> D["有界惩罚预算与步级守恒重分配<br/>错误率计分、余弦退火与首次错误加权"]
    C -->|批次冻结错误价格| D
    D -->|步级惩罚份额| E["双通道优势与策略-诊断器协同演化<br/>回合通道 + 锚点步级通道更新策略"]
    E -->|共享权重演化| A
    E -->|核验记录入窗| C
```

### 关键设计

**1. 可验证结构化自我诊断：把自由文本反思变成可计数、可核查的步级证据**

自由形式的自然语言反思容易产生幻觉或错指步骤，无法直接用于步级信用分配。FAULT 在冷启动阶段先由教师模型对基础模型和早期 RL 检查点的轨迹进行诊断，再由 LLM 通过两轮归纳将接受的错误标签整理为两级（L1 家族 / L2 具体机制）的冻结错误分类表，并按最小出现次数与频率排名筛选出 $K$ 个可定价错误类（例如 ALFWorld 4B 为 8 个 L1、25 个 L2 机制及 $K=20$ 个定价类）。随后仅对核验通过的 JSON 诊断文本做全参数 Diagnosis SFT，使单个模型同时具备执行动作和按表诊断的能力；RL 启动后不再依赖任何教师模型。

在线 RL 中，每条轨迹会由当前策略采样 $M=3$ 次诊断，每条错误记录包含三元组 `(错误类, 步骤编号, 逐字引用)`。核验器严格检查三点：类别属于冻结分类表、步骤编号在已执行范围内、引用达到最短长度且与该步观测/响应/反馈文本区分大小写完全一致。轨迹需至少有 2 条可解析 JSON 且多数正确复述终局成败才通过门控，否则不参与定价拟合、其得分用同批次同结果轨迹均值插补。对通过门控的轨迹，将各次诊断中每类的核验次数求平均，再除以实际执行步数 $T_{q,i}$ 得到步均错误率向量 $\mathbf{x}_{q,i}$，避免长轨迹仅因步数多而被系统性重罚。

**2. 终端结果锚定的错误定价：从组内成败对比中学习各类错误的相对代价**

即便定位出错误步骤，不同错误对任务成败的影响差异极大，人工设定权重既脆弱又难以泛化。为了在排除任务固有难度干扰的前提下估计错误代价，FAULT 将同一任务的多次采样视为一个分组，对二值结果（ALFWorld、Search-based QA）采用条件逻辑回归，以组内观察到的成功次数为条件消去任务截距 $\alpha_q$，仅利用同时包含成功与失败的组 $\mathcal{Q}_{\mathrm{info}}$ 估计共享系数 $\bm{\beta}$：

$$\Pr\nolimits_{q}(\bm{\beta})=\frac{\exp\!\big(\sum_{i\in\mathcal{Y}_{q}}\bm{\beta}^{\top}\mathbf{x}_{q,i}\big)}{\sum_{\Gamma\in\mathcal{A}_{q}}\exp\!\big(\sum_{i\in\Gamma}\bm{\beta}^{\top}\mathbf{x}_{q,i}\big)}$$

其中 $\mathcal{Y}_q$ 为观测到的成功轨迹集合，$\mathcal{A}_q$ 为所有同规模候选集合。实际拟合在负对数似然基础上叠加 Firth 小样本偏倚修正项（$-\tfrac{1}{2}\log\det\mathcal{I}(\bm{\beta})$）与向冷启动锚点 $\bm{\beta}^{(0)}=\min(\widehat{\bm{\beta}}^{(0)},\mathbf{0})$ 收缩的 $L_2$ 正则项，并用 L-BFGS-B 有界求解；对连续分值奖励（WebShop），则将特征与归一化得分做组内去均值后改用岭回归闭式求解。由于负系数才对应“错误率越高、结果越差”，定价时只保留负系数并按最大值归一化到 $[0,1]$：冷启动阶段乘以特征标准差 $\sigma_k$（并额外加入轨迹长度协变量以剥离长度相关性），在线重拟合阶段令 $\sigma_k=1$。随着策略演化，近期 $W=50$ 个更新步的核验记录进入滑动窗口，从第 30 步起每 10 步重拟合一次，并通过符号门控的指数移动平均（旧值权重 $\nu=0.7$、新拟合权重 $0.3$，仅更新非正的新系数）平滑部署到下一批次，杜绝用当前批次结果反过来给当前批次打分。

**3. 有界惩罚预算与步级守恒重分配：保序约束下的精准步级归因**

如果直接把诊断惩罚加到奖励上，过大的过程惩罚可能让“带小瑕疵的成功轨迹”得分低于“无诊断错误的失败轨迹”，破坏终端目标。FAULT 先用批次冻结价格计算轨迹错误分 $S_{q,i}\in[0,1]$，并对全轨迹最早出现的核验错误类施加 $b=1.5$ 的首错加权以强调根因；再乘以先预热（$U_w=10$ 步）、后余弦退火至 0 的惩罚强度 $\lambda_u$，并施加上界截断形成轨迹总预算：

$$P_{q,i}=\min\!\big(\lambda_u S_{q,i},\,\eta\Delta R\big),\qquad \delta_{q,i,t}=P_{q,i}\,\frac{\widetilde{h}_{q,i,t}}{\sum_{r=1}^{T_{q,i}}\widetilde{h}_{q,i,r}}$$

其中 $\Delta R=R_{\max}-R_{\min}$ 为终局奖励差、$\eta=0.9$，由此可在 Proposition 1 下严格保证二值任务中任意成功轨迹的任一步在回合通道上都高于任意失败轨迹的任一步（差值至少为 $(1-\eta)\Delta R>0$）。随后将 $P_{q,i}$ 按各步被引用的错误价格之和 $h_{q,i,t}$ 守恒切分，并对最早出现正权重的步骤同样施加 $b_{\mathrm{loc}}=1.5$ 的定位加权得到 $\widetilde{h}_{q,i,t}$；若轨迹因插补得到正预算但无定位证据，则回退分配给最后一个活跃步。如此一来，每步的惩罚份额 $\delta_{q,i,t}$ 既严格满足 $\sum_t \delta_{q,i,t}=P_{q,i}$，又将信用集中在真正被引用的错误步上。

**4. 双通道优势与策略-诊断器协同演化：唤醒同结果组信号并防止诊断器作弊**

获得步级惩罚份额 $\delta_{q,i,t}$ 后，FAULT 借鉴 GiGPO 构造回合级与步级双通道优势：回合通道以全任务所有活跃步 $\Omega_q$ 为参考，对 $E_{q,i,t}=R^{\mathrm{out}}_{q,i}-\delta_{q,i,t}$ 做组内去均值；步级通道将前序上下文相似度高于阈值（0.95/0.90）的样本聚为锚点状态组 $\mathcal{H}(o_{q,i,t})$，对折现回报减去本地惩罚 $\widetilde{Z}_{q,i,t}=\gamma^{T_{q,i}-t}R^{\mathrm{out}}_{q,i}-\delta_{q,i,t}$ 做组内去均值（注意 $\delta_{q,i,t}$ 不向前折现，因为诊断已显式指明责任步）。联合优势 $A_{q,i,t}=A^{\mathrm{ep}}_{q,i,t}+\omega A^{\mathrm{step}}_{q,i,t}$ 均匀广播至该步的动作响应 token。Proposition 2 证明：当整组全部失败（$\bar{R}=0$）时，GRPO 和 GiGPO 的结果优势处处为零，而 FAULT 只要组内各步惩罚份额不完全相等就能产生非零对比梯度。

在协同演化设计上，自我诊断器与策略共享同一套模型权重，但策略梯度仅作用在动作响应 token 上，诊断 token 不参与 RL 梯度更新。这一截断阻止了模型通过“故意少报错误以规避惩罚”来走捷径，同时策略能力提升后生成的轨迹与自诊断会随在线价格重拟合持续演化。

### 一个完整示例
以 ALFWorld 第 70 次更新中一个**全失败组**任务（`clean some lettuce and put it in sidetable`）为例，8 条采样轨迹全部耗尽 30 步上限失败，GRPO 与 GiGPO 的结果优势均为 0。FAULT 通过自诊断与在线价格为这 8 条轨迹分配了范围在 0.93 到 6.13 之间的不同惩罚预算，形成了清晰的组内梯度对比。

聚焦其中预算 $P=3.18$ 且无任何格式错误或空操作的轨迹：前 8 步（步骤 0–7）智能体依次探索了冰箱、台面、橱柜 2/3 与水槽等未访问位置，均未被扣分（$\delta_t=0$）；第 8 步智能体折返至第 1 步已确认无生菜的冰箱（首次重访已搜索位置），随后陷入循环并在第 14 步再次重访已确认空的橱柜 3，最终第 29 步超时失败。FAULT 将约 82% 的预算（2.60）集中在第 8 步，18%（0.58）分配到第 14 步，其余 28 步全为 0——与盲评独立 LLM（Qwen3.8-Max）独立标出的关键失误步（第 8 步）完全一致。

### 损失函数 / 训练策略
Stage I 的 Diagnosis SFT 采用全参数交叉熵损失（学习率 $10^{-5}$，10% 预热 + 余弦衰减），仅监督 JSON 诊断目标 token（ALFWorld/Search-based QA 2 epoch、batch 32；WebShop 7 epoch、batch 176）。Stage II 的 RL 目标为带双边裁剪（$\epsilon=0.2$，负优势 dual-clip 参数 3.0）和低方差 KL 正则项（相对冻结参考策略 $\pi_{\mathrm{ref}}$，$\lambda_{\mathrm{KL}}=0.01$，Search-based QA 为 $0.001$）的策略梯度损失：

$$\mathcal{L}_{\mathrm{actor}}(\theta)=-\frac{1}{N}\sum_{(q,i,t)}\sum_{\ell\in\mathcal{U}_{q,i,t}}\Big[\min\!\big(\varrho_{\ell}A_{q,i,t},\,\mathrm{clip}(\varrho_{\ell},1-\epsilon,1+\epsilon)\,A_{q,i,t}\big)-\lambda_{\mathrm{KL}}D^{\mathrm{LV}}_{\ell}\Big]$$

所有实验均使用 Qwen3-1.7B 与 Qwen3-4B-Instruct-2507（关闭 thinking 模板），RL 学习率 $10^{-6}$，共 $U=160$ 次更新、每任务采样 $G=8$ 条轨迹、每轨迹 $M=3$ 次诊断（温度 0.7）；折现因子 $\gamma=0.95$，步级通道权重 $\omega=0.8$（Search-based QA 为 $0.9$）。价格重拟合从第 30 步起每 10 步执行一次，滑动窗口 $W=50$ 步，在线收缩系数 $\rho_u$ 从 1.0 线性衰减至第 100 步的 0.1。

## 实验关键数据

### 主实验
在 ALFWorld（134 个未见任务，30 步上限，3 次贪心评测均值）、WebShop（256 个测试回合，15 步上限，报告归一化得分与严格购买成功率）以及 Search-based QA（7 个开放域/多跳问答数据集的等权平均精确匹配率，4 步上限）上，两个模型规模的主实验结果如下：

| 基座模型 | 方法 | ALFWorld All (%) | WebShop Score (%) | WebShop Succ. (%) | Search-based QA Avg (%) |
|----------|------|------------------|-------------------|-------------------|-------------------------|
| Qwen3-1.7B | Vanilla | 6.0 | 51.0 | 2.3 | 25.7 |
| Qwen3-1.7B | GRPO | 43.3 | 66.5 | 39.1 | 35.6 |
| Qwen3-1.7B | GiGPO | 41.8 | 78.8 | 49.2 | 33.8 |
| Qwen3-1.7B | SEED | 65.7 | 86.8 | **73.4** | **38.9** |
| Qwen3-1.7B | **FAULT (Ours)** | **68.7** | **87.5** | 69.5 | **38.9** |
| Qwen3-4B-Instruct-2507 | Vanilla | 19.4 | 20.5 | 1.6 | 6.1 |
| Qwen3-4B-Instruct-2507 | GRPO | 49.3 | 67.8 | 55.1 | 39.7 |
| Qwen3-4B-Instruct-2507 | GiGPO | 73.9 | 68.5 | 50.4 | 40.8 |
| Qwen3-4B-Instruct-2507 | GRPO (diag-SFT) | 71.6 | 82.2 | 66.4 | 45.7 |
| Qwen3-4B-Instruct-2507 | GiGPO (diag-SFT) | 80.6 | 83.5 | 68.0 | **46.5** |
| Qwen3-4B-Instruct-2507 | SEED | 84.3 | 86.2 | **74.2** | 44.4 |
| Qwen3-4B-Instruct-2507 | **FAULT (Ours)** | **91.0** | **88.5** | 71.5 | 43.8 |

### 消融实验
在 ALFWorld（Qwen3-4B-Instruct-2507，134 个未见任务）上对比各设计变体（注：论文说明这些为不同开发阶段的记录变体，部分配置同时改变了多个因素，并非严格单因子对照）：

| 配置 | Pick | Look | Clean | Heat | Cool | Pick2 | All (%) | 说明 |
|------|------|------|-------|------|------|-------|---------|------|
| **FAULT (完整模型)** | 91.7 | 100.0 | 93.5 | 87.0 | 85.7 | 88.2 | **91.0** | 策略、诊断器与在线价格协同演化 |
| w/o online pricing | 79.2 | 100.0 | 83.9 | 95.7 | 90.5 | 94.1 | 89.6 | 固定冷启动价格且移除预算上界，降 1.4% |
| Shared diagnoser → fixed judge | 91.7 | 94.4 | 77.4 | 78.3 | 81.0 | 76.5 | 82.8 | 冻结初始诊断器（同时使用常值 $\lambda$），降 8.2% |
| Cosine $\lambda$ → constant $\lambda$ | 70.8 | 100.0 | 77.4 | 73.9 | 85.7 | 70.6 | 79.1 | 惩罚不退火导致后期持续干扰，降 11.9% |
| GRPO + diagnostic penalty | 79.2 | 100.0 | 71.0 | 87.0 | 85.7 | 41.2 | 77.6 | 轨迹级惩罚广播至全步（早期设计），降 13.4% |

### 关键发现
- **长程任务收益随轨迹长度递增**：FAULT 相对 GiGPO (diag-SFT) 在 4B 上的增益按任务步数上限从高到低依次为 ALFWorld（30 步，+10.4%）> WebShop（15 步，+5.0%）> Search-based QA（4 步，-2.7%）。步数极短时终端结果本身已紧贴错误步，步级归因边际收益有限甚至引入诊断噪声。
- **同结果组信号覆盖率与强度显著提升**：从同一 diag-SFT 检查点出发，ALFWorld 有效信号组覆盖率由 GRPO 的 41.4%、GiGPO 的 72.5% 提升至 FAULT 的 95.1%（覆盖 100% 全失败组与 90% 全成功组）；总信号保留指数（Signal-retention Index）达 0.821（同结果组贡献 0.449），远高于 GiGPO 的 0.421（同结果组仅 0.063）与 GRPO 的 0.419。此外，61.85% 的成功轨迹仍因存在过程瑕疵而收到温和惩罚，同时保持成败排序不被翻转（预算上界仅在 0.27% 的轨迹上触发）。
- **步级定位更精准且高度集中**：在 300 条失败轨迹上对比盲评 LLM 标出的关键失误步（允许 ±1 步误差），FAULT 的 MRR 达到 0.494（hit@1 为 34.1%，82 次精确命中），大幅超越 GiGPO（MRR 0.303，21 次精确命中，中位偏移 +5 步）和随机基线（0.266）。同结果组中 FAULT 的归一化信用熵低至 0.29（GiGPO 0.72、GRPO 0.91），28% 的受罚轨迹将全部惩罚聚焦于单一错误步；对格式合法但无效果的 no-op 步骤，FAULT 的负信用瞄准倍率达到均匀分配的 3.67×（GRPO 0.48×、GiGPO 0.57×）。
- **在线价格能纠正冷启动偏差并驱动轨迹变短**：冷启动时“搜索状态失忆”（重复访问已查位置）因初始系数为正而定价为 0，但在第 30 步在线重拟合中迅速成为最负系数，至第 160 步最初定价为 0 的类别占到总部署权重质量的 68%，且该错误出现率在 FAULT 下下降 55%（GRPO 仅降 34%）。训练末期（151–160 步）ALFWorld 平均活跃步数降至 12.0 步，明显短于 SEED（13.8 步）与 GRPO（21.7 步）。
- **诊断质量在 RL 中未坍塌反而提升**：随着 $\lambda_u \to 0$，共享诊断器的 L1 错误槽召回率从 0.66 升至 0.71，表外幻觉率从 0.32 降至 0.16，L2 micro-F1 保持稳定（macro-F1 仅微降 0.015）。

## 亮点与洞察
- **“定位”与“定价”解耦的信用分配范式**：让 LLM 发挥其语义归因长处去定位错误并强制提供原文引用核验，而把最容易失真的“错误有多严重”交给组内条件回归从终端结果中统计估计，既避免了神经网络 PRM 的 reward hacking，又克服了自由文本反思无法量化的缺陷。
- **用组内条件似然消除任务难度混淆**：不同任务本身的基准成功率差异极大，直接回归错误率与成败会把“难题错误多”误当成“错误导致失败”；条件于组内成功总数消去任务截距 $\alpha_q$ 是一个经典统计技巧在组相对 RL 中的干净落地。
- **有界预算 + 余弦退火的保序安全网**：通过 $\eta\Delta R$ 上界从数学上锁死“成功永远高于失败”的回合序关系，配合后期将 $\lambda_u$ 退火至 0，使得早期密集的过程信号引导探索、后期回归纯粹的终端任务目标，消融中去掉退火直接掉点 11.9%。
- **可迁移性**：该框架不依赖特定环境模拟器，任何具备明确终端结果和长程交互日志的智能体场景（如代码修复 SWE-agent、多步网页操作、工具调用工作流）都可复用“冻结错误表 + 逐字引用核验 + 组内条件定价 + 有界步级重分配”的闭环。

## 局限与展望
- **短程任务收益不足甚至轻微退化**：在步数上限仅 4 步的 Search-based QA 上，FAULT（43.8%）反而略低于共享同一冷启动检查点的 GRPO/GiGPO (diag-SFT)（45.7%/46.5%），说明当轨迹极短、终端反馈已足够近时，诊断噪声可能抵消细粒度归因的好处。
- **冷启动与初始定位仍依赖强教师及有限分类表**：初始分类表和 SFT 数据需由强商业模型（GPT-5.6 Sol）生成，且冻结分类表无法在 RL 中动态扩展新涌现的错误类型；冷启动诊断器在留出集上的主导错误步定位准确率（±2 步容忍）仅 0.48、表外率 0.31，仍有明显提升空间。
- **WebShop 严格成功率略逊于 SEED**：FAULT 在 WebShop 上使用连续匹配分训练，虽然总分领先（88.5 vs 86.2），但严格购买成功率（71.5% vs 74.2%）落后于基于技能蒸馏的 SEED，如何兼顾连续分探索与全有全无的最终目标值得进一步研究。
- **统计关联非因果与单次运行局限**：错误价格刻画的是组内统计关联而非严格因果效应（且初期与轨迹长度高度共线）；此外全篇主实验与消融均基于单随机种子，且部分消融变体并非严格单因子对照，后续需要多种子验证及更干净的组件隔离实验。

## 相关工作与启发
- **vs GiGPO**：GiGPO 通过对比相同锚点状态的折现回报获得无模型步级信用，但在全失败组中回报恒为 0 导致信号完全消失，且失败惩罚容易滞后（中位偏移 +5 步）；FAULT 在保留双通道框架的基础上引入可验证自诊断惩罚，覆盖 100% 全失败组并将定位 MRR 从 0.303 提至 0.494。
- **vs SEED**：SEED 将反思总结为事后技能并通过在线蒸馏注入策略，在短程问答与 WebShop 严格成功率上表现强劲；FAULT 则直接把诊断转化为显式步级 RL 信用，在长程 ALFWorld 上领先 6.7 个百分点（4B），且训练轨迹更短。
- **vs AgentPRM 等过程奖励模型**：神经 PRM 提供密集步级打分但易被策略利用产生 reward hacking；FAULT 仅用少量由终端结果在线拟合的错误类别价格参数，结合原文引用核验与有界预算，显著降低了被策略钻空子的风险。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将自我诊断解耦为“引用可核验的错误定位”与“终端锚定的条件回归定价”，构思清晰且切中长程智能体 RL 信用分配痛点。
- 实验充分度: ⭐⭐⭐⭐ 覆盖三大基准、两档模型规模，并辅以详尽的信号覆盖率、盲评步级定位、错误价格演化与案例分析；美中不足是单种子评测且消融变体存在多因素混杂。
- 写作质量: ⭐⭐⭐⭐⭐ 正文结构紧凑、直觉清晰，附录给出了完整的数学推导、Proposition 证明、超参表与坦诚的局限说明。
- 价值: ⭐⭐⭐⭐⭐ 为长程 LLM Agent RL 提供了一套低耦合、抗 reward hacking 且可直接复用的显式步级信用分配方案。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] ARISE: Adapting to Evolving Capability Gaps in Agentic Reinforcement Learning](arise_adapting_to_evolving_capability_gaps_in_agentic_reinforcement_learning.md)
- [\[NeurIPS 2026\] PiCA: Pivot-Based Credit Assignment for Search Agentic Reinforcement Learning](../../NeurIPS2026/llm_agent/pica_pivot-based_credit_assignment_for_search_agentic_reinforcement_learning.md)
- [\[ICLR 2027\] AgentStream: How Well Do Self-Evolving LLM Agents Perform Under Streaming Tasks?](agentstream_how_well_do_self-evolving_llm_agents_perform_under_streaming_tasks.md)
- [\[ICLR 2026\] AlphaAgentEvo: Evolution-Oriented Alpha Mining via Self-Evolving Agentic Reinforcement Learning](../../ICLR2026/llm_agent/alphaagentevo_evolution-oriented_alpha_mining_via_self-evolving_agentic_reinforc.md)
- [\[ICLR 2027\] MetaExp: Learning to Self-Improve through Experience via Verifiable Cross-Task Environment Scaling](metaexp_learning_to_self-improve_through_experience_via_verifiable_cross-task_en.md)

</div>

<!-- RELATED:END -->
