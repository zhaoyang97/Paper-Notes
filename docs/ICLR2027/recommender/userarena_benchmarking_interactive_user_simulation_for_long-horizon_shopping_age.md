---
title: >-
  [论文解读] UserArena: Benchmarking Interactive User Simulation for Long-Horizon Shopping Agents
description: >-
  [ICLR 2027][推荐系统][推荐系统用户模拟] 本文构建了基于真实电商长程跨会话轨迹、支持五级保真度评测与线上 A/B 验证的交互式推荐用户模拟基准 UserArena，并提出在策略轨迹蒸馏（OPTD），利用轨迹级意图和逐 token 置信域约束为学生自生成前缀提供稠密教师监督，在单/跨会话保真度及线上排序策略效应复现上均取得最佳表现。
tags:
  - "ICLR 2027"
  - "推荐系统"
  - "推荐系统用户模拟"
  - "智能体推荐"
  - "长程交互基准"
  - "在策略轨迹蒸馏"
  - "离线A/B验证"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/recommender/userarena_benchmarking_interactive_user_simulation_for_long-horizon_shopping_age/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/recommender/userarena_benchmarking_interactive_user_simulation_for_long-horizon_shopping_age/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# UserArena: Benchmarking Interactive User Simulation for Long-Horizon Shopping Agents

**会议**: ICLR 2027  
**arXiv**: [2610.30932](https://arxiv.org/abs/2610.30932)  
**OpenReview**: [https://openreview.net/forum?id=E3oxNn1S47](https://openreview.net/forum?id=E3oxNn1S47)  
**代码**: [https://github.com/RecGPT-Team/UserArena](https://github.com/RecGPT-Team/UserArena)  
**领域**: 推荐系统  
**关键词**: 推荐系统用户模拟, 智能体推荐, 长程交互基准, 在策略轨迹蒸馏, 离线A/B验证  
**网页版**: [https://papernotes.org/ICLR2027/recommender/userarena_benchmarking_interactive_user_simulation_for_long-horizon_shopping_age/](https://papernotes.org/ICLR2027/recommender/userarena_benchmarking_interactive_user_simulation_for_long-horizon_shopping_age/)  

## 一句话总结
本文构建了基于真实电商长程跨会话轨迹、支持五级保真度评测与线上 A/B 验证的交互式推荐用户模拟基准 UserArena，并提出在策略轨迹蒸馏（OPTD），利用轨迹级意图和逐 token 置信域约束为学生自生成前缀提供稠密教师监督，在单/跨会话保真度及线上排序策略效应复现上均取得最佳表现。

## 研究背景与动机

智能体推荐（agentic recommendation）通过多步上下文相关决策来满足购物者的长期目标，其策略后训练与离线评估高度依赖可靠的推荐世界模型——既需要可执行的交互环境，也需要能忠实反映真实用户长期反应的用户模拟器。现有资源在数据与评测两个层面仍存在明显缺口：Amazon Reviews、Qilin、RL4RS 等离线日志大多缺少决策时的视觉界面上下文或完整闭环动作空间；OPeRA、USB 等近期交互式购物基准虽然引入了视觉痕迹和完整动作，但只停留在单次会话内（平均约 11–13 步），缺乏跨会话的长期用户行为演进；而在评测上，主流方法仍过度依赖单步 next-action 一致性，无法检验模拟器自由 rollout 时是否保留了用户的长期行为模式与群体异质性，也极少验证离线模拟得出的策略优劣能否与真实生产环境中的 A/B 测试结果一致。

即便有了真实长程数据，训练高保真用户模拟器本身也面临三大优化障碍：首先是行为失校准，LLM 模拟器在长程 rollout 中容易偏离真实用户的点击、加购和退出分布；其次是监督稀疏，现有 SFT 或基于精确匹配奖励的强化学习（如 Shop-R1、Customer-R1）只奖励唯一记录动作，把合理替代行为与无效行为一视同仁，且响应级标量奖励难以提供细粒度信用分配；最后是曝光偏差（exposure bias），teacher forcing 仅在真实历史前缀上训练，导致模型在推理时面对自生成前缀容易产生误差累积。

针对基准缺口与训练瓶颈，作者一方面依托亚洲大型电商平台的脱敏日志与离线 React 渲染环境构建了覆盖单会话与跨会话的长程交互基准 UserArena，并设计了从格式合规到线上 A/B 效应对齐的五级评测协议；另一方面，**核心 idea：提出在策略轨迹蒸馏（On-Policy Trajectory Distillation, OPTD），从完整训练轨迹中抽取不含具体动作泄漏的轨迹级意图作为冻结教师的特权上下文，在学生自采样的响应前缀上提供逐 token 稠密概率监督，并通过逐 token 置信域将意图引导限制在可观测状态支持的散度预算内。**

## 方法详解

### 整体框架

本文工作由两部分组成：一是交互式推荐用户模拟基准与五级评测协议（UserArena），二是面向长程行为保真度的在策略轨迹蒸馏训练方法（OPTD）。在 UserArena 中，每个交互步骤对齐用户画像、历史交互、双列推荐流或商品详情页的视觉截图与结构化文本状态，支持 13 类完整购物动作并在单会话与跨会话两个维度上进行 Replay 与 Rollout 评测。在 OPTD 中，训练先通过标准 SFT 热身得到初始模型并冻结为教师，随后在真实状态上由当前学生策略自采样响应，由冻结教师分别在「带轨迹级意图」和「无意图」条件下计算逐 token 分布，经置信域插值构造正则化目标，最后联合广义 Jensen-Shannon 散度蒸馏损失与真实动作 grounding 损失更新学生参数。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["真实电商跨会话轨迹<br/>用户画像 + 视觉/文本状态 + 13类动作"] --> B["交互环境与五级评测协议<br/>Replay(L0-L1) / Rollout(L0, L2-L4) + 线上A/B"]
    A --> C["在策略自采样<br/>学生策略基于真实状态生成响应前缀"]
    A --> D["轨迹级意图提取<br/>大模型从完整轨迹抽取抽象偏好锚点"]
    C --> E["逐Token置信域正则化<br/>冻结教师对比有意图/无意图分布并二分限幅"]
    D --> E
    E --> F["联合蒸馏与真实动作校准<br/>JSD稠密蒸馏 + 真实响应Teacher-Forcing"]
    F --> G["高保真长程用户模拟器<br/>推理时不输入特权意图"]
```

### 关键设计

**1. 交互环境与五级评测协议：覆盖单步到线上 A/B 效应的全链路保真度检验**

为解决现有基准缺少视觉上下文、跨会话长程依赖与真实线上校验的问题，UserArena 基于真实电商平台的 11,010 名用户、64,729 个会话、577,670 条动作与 566,102 件商品，通过离线 React 环境重建双列推荐流与商品详情页，并完整覆盖 13 类购物动作（涵盖信息流上下滑动、点击商品、详情页滑动、查看评论、返回信息流、加购、购买、结束会话等）。当模拟器滑动信息流时，环境从预渲染长图中裁剪对应视口；点击任意曝光商品（包括真实用户未点击的商品）都能打开交互式详情页。针对长程评估，基准将 5,768 名用户的 59,378 个会话按时间顺序串联为跨会话轨迹，平均每名用户 10.29 个会话、86.36 步动作，且相邻会话有 57.8% 会重访前序品类。

在此基础上，评测协议区分 Replay（在真实日志每步状态上单步预测，避免误差累积）与 Rollout（自由闭环交互至会话结束）两种模式，按作用域递进设立五个层级：L0（环境合规）统计 Replay/Rollout 下的可执行合法动作率 RVA 与 OVA；L1（局部行为保真）在 Replay 下计算动作类别 Macro-F1 与剔除四类滑动后的目标匹配准确率 Acc.；L2（序列行为保真）在 Rollout 下通过详情页首次决策分布的 Jensen-Shannon 散度（DM-JSD）和会话平均步数误差（TE）衡量长程动态；L3（个性化群体保真，PF）按历史活跃度、购买倾向和品类广度划分用户群体，在 8 个行为签名块（会话长度、动作分布、信息探索深度、进页率、返回率、转化率、品类与价格分布）上比较真实与模拟群体的差异，要求模拟器保留群体异质性而非仅拟合全局均值；L4（结果保真）衡量点击率误差 $\Delta\text{CTR}$、加购率误差 $\Delta\text{ACR}$ 与会话终态分布散度 T-JSD，并进一步引入受控生产 A/B 测试的同一对排序策略，用离线模拟与线上真实 $\Delta\text{PV-CTR}$ 的比值（效应比）和距 1 的绝对偏差（效应误差）检验模拟结论的真实可用性。

**2. 在策略自采样：在学生自身生成前缀上学习以缓解曝光偏差**

传统 SFT 采用 teacher forcing，每步预测都条件在真实记录的动作前缀上，导致推理阶段一旦生成略微偏离的理由或格式，后续 token 便进入训练未见分布而产生雪崩式误差。OPTD 将待训练的用户模拟器视作学生策略 $\pi_\theta(y \mid x)$，在每个训练步从真实日志分布抽取观测状态 $x_t$ 后，直接让当前学生策略执行一步 rollout，自采样生成包含第一人称理由和结构化动作的完整响应 $y_t = (y_{t,1}, \dots, y_{t,|y_t|}) \sim \pi_\theta(\cdot \mid x_t)$。随后由冻结教师在学生自己的前缀 $y_{t,<k}$ 上逐位置给出下一 token 目标分布，使优化直接覆盖推理时会遇到的自生成前缀，从源头缩小训练与自回归推理之间的分布差异。

**3. 轨迹级意图提取：用特权抽象锚点向冻结教师注入长程连贯性**

单步观测状态往往不足以决定用户在长程购物中的偏好延续与决策阈值，但直接把未来页面或记录动作喂给学生会导致推理期不可用或信息泄漏。OPTD 使用大语言模型抽取器（Qwen3.5-397B）对完整训练轨迹 $\tau_u$ 生成结构化的轨迹级意图 $z_u = E(\tau_u)$，包含偏好、顾虑、信息需求、比较标准和条件决策倾向等互补类型锚点。为防止 $z_u$ 退化为单步标准答案，抽取与校验规则严格排除具体动作、特定商品及 ID、精确价格、最终结果、未来页面内容及证据步号。训练时，仅将 $z_u$ 拼接给冻结的 SFT 教师模型以计算有意图条件分布 $q^{\text{int}}_{t,k}(v) = P_\phi(v \mid x_t, z_u, y_{t,<k})$，而学生模型在训练和推理中都完全看不到 $z_u$，只能通过教师的逐 token 软分布间接吸收跨步意图信号。

**4. 逐 Token 置信域正则化：将特权意图引导限制在可观测状态的散度预算内**

如果某些 token 上特权意图 $z_u$ 对教师分布的改变过于剧烈，强迫只能看到当前状态 $x_t$ 的学生去拟合这种分布会引入不可预测的噪声或幻觉。为此，OPTD 在同一状态与学生前缀上再查询一次不带 $z_u$ 的同一冻结教师，得到无意图参考分布 $q^{\text{ref}}_{t,k}(v) = P_\phi(v \mid x_t, y_{t,<k})$，并在对数概率空间中构造几何插值分布：

$$
q^{(\lambda)}_{t,k}(v) = \mathrm{softmax}\!\Big(\log q^{\text{ref}}_{t,k}(v) + \lambda\big(\log q^{\text{int}}_{t,k}(v) - \log q^{\text{ref}}_{t,k}(v)\big)\Big)
$$

由于 $D_{\mathrm{KL}}\big(q^{(\lambda)}_{t,k}\,\|\,q^{\text{ref}}_{t,k}\big)$ 随 $\lambda \in [0, \lambda_{\max}]$ 单调不减，OPTD 在每个 token 位置通过 8 轮二分搜索求取满足散度预算 $\epsilon$ 的最大可行插值系数 $\lambda_{t,k} = \max\{\lambda \in [0, \lambda_{\max}] : D_{\mathrm{KL}}(q^{(\lambda)}_{t,k} \| q^{\text{ref}}_{t,k}) \le \epsilon\}$，以插值后的 $q^{(\lambda_{t,k})}_{t,k}$ 作为最终正则化监督目标。这样在意图与当前可观测状态相容时保留最大引导强度，而在意图依赖未来隐含信息时自动回退到可观测参考分布，防止过拟合训练期特权上下文。

**5. 联合蒸馏与真实动作校准：稠密分布匹配叠加状态级锚定**

为避免精确匹配奖励对合理替代行为的惩罚，同时防止纯在策略蒸馏在多轮迭代中逐渐漂离真实动作格式，OPTD 将损失设计为蒸馏项与 grounding 项的加权和：

$$
\mathcal{L} = \mathcal{L}_{\mathrm{dist}} + \gamma\,\mathcal{L}_{\mathrm{GT}}
$$

其中蒸馏项 $\mathcal{L}_{\mathrm{dist}}$ 在学生自采样响应的每个 token 上最小化正则化教师目标 $q_{t,k}$ 与学生分布 $p_{t,k}$ 之间的广义 Jensen-Shannon 散度 $\mathrm{JSD}_\beta(q_{t,k} \| p_{t,k})$（实验中取 $\beta=0.5$，即标准有界 JSD，避免局部极端分歧产生无界梯度）；grounding 项 $\mathcal{L}_{\mathrm{GT}}$ 则在同一批次真实状态上对真实记录响应施加标准 teacher-forced 负对数似然损失，用较小权重 $\gamma=0.1$ 锚定单步格式、理由风格与终止符输出。

### 损失函数 / 训练策略

所有可训练基线与 OPTD 均以 Qwen3.5-2B（最大上下文 32k，GUI 图像上限 200,704 像素）为统一基座，先使用 Qwen3.5-397B 为真实动作补全简短的第一人称理由并完成同格式 SFT 热身；OPTD 冻结该 SFT 检查点作为教师并从中初始化学生，采用 ROLL + vLLM（在策略采样）+ Megatron-Core（BF16 分布式训练）框架。关键超参包括：峰值学习率 $2 \times 10^{-5}$（⚠️ 原文附录 B.3 文本解析为 `2\times 10`，指数位缺失，以原文 PDF 为准）、Adam 优化器、零权重衰减、线性预热与衰减、$\beta=0.5$、$\gamma=0.1$、$\lambda_{\max}=1$、置信域预算 $\epsilon=0.02$（8 步二分搜索误差 $\le 1/256$）。推理阶段 Replay 使用贪心解码，Rollout 使用 temperature 1.0、top-p 0.95，单次决策上限 512 tokens，单会话与跨会话最大执行步数分别截断在 31 步与 42 步。

## 实验关键数据

### 主实验

所有方法在相同基座（Qwen3.5-2B）下对比文本类（RecAgent、Agent4Rec、SimUSER、Shop-R1、Customer-R1、AlignUSER）与 GUI 类（A/B Agent、STA）代表模拟器。下表汇总单会话与跨会话的核心 L0–L4 结果：

| 设置 | 方法 | 模态 | RVA ↑ | OVA ↑ | F1 ↑ | Acc. ↑ | DM-JSD ↓ | TE ↓ | PF ↑ | ΔCTR ↓ | ΔACR ↓ | T-JSD ↓ |
|------|------|------|-------|-------|------|--------|----------|------|------|--------|--------|---------|
| 单会话 | Customer-R1 | Text | 0.9673 | 0.9866 | 0.4108 | 0.3114 | 0.1954 | 2.86 | 0.7382 | 0.0227 | 0.3997 | 0.2810 |
| 单会话 | AlignUSER | Text | 0.9902 | 0.9987 | 0.3276 | 0.2504 | 0.1973 | 6.47 | 0.6424 | 0.1049 | 0.3739 | 0.3191 |
| 单会话 | A/B Agent | GUI | 0.4113 | 0.6302 | 0.1017 | 0.0157 | 0.6699 | 9.68 | 0.6459 | 0.0291 | 0.2039 | 0.8205 |
| 单会话 | STA | GUI | 0.9856 | 0.9768 | 0.4030 | 0.2899 | 0.0245 | 1.77 | 0.7958 | 0.1080 | 0.1880 | 0.1519 |
| 单会话 | **OPTD (本文)** | GUI | 0.9773 | 0.9712 | **0.4178** | **0.3204** | **0.0156** | **1.72** | **0.8692** | **0.0026** | **0.0430** | **0.0387** |
| 跨会话 | Shop-R1 | Text | 0.9476 | 0.9920 | 0.3533 | 0.1975 | 0.1310 | 1.35 | 0.8739 | 0.0905 | 0.3514 | 0.0941 |
| 跨会话 | Customer-R1 | Text | 0.9531 | 0.9871 | 0.3415 | 0.1902 | 0.0574 | 1.91 | 0.8628 | 0.0407 | 0.1515 | 0.0244 |
| 跨会话 | AlignUSER | Text | 0.9545 | 0.9864 | 0.3172 | 0.1933 | 0.0370 | 2.11 | 0.8732 | 0.0485 | 0.1461 | 0.0099 |
| 跨会话 | STA | GUI | 0.9563 | 0.9830 | **0.3556** | 0.2919 | 0.0465 | 0.81 | 0.8911 | **0.0099** | 0.1577 | 0.0173 |
| 跨会话 | **OPTD (本文)** | GUI | 0.9578 | 0.9792 | 0.3456 | **0.2969** | **0.0284** | **0.72** | **0.8929** | 0.0357 | **0.1399** | **0.0077** |

### 消融实验

在真实生产 A/B 验证中，作者将固定 10,000 名用户均分到同一对排序策略（控制组与实验组），对比各模拟器离线复现线上 $\Delta\text{PV-CTR}$ 的能力：

| 模拟器 | ΔPV-CTR 效应比（越近 1× 越好） | 效应误差 ↓ | 说明 |
|--------|--------------------------------|------------|------|
| Qwen3.5-2B (未微调) | 0.004× | 0.996 | 几乎无法反映排序策略变化 |
| AlignUSER | 0.020× | 0.980 | 严重低估线上策略差异 |
| Shop-R1 | 0.162× | 0.838 | 文本类 RL 模拟器仍明显衰减 |
| Customer-R1 | 0.191× | 0.809 | 加入画像后略有提升但仍衰减 |
| STA | 0.297× | 0.703 | GUI 类 RL 模拟器次优 |
| GPT-6-Sol (通用大模型) | 1.576× | 0.576 | 未经行为校准，过度放大策略效应 |
| GPT-6-Luna (通用大模型) | 2.154× | 1.154 | 通用能力强但严重高估线上反应 |
| **OPTD (本文)** | **0.713×** | **0.287** | 最接近线上真实效应，误差较次优降低 50.2% |

组件消融（Figure 3a，正文报告相对趋势，具体数值见原文柱状图）：

| 消融配置 | 核心结论 |
|----------|----------|
| w/o SFT | 四个层级退化最剧烈，说明 SFT 热身对指令遵循和合法动作生成不可或缺 |
| w/o on-policy | 改回离线日志前缀蒸馏后性能下降，验证暴露学生自生成前缀对长程 rollout 的必要性 |
| w/o intent | 去掉教师侧轨迹级意图后长程保真度下降，说明跨步意图能有效注入全局行为倾向 |
| w/o trust region | 取消逐 token 散度预算后性能受损，验证限制特权上下文偏移可避免过拟合 |
| w/o grounding | 去掉真实响应 teacher-forcing 锚定项后部分指标下降，说明需保留单步格式与动作校准 |

### 关键发现
- **全层级一致领先且长程优势显著**：OPTD 在单会话 8 项 L1–L4 指标全部第一，跨会话 5 项第一、2 项第二；尤其在单会话结果保真（$\Delta\text{CTR}=0.0026$、$\Delta\text{ACR}=0.0430$、T-JSD$=0.0387$）和跨会话序列/群体保真（DM-JSD$=0.0284$、TE$=0.72$、PF$=0.8929$）上拉开明显差距。
- **通用大模型不等于行为校准**：在生产 A/B 验证中，GPT-6-Sol（1.576×）和 GPT-6-Luna（2.154×）反而大幅高估排序策略变化带来的点击增益，而多数专用基线严重低估（0.020×–0.297×）；这说明仅有强大通用推理能力不足以替代面向真实交互分布的行为校准。
- **图灵式人类评测与推理效率双优**：在 200 对盲测轨迹的图灵式人工评估中（3 名标注者，Fleiss' $\kappa=0.528$），OPTD 的人类识破率最低（Human win 38.7%）、模型欺骗率最高（Model win 26.3%），优于 Customer-R1、STA 与 A/B Agent；效率分析表明 OPTD 的单步总 token 消耗整体低于 STA，延迟曲线基本持平，高保真并未以推理开销膨胀为代价。

## 亮点与洞察
- **面向世界模型验证的五级递进评测与生产 A/B 闭环**：相比只测单步准确率或纯合成环境，UserArena 把格式合规、单步预测、序列转移、分群个性化、终端结果与真实线上排序 A/B 效应串联在同一套协议里，直接回答了「离线模拟结论能不能信」这一推荐系统落地核心问题。
- **特权上下文 + 逐 token 置信域的在策略蒸馏范式**：通过冻结同一 SFT 教师并对比「带未来摘要 vs 无未来摘要」的逐 token 分布，再以二分法约束 KL 散度预算，把原本只在训练期可见的长程意图安全地蒸馏进只看当前状态的学生模型，既解决了稀疏奖励和曝光偏差，又避免了特权信息泄漏导致的幻觉。
- **强可迁移性**：OPTD 这种「事后轨迹抽象意图 → 冻结教师双查询置信域插值 → 学生自采样前缀 JSD 蒸馏」的框架不依赖电商特定结构，可直接迁移到多轮对话用户模拟、GUI 操作智能体模仿学习以及任何存在长程隐含意图且需闭环 rollout 的序列决策任务。

## 局限与展望
- **与真实线上效应仍有 28.7% 差距**：尽管 OPTD 已经是最接近生产 A/B 结果的模拟器（0.713×），但仍低估了 28.7% 的真实策略效应，且当前生产 A/B 验证仅覆盖一对排序策略和 PV-CTR 指标，尚未验证对多目标（如成交额、长期留存）或多策略排序一致性的校准能力。
- **单步在策略采样与品类分布偏差**：OPTD 训练时每次仅从真实状态出发做一步响应自采样（而非多步环境闭环 rollout），仍未完全消除跨步状态转移的分布偏移；此外，数据集中服饰品类占点击量的 54.90%，跨非服饰长尾品类的泛化表现值得进一步检验。
- **依赖离线预渲染与强模型预处理**：环境依赖预渲染商品页和离线 React 重建，难以直接评测实时动态生成的推荐文案或全新 UI 形态；同时轨迹意图抽取与 SFT 理由合成依赖 Qwen3.5-397B 等超大模型，后续可探索更轻量的意图表示或在线自适应偏好更新以支持更长周期的兴趣漂移。

## 相关工作与启发
- **vs OPeRA / USB**：两者同样引入真实购物视觉痕迹和完整动作空间，但只覆盖单次会话（平均 11–13 步）且缺少生产 A/B 对照；UserArena 将交互视野扩展至平均 10.29 个会话、86.36 步的跨会话轨迹，并补齐了群体个性化（L3）与生产 A/B 验证。
- **vs Shop-R1 / Customer-R1 / STA**：三者通过 SFT + 强化学习（如 GRPO）优化购物模拟器，但受限于精确匹配或响应级稀疏标量奖励；OPTD 改为在学生自生成前缀上进行逐 token 稠密 JSD 蒸馏，并注入带置信域约束的轨迹级意图，在单/跨会话保真度与线上效应复现上均显著占优。
- **vs RecAgent / Agent4Rec / AlignUSER**：这些文本/记忆驱动的模拟框架侧重提示工程、反思记忆或反事实数据增强，但在长程闭环 rollout 和视觉界面感知上校准不足，面对线上排序策略变动时响应严重衰减。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 基准补齐了跨会话视觉交互与生产 A/B 验证的关键空白，OPTD 将特权轨迹意图与逐 token 置信域在策略蒸馏结合得简洁自然。
- 实验充分度: ⭐⭐⭐⭐⭐ 单/跨会话五级指标、真实生产 A/B 验证、五项组件消融、盲测图灵人工评估与推理开销分析一应俱全。
- 写作质量: ⭐⭐⭐⭐☆ 结构清晰、指标定义与实现细节完备，少量附录排版（如学习率指数与部分公式下标渲染）需以原文 PDF 核对。
- 价值: ⭐⭐⭐⭐⭐ 对推荐系统世界模型、离线策略评测及长程用户模拟后训练具有很高的工程与研究参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] From Recall to Forgetting: Benchmarking Long-Term Memory for Personalized Agents](../../ACL2026/recommender/from_recall_to_forgetting_benchmarking_long-term_memory_for_personalized_agents.md)
- [\[ACL 2026\] HORIZON: A Benchmark for in-the-wild User Behaviour Modeling](../../ACL2026/recommender/horizon_a_benchmark_for_in-the-wild_user_behaviour_modeling.md)
- [\[NeurIPS 2025\] Wide-Horizon Thinking and Simulation-Based Evaluation for Real-World LLM Planning with Multifaceted Constraints](../../NeurIPS2025/recommender/wide-horizon_thinking_and_simulation-based_evaluation_for_real-world_llm_plannin.md)
- [\[ICLR 2026\] ProPerSim: Developing Proactive and Personalized AI Assistants through User-Assistant Simulation](../../ICLR2026/recommender/propersim_developing_proactive_and_personalized_ai_assistants_through_user-assis.md)
- [\[ICLR 2026\] In Agents We Trust, but Who Do Agents Trust? Latent Source Preferences Steer LLM Generations](../../ICLR2026/recommender/in_agents_we_trust_but_who_do_agents_trust_latent_source_preferences_steer_llm_g.md)

</div>

<!-- RELATED:END -->
