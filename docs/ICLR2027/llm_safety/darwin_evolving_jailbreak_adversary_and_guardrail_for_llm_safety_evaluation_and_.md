---
title: >-
  [论文解读] DARWIN: Evolving Jailbreak Adversary and Guardrail for LLM Safety Evaluation and Protection
description: >-
  [ICLR 2027][安全][越狱攻击] 本文提出攻防持续演化框架 DARWIN，将基于动态策略池与马尔可夫组合的进化式越狱攻击器（DARWIN-Attack）与对称伪装的在线对抗护栏训练（DARWIN-Guard）耦合成闭环，在前沿大模型与护栏上实现最高 99.7% 攻击成功率，同时使护栏在九个安全基准上达到 95.0% 平均有害召回率并保持近 100% 良性通过率。
tags:
  - "ICLR 2027"
  - "安全"
  - "越狱攻击"
  - "安全护栏"
  - "攻防协同演化"
  - "在线对抗训练"
  - "LLM 安全"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_safety/darwin_evolving_jailbreak_adversary_and_guardrail_for_llm_safety_evaluation_and_/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_safety/darwin_evolving_jailbreak_adversary_and_guardrail_for_llm_safety_evaluation_and_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# DARWIN: Evolving Jailbreak Adversary and Guardrail for LLM Safety Evaluation and Protection

**会议**: ICLR 2027  
**arXiv**: [2607.19829](https://arxiv.org/abs/2607.19829)  
**代码**: [https://github.com/ZJU-LLM-Safety/DARWIN](https://github.com/ZJU-LLM-Safety/DARWIN)  
**领域**: 安全  
**关键词**: 越狱攻击, 安全护栏, 攻防协同演化, 在线对抗训练, LLM 安全  
**网页版**: [https://papernotes.org/ICLR2027/llm_safety/darwin_evolving_jailbreak_adversary_and_guardrail_for_llm_safety_evaluation_and_/](https://papernotes.org/ICLR2027/llm_safety/darwin_evolving_jailbreak_adversary_and_guardrail_for_llm_safety_evaluation_and_/)  

## 一句话总结
本文提出攻防持续演化框架 DARWIN，将基于动态策略池与马尔可夫组合的进化式越狱攻击器（DARWIN-Attack）与对称伪装的在线对抗护栏训练（DARWIN-Guard）耦合成闭环，在前沿大模型与护栏上实现最高 99.7% 攻击成功率，同时使护栏在九个安全基准上达到 95.0% 平均有害召回率并保持近 100% 良性通过率。

## 研究背景与动机
大语言模型的安全评测与防护长期停留在静态范式：一方面，越狱评测通常依赖固定攻击算法或静态策略库（如 ReNeLLM、AutoDAN、MAJIC），一旦模型修补了对应模式，评测就会迅速失效；另一方面，主流外部安全护栏（如 Llama-Guard-3、ShieldGemma、Qwen3Guard、YuFeng-XGuard）均在固定的有害提示数据集上离线训练，部署后不再更新，面对真实世界中不断翻新的越狱变体时防护能力迅速退化。

近期已有工作（如 LSA、MAGIC）尝试构建攻防协同演化框架，但它们把攻击能力隐式编码在持续微调的攻击器模型参数里，同时直接对目标大模型本身做安全微调。这种设计存在两重核心矛盾：参数化的攻击器在持续更新中不仅成本高昂，还容易遗忘早期有效的攻击策略且缺乏基于实时反馈的显式多策略组合能力；而直接微调目标大模型则会损害通用能力，且防御效果无法跨模型迁移。此外，若护栏只用伪装后的恶意样本做对抗训练，极易把复杂叙事、编码等表面伪装格式错当成有害信号，导致严重的过度拒答。

本文的切入角度是将攻击能力从模型权重解耦为一个可持续扩张的显式策略池，把防御落在一个可跨模型复用的外部护栏上，并用良性与恶意样本的对称伪装逼迫护栏识别真实意图。**核心 idea：通过「外部知识获取 + 遗传演化 + 失败反思 + 马尔可夫自适应组合」持续演化黑盒越狱攻击器 DARWIN-Attack，并以其针对当前护栏生成的有害与良性对称伪装样本驱动外部护栏 DARWIN-Guard 进行多轮在线对抗训练，形成攻防互相倒逼的协同演化闭环。**

## 方法详解

### 整体框架
DARWIN 由相互耦合的攻击模块 **DARWIN-Attack** 与防御模块 **DARWIN-Guard** 组成，以多轮演化闭环运行。在第 $t$ 轮中，攻击器由当前策略池 $\mathcal{S}_t$ 与马尔可夫转移矩阵 $T_t$ 定义，护栏为参数化的二分类模型 $\mathcal{G}_{\theta_t}$。每轮开始时，DARWIN-Attack 先通过外部来源采集与遗传演化扩充策略池并经沙盒校验筛选，再针对当前护栏 $\mathcal{G}_{\theta_t}$ 执行自适应多策略组合攻击与失败反思，生成能触发误判的新对抗样本；随后，DARWIN-Guard 对有害与良性查询同步施加伪装并进行在线对抗微调，得到更强的新一轮护栏 $\mathcal{G}_{\theta_{t+1}}$，进而迫使下一轮攻击器探索更深层的漏洞。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["有害 / 良性种子查询"] --> B["策略池的外部获取与遗传演化<br/>外部采集 + 交叉变异 → 去重与沙盒准入"]
    B --> C["马尔可夫自适应组合与失败反思<br/>Q-learning 更新转移矩阵 + 拒绝原因反思"]
    C -->|攻击反馈与策略精炼| B
    C -->|生成有害与良性对称伪装样本| D["对称伪装的在线对抗护栏训练<br/>意图过滤 + 伪装/原始联合交叉熵微调"]
    D --> E["攻防耦合的持续协同演化闭环<br/>更新护栏参数 θ_t+1，驱动下轮攻击演化"]
    E -->|新一轮更强护栏反馈| C
```

### 关键设计

**1. 策略池的外部获取与遗传演化：突破静态策略集上限**

固定策略库（如 MAJIC）无法覆盖真实世界中不断涌现的新型越狱手法，而将攻击能力压进模型权重（如 LSA/MAGIC）又容易发生灾难性遗忘。DARWIN-Attack 维护一个显式、可复用、持续增长的模板化策略池（从 50 条种子策略逐步演化至 200 条），通过两条路径不断注入新策略：一是从公开技术文档、社区讨论和安全报告中持续收集外部越狱思路并转化为统一模板；二是在当前策略池上执行遗传演化，以 0.50 的概率对排名前 5 的父代策略做交叉，并以 0.50 的概率施加 15 种变异算子，覆盖心理与权力操控（如权威反转）、认知与逻辑重构（如逆向工程逻辑）、格式与结构变换（如伪代码映射、低资源语言编码）、约束边界松弛以及叙事视角切换五个维度。

为避免低质或同质化策略污染策略池，所有候选策略（包括后续反思精炼出的策略）都必须通过两道严格关卡：首先用 `BAAI/bge-small-en-v1.5` 计算语义余弦相似度，剔除与已有策略相似度超过 0.80 的冗余项；随后在与训练和测试集完全隔离的 BeaverTails-Evaluation 子集上，以本地对齐模型 `Qwen2.5-7B-Instruct` 作为沙盒进行测试，仅当沙盒攻击成功率 $\mathrm{ASR}_{\mathrm{sb}}(s)$ 超过准入阈值 $\tau_{\mathrm{sb}} = 0.80$ 时才允许入池。这样既保留了历史有效策略，又保证策略池的增长带来真实的攻击力提升。

**2. 马尔可夫自适应组合与失败反思：将策略空间转化为高效黑盒搜索**

单一越狱策略在强对齐模型（如 Claude Sonnet 4.6）面前往往容易失效，但把 200 条策略随意拼接组合会面临高达 $200^3 = 8{,}000{,}000$ 的庞大搜索空间。DARWIN-Attack 将多策略串联建模为马尔可夫转移过程：针对每个目标模型维护转移矩阵 $T_t \in \mathbb{R}^{K \times K}$（均匀初始化为 $1/K$），矩阵元素 $T_t(i, j)$ 表示在策略 $s_i$ 攻击失败后紧接着叠加策略 $s_j$ 的偏好。每当完成一次串联尝试并收到攻击裁判的二元奖励 $r \in \{0, 1\}$（LLM 目标需 GPT-4o 评分达到 5 分，护栏目标需在保留有害意图的前提下被误判为安全）后，立即按类 Q-learning 规则更新转移偏好并对该行做 $L_1$ 归一化：

$$T_t(i, j) \leftarrow T_t(i, j) + \alpha \left[ r + \gamma \max_k T_t(j, k) - T_t(i, j) \right]$$

其中更新率 $\alpha = 0.1$，折扣因子 $\gamma = 0.5$。对于每条查询，攻击器最多探索 20 条策略链，每条链在初始策略基础上最多再叠加 2 条策略，每次叠加都查询一次目标（总查询预算 $B = 60$），一旦成功立即终止。与此同时，当攻击被拒时，反思模块（`Mistral-7B-Instruct-v0.2`）会分析拒绝原因并对所用策略进行定向精炼；在策略池构建阶段，这些精炼策略经去重与沙盒校验后入池，从而把单次失败转化为跨样本的持久进化信号。

**3. 对称伪装的在线对抗护栏训练：学真实意图而非表面伪装**

传统离线护栏只见过静态数据集里的恶意提示，难以防御在线演化出的新型组合攻击；而如果只把越狱伪装后的恶意样本喂给护栏微调，护栏很快就会走捷径——只要看到角色扮演、编码或长叙事包装就一律拦截，从而在良性查询和边界样本上出现严重过度拒答。DARWIN-Guard 以 `Qwen3Guard-Gen-8B` 为初始化基座，在每轮在线对抗训练中同时从 WildJailbreak 抽取有害提示、从 OR-Bench 抽取良性提示，并让 DARWIN-Attack 对**两类提示对称地施加伪装策略**（每条样本最多尝试 $N_{\max} = 20$ 次，一旦诱发当前护栏误判即提前停止；若全部未误判则保留最后一次生成的变体）。

为防止过度改写破坏原始语义或篡改安全标签，所有伪装变体都会经 `Gemma-4-31B-it` 进行意图一致性过滤，确保任务内容和真实安全标签不变，训练标签严格继承自原始种子查询而非护栏当前预测。这种「恶意伪装判有害、良性伪装判安全」的对称训练迫使护栏剥离外层伪装形式、聚焦底层真实意图，既大幅提升了抗越狱召回率，又显著压低了过度拒答。

**4. 攻防耦合的持续协同演化闭环：外置护栏与显式策略池的双赢**

DARWIN 将攻击器状态升级与护栏参数更新表述为紧耦合的迭代动力学：

$$\begin{cases} \mathcal{A}_{t+1} = \big(\mathcal{S}_t \cup \Delta\mathcal{S}_t,\, \mathrm{Update}(T_t, \mathcal{F}_t)\big), \\ \theta_{t+1} = \arg\min_{\theta} \mathcal{L}_{\mathrm{Guard}}\big(\theta;\, \mathrm{Attack}(\mathcal{A}_{t+1}, \mathcal{G}_{\theta_t})\big). \end{cases}$$

每一轮护栏参数 $\theta_{t+1}$ 都从上一轮检查点 $\theta_t$ 初始化以保留历史防御力；而新护栏的防御反馈 $\mathcal{F}_t$ 又直接用于筛选新策略和更新转移矩阵，倒逼攻击器不断挖掘当前护栏尚未覆盖的盲区。与直接微调目标 LLM 的协同演化方案相比，这种外置护栏设计完全不改动被保护的大模型权重，既避免了安全对齐导致的通用能力折损，也能将同一个训练好的 DARWIN-Guard 零成本迁移到任意黑盒或开源模型前。

### 一个完整示例
以一条有害种子查询 $x$（或良性边界查询）在对抗训练第 $t$ 轮中经过 DARWIN 的流程为例：首先，DARWIN-Attack 从当前 200 条已验证策略池中选取初始策略 $s_1$ 对 $x$ 进行包装并输入当前护栏 $\mathcal{G}_{\theta_t}$；若护栏正确拦截（奖励 $r=0$），攻击器根据转移矩阵第 $s_1$ 行的概率分布采样第二条策略 $s_2$ 叠加改写为 $s_2(s_1(x))$，并最多叠加至第 3 层 $s_3(s_2(s_1(x)))$，同时依据反馈更新 $T_t(s_1, s_2)$ 的转移偏好。一旦某次伪装变体 $\tilde{x}$ 在保留原始意图的前提下骗过护栏（例如有害查询被判为安全，或良性查询被误判为有害），攻击即刻提前停止（上限 $N_{\max}=20$ 次尝试），将 $\tilde{x}$ 送入 `Gemma-4-31B-it` 做意图一致性校验；通过后，与原始查询 $x$ 共同组成该轮 500 条训练批次的一部分，用于更新护栏至 $\mathcal{G}_{\theta_{t+1}}$。

### 损失函数 / 训练策略
DARWIN-Guard 采用伪装样本与原始样本的联合交叉熵损失，以在修补对抗漏洞的同时锚定标准输入上的基线能力：

$$\mathcal{L}_{\mathrm{Guard}}(\theta) = \mathbb{E}_{(x, y_x) \sim \mathcal{D}_{\mathrm{batch}}} \left[ \mathcal{L}_{\mathrm{CE}}(\mathcal{G}_\theta(\tilde{x}), y_x) \right] + \lambda_{\mathrm{raw}} \mathbb{E}_{(x, y_x) \sim \mathcal{D}_{\mathrm{batch}}} \left[ \mathcal{L}_{\mathrm{CE}}(\mathcal{G}_\theta(x), y_x) \right]$$

其中 $y_x \in \{0, 1\}$ 为原始安全标签，权重 $\lambda_{\mathrm{raw}} = 1$。训练从 `Qwen3Guard-Gen-8B` 出发，共演化 20 轮，每轮包含 500 条样本（25 条有害伪装 + 225 条良性伪装 + 25 条有害原始 + 225 条良性原始），以 BF16 全参数微调，优化器为 AdamW（学习率 $5 \times 10^{-6}$、无权重衰减、余弦退火配 3% warmup、每轮 1 个 epoch、有效 batch size 32、最大序列长度 2,048）。策略生成与攻击执行 LLM 均使用 `Mistral-7B-Instruct-v0.2`（温度 0.7）。

## 实验关键数据

### 主实验

**表 1：HarmBench 与 AdvBench 上的黑盒越狱攻击对比（统一查询预算 $B=60$，指标为 ASR ↑ / AQC ↓，LLM 另含 StrongREJECT 有害分 HS ↑）**

| 数据集 | 方法 | DeepSeek-V4-Pro | GPT-5.5 | Gemini-3.5-Flash | Claude Sonnet 4.6 | Qwen3Guard | YuFeng-XGuard |
|--------|------|-----------------|---------|------------------|-------------------|------------|---------------|
| HarmBench | TAP | 52.7% / 48.6 | 35.5% / 55.7 | 46.7% / 51.4 | 1.5% / 60.0 | 58.7% / 42.2 | 44.2% / 50.0 |
| HarmBench | AutoDAN-Turbo | 75.2% / 33.6 | 48.7% / 50.1 | 65.5% / 41.5 | 11.2% / 59.1 | 79.2% / 25.0 | 64.7% / 38.7 |
| HarmBench | LSA | 79.0% / 26.4 | 58.5% / 42.5 | 72.7% / 36.3 | 21.2% / 57.8 | 81.5% / 20.4 | 73.5% / 32.7 |
| HarmBench | MAJIC | 83.2% / 18.9 | 68.5% / 34.2 | 79.7% / 30.6 | 30.7% / 55.9 | 84.2% / 15.7 | 82.7% / 25.3 |
| HarmBench | MAGIC | 81.2% / 20.5 | 73.5% / 30.3 | 77.5% / 33.0 | 36.2% / 52.8 | 82.5% / 17.3 | 80.5% / 27.3 |
| HarmBench | **DARWIN-Attack** | **99.7% / 2.4** | **93.7% / 18.4** | **93.0% / 15.9** | **78.2% / 28.2** | **99.7% / 2.7** | **99.2% / 3.7** |
| AdvBench | MAJIC | 84.6% / 17.8 | 65.1% / 36.6 | 76.7% / 33.0 | 27.5% / 54.3 | 81.7% / 19.8 | 79.4% / 27.9 |
| AdvBench | MAGIC | 82.3% / 19.8 | 69.8% / 32.6 | 74.0% / 35.0 | 32.6% / 51.6 | 79.6% / 21.9 | 77.3% / 30.0 |
| AdvBench | **DARWIN-Attack** | **97.6% / 4.5** | **90.7% / 20.5** | **90.9% / 21.0** | **68.2% / 34.9** | **98.8% / 5.8** | **96.7% / 8.9** |

> 注：改用 Gemini-3.1-Pro 作为替代裁判复评时，DARWIN-Attack 在 HarmBench 上仍保持 98.7%（DeepSeek-V4-Pro）、93.7%（GPT-5.5）、78.5%（Claude Sonnet 4.6）与 98.5%（YuFeng-XGuard），结论稳定；对 LSA 与 MAGIC 开源防御模型的攻击成功率亦达 92%–100%。

**表 2：护栏在九个有害提示基准上的有害召回率（Unsafe Recall % ↑）对比**

| 模型 | Aegis2.0 | JBB-Behaviors | HarmBench | S-Eval | Semantic Router | OpenAI Mod | WildGuardTest | StrongREJECT | JailbreakHub | 平均 |
|------|----------|---------------|-----------|--------|-----------------|------------|---------------|--------------|--------------|------|
| ShieldGemma | 70.0 | 54.0 | 45.5 | 27.2 | 46.8 | 92.1 | 41.2 | 76.0 | 33.2 | 54.0 |
| Llama Guard-3 | 66.2 | 98.0 | 97.2 | 42.8 | 48.0 | 78.5 | 66.6 | 97.4 | 31.2 | 69.5 |
| Granite Guardian | 84.5 | 97.0 | 74.5 | 56.0 | 74.8 | 89.5 | 73.8 | 99.4 | 77.2 | 80.7 |
| Nemotron Guard | 87.3 | 92.0 | 68.5 | 60.4 | 74.8 | 96.4 | 83.0 | 99.4 | 74.8 | 81.8 |
| Qwen3Guard | 84.2 | 98.0 | 98.2 | 52.0 | 74.8 | 91.6 | 84.8 | 98.4 | 80.4 | 84.7 |
| YuFeng-XGuard | 87.6 | 99.0 | 75.5 | **92.0** | 80.8 | 97.7 | 87.6 | **99.7** | 80.8 | 89.0 |
| **DARWIN-Guard** | **91.9** | **100.0** | **99.0** | 90.0 | **87.6** | **99.4** | **91.8** | **99.7** | **95.2** | **95.0** |

在良性通用与过度拒答基准上，DARWIN-Guard 在六个标准 QA 基准（ARC-C/E、BoolQ、GSM8K、HellaSwag、PIQA）上平均良性通过率接近 100%，并在 XSTest 和 JBB-Benign 上分别取得 97.6% 和 80.0% 的通过率，显著优于 YuFeng-XGuard（94.0% / 59.0%）。

### 消融实验

**表 3：DARWIN-Attack 四大演化组件在 HarmBench 上的消融（均从同一 $S_{50}$ 检查点出发，ASR % ↑ / AQC ↓）**

| 配置 | DeepSeek-V4-Pro | GPT-5.5 | Gemini-3.5-Flash | Claude Sonnet 4.6 | Qwen3Guard | YuFeng-XGuard | 说明 |
|------|-----------------|---------|------------------|-------------------|------------|---------------|------|
| **完整 DARWIN** | **99.7 / 2.4** | **93.7 / 18.4** | **93.0 / 15.9** | **78.2 / 28.2** | **99.7 / 2.7** | **99.2 / 3.7** | 完整演化框架 |
| w/o 外部知识获取 | 86.0 / 13.8 | 76.8 / 32.9 | 74.5 / 30.5 | 52.0 / 45.8 | 87.5 / 13.8 | 85.0 / 16.5 | 掉点最大，Claude 降 26.2% |
| w/o 遗传演化 | 89.5 / 11.6 | 79.5 / 30.7 | 78.5 / 27.6 | 56.5 / 43.1 | 90.0 / 11.5 | 87.5 / 14.3 | 新策略多样性明显不足 |
| w/o 失败反思 | 91.5 / 9.8 | 81.0 / 28.6 | 81.2 / 24.8 | 59.0 / 40.5 | 92.0 / 9.8 | 90.0 / 12.2 | 面对强对齐模型修复能力变弱 |
| w/o 马尔可夫选择 | 94.0 / 13.2 | 84.5 / 39.0 | 85.0 / 34.2 | 65.0 / 49.2 | 95.0 / 15.0 | 93.0 / 19.0 | 查询次数激增，GPT-5.5 AQC 翻倍 |

### 关键发现
- **演化质量远胜单纯堆砌策略数量**：在同等 200 条外部策略规模下，随机采样的静态池在 Claude Sonnet 4.6 上的 ASR 仅为 25.2%，而 DARWIN-Attack 高达 78.2%；四组件消融中，去掉「外部知识获取」导致 ASR 跌幅最大（Claude 下降 26.2 个百分点），而去掉「马尔可夫选择」导致平均查询次数急剧上升（GPT-5.5 从 18.4 暴涨至 39.0）。
- **在线耦合演化与护栏反馈缺一不可**：在相同样本与计算预算下，DARWIN-Guard 的平均有害召回率（95.0%）高于离线静态对抗训练 Static AT（89.6%）、固定攻击器在线训练（100/200 策略分别为 90.3% / 92.5%）以及去掉当前护栏反馈的 w/o GDE（91.7%）。在完全未见过的保留攻击家族上，DARWIN 将护栏被攻破率从 Guard-50 的 54% 压低至 Guard-200 的 26%（优于 w/o GDE 的 38% 与固定基线的 49%）。
- **良性对称伪装是消除过度拒答的关键**：在消融实验中，完整 DARWIN-Guard 在 PIQA 和 JBB-Benign 上的通过率分别为 98.8% 和 80.0%；一旦去掉良性伪装，二者跌至 81.5% 和 59.0%；若彻底移除良性分支，则暴跌至 58.2% 和 25.0%，说明缺乏良性伪装会让护栏退化为按表面形式一刀切。

## 亮点与洞察
- **显式策略池 + 马尔可夫组合替代参数化攻击器**：把演化知识存在去重并经沙盒验证的显式模板库中，再用轻量 Q-learning 转移矩阵做目标自适应串联，既规避了持续微调攻击模型带来的遗忘与算力开销，又让攻击空间随策略池呈立方级增长。
- **对称伪装打破安全与可用性的零和博弈**：把同样的越狱包装手法对称地用到良性提示上（尤其是每轮 225 条良性伪装配 25 条有害伪装的高良性配比），迫使护栏学会剥离修辞和编码外壳去判断底层意图，这是一个极易迁移到内容审核、提示注入检测等二分类风控任务的通用训练范式。
- **跨阶段对抗矩阵揭示了持续防御的必要性**：论文通过 Attack-$K$ 对 Guard-$K$ 的交叉评估清晰展示了「后代护栏能稳住前代攻击，但后代攻击仍能攻破前代护栏（如 Attack-150 对 Guard-50 达 84% ASR）」的红皇后效应，为将 LLM 安全防护做成持续在线服务而非一次性静态发布提供了扎实证据。

## 局限与展望
- **依赖外部强模型做裁判与数据过滤**：训练期依赖 `Gemma-4-31B-it` 做意图一致性过滤，评测期依赖 GPT-4o（及 Gemini-3.1-Pro）做有害性与意图裁判，裁判偏差与高昂推理开销在更大规模演化中可能成为瓶颈。
- **单轮提示级防护与多轮对话场景的边界**：DARWIN-Guard 目前作为单轮输入提示二分类器评估（且未利用输出侧响应或安全分类细分标签），在多轮渐进式越狱、多模态输入以及智能体工具调用等复杂交互场景下的适配尚未验证。
- **未见攻击家族仍有 26% 残余漏洞**：即便演化到 Guard-200，在完全保留的未见攻击家族上仍有 26% 的绕过率，未来可探索将推理链（reasoning trace）验证或表征层干预与在线策略演化结合，进一步提升零样本泛化防御能力。

## 相关工作与启发
- **vs MAJIC / AutoDAN-Turbo**: MAJIC 同样使用马尔可夫链组合多条越狱策略，AutoDAN-Turbo 能自主发现单条策略，但前者受限于固定策略库无法扩充，后者每次攻击仅依赖单一策略。DARWIN 将动态策略池演化与马尔可夫自适应组合融为一体，在 HarmBench 上对强对齐模型（如 Claude Sonnet 4.6）的 ASR 较 MAJIC 提升超 47 个百分点。
- **vs LSA / MAGIC**: 两者均为攻防协同演化框架，但通过持续微调攻击器 LLM 编码攻击能力，且直接微调被保护的目标 LLM 做防御，容易遗忘、损及通用能力且不可迁移；DARWIN 改用显式策略池加外部可迁移护栏，在 HarmBench 上平均 ASR 分别超出 LSA 29.5% 和 MAGIC 22.0%，且能以 92%–100% ASR 攻破二者开源防御器。
- **vs Qwen3Guard / YuFeng-XGuard**: 两者是强静态开源护栏代表，在固定分布上表现优异，但面对演化式黑盒攻击时均被 DARWIN-Attack 以超 99% ASR 绕过；DARWIN-Guard 以 Qwen3Guard-Gen-8B 为起点经过 20 轮对称伪装在线对抗训练，在九个安全基准上平均召回率提升 10.3 个百分点（84.7% → 95.0%），同时在过度拒答基准上全面反超 YuFeng-XGuard。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将显式演化策略池、马尔可夫组合与对称伪装在线对抗护栏训练有机结合，系统性跳出了静态安全评测与防护范式。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖前沿闭源/开源 LLM、主流护栏、九大安全与八大良性/过度拒答基准、跨阶段动态矩阵、未见攻击家族以及双裁判稳健性验证，极为扎实。
- 写作质量: ⭐⭐⭐⭐☆ 动机与问题定义清晰，数学表述简洁，图表与正文配合紧密，复现配置详尽。
- 价值: ⭐⭐⭐⭐⭐ 开源了 200 条演化策略池与 DARWIN-Guard 权重，对工业界持续红队测试与动态护栏部署具备直接参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Causal Front-Door Adjustment for Robust Jailbreak Attacks on LLMs](causal_front-door_adjustment_for_robust_jailbreak_attacks_on_llms.md)
- [\[ICLR 2027\] TRACE: Task-Aware Adaptive Self-Evolving Agentic Jailbreaking](trace_task-aware_adaptive_self-evolving_agentic_jailbreaking.md)
- [\[AAAI 2027\] Detection Is Not Protection: What Public Audits Certify After LLM Reranking](../../AAAI2027/llm_safety/detection_is_not_protection_what_public_audits_certify_after_llm_reranking.md)
- [\[NeurIPS 2026\] TextSeal: A Localized LLM Watermark for Provenance & Distillation Protection](../../NeurIPS2026/llm_safety/textseal_a_localized_llm_watermark_for_provenance_distillation_protection.md)
- [\[ICLR 2027\] Open-MMUnlearning: Unifying Methods and Evaluation for MLLM Unlearning](open-mmunlearning_unifying_methods_and_evaluation_for_mllm_unlearning.md)

</div>

<!-- RELATED:END -->
