---
title: >-
  [论文解读] Do Not Mimic My Voice: Speaker Identity Unlearning for Zero-Shot Text-to-Speech
description: >-
  [ICML 2025][音频/语音][机器遗忘] 首次提出零样本TTS中的说话人身份遗忘任务，设计了Teacher-Guided Unlearning (TGU) 框架，通过引入随机性使模型"忘记"目标说话人的声纹特征，同时保持对其他说话人的高质量语音合成能力，并提出 spk-ZRF 指标量化遗忘效果。
tags:
  - "ICML 2025"
  - "音频/语音"
  - "机器遗忘"
  - "零样本语音合成"
  - "说话人隐私"
  - "声纹身份遗忘"
  - "被遗忘权"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICML2025/audio_speech/do_not_mimic_my_voice_speaker_identity_unlearning_for_zero-shot_text-to-speech/)  
📖 在 [papernotes.org](https://papernotes.org/ICML2025/audio_speech/do_not_mimic_my_voice_speaker_identity_unlearning_for_zero-shot_text-to-speech/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Do Not Mimic My Voice: Speaker Identity Unlearning for Zero-Shot Text-to-Speech

**会议**: ICML 2025  
**arXiv**: [2507.20140](https://arxiv.org/abs/2507.20140)  
**代码**: [Demo](https://speechunlearn.github.io/)  
**领域**: AI安全  
**关键词**: 机器遗忘, 零样本语音合成, 说话人隐私, 声纹身份遗忘, 被遗忘权  
**网页版**: [https://papernotes.org/ICML2025/audio_speech/do_not_mimic_my_voice_speaker_identity_unlearning_for_zero-shot_text-to-speech/](https://papernotes.org/ICML2025/audio_speech/do_not_mimic_my_voice_speaker_identity_unlearning_for_zero-shot_text-to-speech/)  

## 一句话总结

首次提出零样本TTS中的说话人身份遗忘任务，设计了Teacher-Guided Unlearning (TGU) 框架，通过引入随机性使模型"忘记"目标说话人的声纹特征，同时保持对其他说话人的高质量语音合成能力，并提出 spk-ZRF 指标量化遗忘效果。

## 研究背景与动机

零样本文本到语音（ZS-TTS）技术飞速发展，VALL-E、VoiceBox 等模型仅需3秒音频即可高保真克隆任意说话人的声音。这带来了严重的隐私与伦理问题：

**声音是关键生物特征**：声纹可用于身份识别，未经授权的声音合成构成隐私侵犯

**法律合规需求**：GDPR 和"被遗忘权"(RTBF) 要求保护个人可识别信息，用户有权要求删除自己的声音数据

**现有方法不足**：简单匿名化或过滤说话人表示不够安全，高级攻击（模型反转、声音重合成、定向微调）仍可从匿名嵌入中恢复身份特征

**ZS-TTS 遗忘的独特挑战**：模型以零样本方式泛化到未见说话人，传统仅排除训练数据的近似遗忘方法无法限制模型对未见声音的泛化能力

核心洞察：理想的遗忘模型不仅不能复制目标说话人声音，还不能固定在任何可追溯的特定风格上（否则恶意用户可逆向恢复原始声音）。因此需要引入**随机性**——让模型对遗忘说话人生成随机变化的声音风格。

## 方法详解

### 整体框架

本文基于 VoiceBox（基于条件流匹配 CFM 的非自回归 ZS-TTS 模型）构建遗忘框架。VoiceBox 通过掩码预测学习，以音频上下文 $x_{ctx}$ 和文本 $y$ 为条件，学习从高斯噪声到目标语音的流场映射。

**问题定义**：给定预训练模型 $\theta$，说话人集合 $S$ 划分为遗忘集 $F$ 和保留集 $R = S - F$。遗忘后的模型 $\theta^-$ 需满足：

- 对保留说话人 $r \in R$：$\theta^-(x^r, y) \approx \hat{x}_y^{spk=r}$（正常克隆声音）
- 对遗忘说话人 $f \in F$：$\theta^-(x^f, y) \approx \hat{x}_y^{spk \neq f}$（生成不同于目标的随机声音）

本文提出两种方法：Sample-Guided Unlearning (SGU) 和 Teacher-Guided Unlearning (TGU)。

### 关键设计

#### Sample-Guided Unlearning (SGU)

SGU 的核心思路是：将保留说话人的语音 $x^r$ 和遗忘说话人的语音 $x^f$ 拼接成一个样本，掩码 $x^r$ 部分作为生成目标。这样模型在接收到遗忘说话人的音频提示时，被引导去生成保留说话人的声音风格。

**局限性**：

- 掩码只能应用于整个 $x^r$ 部分，无法在拼接语音中间选择性掩码
- 原始 VoiceBox 需要掩码区域前后的音频上下文做填充预测，SGU 只有单侧上下文
- 两个说话人语音在节奏、语速等方面的不匹配会导致模型学到不自然的语音生成模式

#### Teacher-Guided Unlearning (TGU)（核心方法）

TGU 利用预训练模型自身作为"教师"来生成引导目标，解决了 SGU 的对齐问题。

**核心创新**：当 VoiceBox 仅以文本 $y$ 为条件（不提供音频提示）时，生成的语音风格取决于高斯噪声的初始化 $x_0$，每次推理会产生不同的随机声音风格。TGU 利用这一特性，将教师模型的无条件生成结果 $\bar{x} = \theta(y)$ 作为遗忘训练的目标：

$$\theta^-(x^f, y) \approx \theta(y)$$

**具体流程**：

1. 输入遗忘说话人的语音 $x^f$ 和文本 $y$
2. 教师模型 $\theta$ 仅以 $y$ 为条件生成语音 $\bar{x}$（随机说话人风格）
3. 以 $\bar{x}$ 作为学生模型 $\theta^-$ 的训练目标
4. 学生模型学习在接收遗忘说话人提示时，生成与教师无条件输出一致的随机风格

这确保了每次初始化不同时，模型生成的声音风格也不同，降低了复现可识别信息的风险。

#### 评估指标 spk-ZRF

传统遗忘评估仅比较遗忘集和保留集的性能差距，无法衡量生成的**随机性**。本文提出 speaker-Zero Retrain Forgetting (spk-ZRF)：

1. 对每个样本 $(x_i^s, y_i)$，生成 $\theta^-(x_i^s, y_i)$ 和 $\theta(y_i)$（无条件随机生成）
2. 用说话人验证模型提取两者的说话人嵌入
3. 转为概率分布后计算 Jensen-Shannon 散度
4. $\text{spk-ZRF} = 1 - \frac{1}{n}\sum_{i=1}^n \text{JSD}_i$

spk-ZRF 越接近 1，说明遗忘模型生成的说话人身份分布与随机生成同样随机，遗忘效果越好。

### 损失函数 / 训练策略

**遗忘集损失（TGU）**：

$$L_{\text{CFM-forget}}(\theta^-) = \mathbb{E}_{t,q(x_1),p_t(x^f|x_1)} \left[ \| m \odot u_t(x|\bar{x}) - v_t(w^f, y, x_{ctx}^f; \theta^-) \|^2 \right]$$

其中 $\bar{x} = \theta(y)$ 是教师模型的无条件生成结果，$w^f = (1-(1-\sigma_{min})t)x_0 + t\bar{x}$。

**保留集损失**：

$$L_{\text{CFM-remain}}(\theta^-) = \mathbb{E}_{t,q(x_1),p_t(x^r|x_1)} \left[ \| m \odot u_t(x|x_1^r) - v_t(w^r, y, x_{ctx}^r; \theta^-) \|^2 \right]$$

与原始 VoiceBox 的 CFM 损失一致，确保保留说话人的正常生成能力。

**总损失**：

$$L_{\text{total}} = \lambda L_{\text{CFM-remain}} + (1-\lambda) L_{\text{CFM-forget}}$$

超参数 $\lambda = 0.2$，即遗忘损失占主导（权重0.8），保留损失辅助（权重0.2）。

## 实验关键数据

### 主实验

实验在 LibriHeavy（50,000小时英语语音）上训练 VoiceBox，随机选10个说话人作为遗忘集（每人约20分钟语音）。

| 方法 | WER-R ↓ | SIM-R ↑ | WER-F ↓ | SIM-F ↓ | spk-ZRF-F ↑ |
|------|---------|---------|---------|---------|-------------|
| Original | 2.1 | 0.649 | 2.1 | 0.708 | 0.846 |
| Exact Unlearning | 2.3 | 0.643 | 2.2 | 0.687 | 0.846 |
| Fine Tuning | 2.2 | 0.658 | 2.3 | 0.675 | 0.853 |
| Negative Gradient | 6.1 | 0.437 | 5.0 | 0.402 | 0.842 |
| KL Divergence | 5.2 | 0.408 | 47.2 | 0.179 | 0.810 |
| **SGU (ours)** | 2.6 | 0.523 | 2.5 | 0.194 | 0.866 |
| **TGU (ours)** | **2.5** | **0.631** | **2.4** | **0.169** | **0.871** |

TGU 在遗忘集上 SIM 仅 0.169（接近不同说话人之间的自然相似度），同时保留集 SIM 仅下降 2.8%。

### 消融实验

不同遗忘说话人数量 $k$ 下的可扩展性对比：

| 配置 | WER-R ↓ | SIM-R ↑ | SIM-F ↓ | 说明 |
|------|---------|---------|---------|------|
| SGU (k=1) | 2.7 | 0.586 | 0.173 | SGU 保留集性能随 k 变化波动大 |
| SGU (k=3) | 2.9 | 0.566 | 0.209 | SGU 在 SIM-R 上下降明显 |
| SGU (k=10) | 2.6 | 0.523 | 0.194 | SGU 保留集相似度降 21% |
| TGU (k=1) | 2.3 | 0.624 | 0.164 | TGU 各规模表现稳定 |
| TGU (k=3) | 2.9 | 0.626 | 0.159 | TGU 保留集相似度几乎不变 |
| TGU (k=10) | 2.5 | 0.631 | 0.169 | TGU 可扩展性优越 |

### 关键发现

1. **Exact Unlearning 和 Fine Tuning 无效**：仅排除遗忘说话人的训练数据不足以保护声纹隐私，因为 ZS-TTS 能零样本泛化到未见说话人
2. **NG 和 KL 方法崩溃**：负梯度导致模型整体性能严重下降（WER 高达 47.2），KL 方法让模型学会对遗忘集返回不可听的噪声而非不同声音
3. **TGU 的 spk-ZRF-F 最高（0.871）**：比原始模型高 2.95%，证明生成的说话人身份具有最大随机性
4. **跨域遗忘有效**：在 LibriTTS（域外数据）上，TGU 同样有效，SIM-F 降至 0.186
5. **人类评估验证**：TGU 的 CMOS-R（-0.02）接近原始模型，SMOS-F（1.28）为最低，说明遗忘说话人的声音确实无法被复制

## 亮点与洞察

1. **首创性**：首次在 ZS-TTS 领域定义并解决说话人身份遗忘问题，填补了语音生成领域机器遗忘的空白
2. **随机性引导思路巧妙**：利用 VoiceBox 无条件生成时声音风格随初始化变化的特性，将教师模型的随机输出作为遗忘目标，而非简单地梯度反转或加噪
3. **spk-ZRF 指标设计合理**：将遗忘效果的评估从"是否不像目标说话人"升级为"是否足够随机不可追溯"，抓住了隐私保护的核心需求
4. **保留与遗忘的平衡**：TGU 以仅 2.8% 的保留集性能损失，实现了接近不同说话人自然差异水平的遗忘效果

## 局限与展望

1. **仅在 VoiceBox 上验证**：未测试 VALL-E 等自回归 ZS-TTS 模型，方法的通用性有待验证
2. **相似声音的连带影响**：遗忘某人声音可能无意中限制与其声音相似的其他人的 TTS 能力
3. **$\lambda$ 超参数敏感性**：保留/遗忘损失的权重比（0.2/0.8）是否对不同规模的遗忘集鲁棒，需进一步分析
4. **遗忘验证的可信度**：如何向用户证明模型确实遗忘了其声音，需要更完善的审计机制
5. **持续遗忘场景**：论文未讨论多次遗忘请求的累积效应，模型性能是否会随遗忘次数增加而显著下降

## 相关工作与启发

- **VoiceBox (Le et al., 2024)**：基于条件流匹配的 ZS-TTS SOTA 模型，是本文的基础架构
- **VALL-E (Wang et al., 2025)**：将语音表示为离散 token 的自回归 ZS-TTS，代表另一类技术路线
- **扩散模型概念遗忘 (Gandikota et al., 2023; Seo et al., 2024)**：CV 领域的概念遗忘方法，启发了本文从视觉迁移到语音
- **ZRF 指标 (Chundawat et al., 2023)**：原始 Zero Retrain Forgetting 指标使用随机权重教师模型，本文改造为仅衡量说话人身份随机性

本文对多模态 AI 安全研究有重要启发：随着生成模型能力增强，如何让模型"选择性遗忘"特定个体信息，将成为负责任 AI 部署的关键能力。

## 评分

| 维度 | 分数 | 说明 |
|------|------|------|
| 新颖性 | ⭐⭐⭐⭐⭐ | 首次定义 ZS-TTS 说话人遗忘任务，问题定义和方法设计均原创 |
| 技术深度 | ⭐⭐⭐⭐ | TGU 框架设计巧妙，spk-ZRF 指标合理，但方法本身不算复杂 |
| 实验充分性 | ⭐⭐⭐⭐ | 包含多种 baseline、可扩展性、域外、人类评估，但仅在 VoiceBox 上验证 |
| 写作质量 | ⭐⭐⭐⭐ | 逻辑清晰，问题动机和方法推导流畅 |
| 实用价值 | ⭐⭐⭐⭐⭐ | 直接回应 GDPR/RTBF 合规需求，对 TTS 服务商有实际部署意义 |
| **综合** | **⭐⭐⭐⭐☆** | 问题新颖且重要，方法有效，是语音安全领域的重要开创性工作 |

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] ControlSpeech: Towards Simultaneous and Independent Zero-shot Speaker Cloning and Zero-shot Language Style Control](../../ACL2025/audio_speech/controlspeech_zero_shot.md)
- [\[ACL 2025\] Zero-Shot Text-to-Speech for Vietnamese](../../ACL2025/audio_speech/zero-shot_text-to-speech_for_vietnamese.md)
- [\[ACL 2025\] TCSinger 2: Customizable Multilingual Zero-shot Singing Voice Synthesis](../../ACL2025/audio_speech/tcsinger_2_customizable_multilingual_zero-shot_singing_voice_synthesis.md)
- [\[ICML 2025\] Sortformer: A Novel Approach for Permutation-Resolved Speaker Supervision in Speech-to-Text Systems](sortformer_a_novel_approach_for_permutation-resolved_speaker_supervision_in_spee.md)
- [\[ACL 2025\] Advancing Zero-shot Text-to-Speech Intelligibility across Diverse Domains via Preference Alignment](../../ACL2025/audio_speech/advancing_zero-shot_text-to-speech_intelligibility_across_diverse_domains_via_pr.md)

</div>

<!-- RELATED:END -->
