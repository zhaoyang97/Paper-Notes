---
title: >-
  [论文解读] Taming Score-Based Denoisers in ADMM: A Convergent Plug-and-Play Framework
description: >-
  [CVPR 2025][图像生成][ADMM-PnP] 提出 AC-DC 去噪器（Auto-Correction + Directional Correction + Score-Based Denoising 三阶段），解决将 score-based 扩散先验嵌入 ADMM-PnP 框架时的流形不匹配问题，并首次建立了 score-based 去噪器在 ADMM 中的收敛性理论保证，在去噪、修复、去模糊、超分辨、相位恢复、HDR 等逆问题上一致超越现有基线。
tags:
  - "CVPR 2025"
  - "图像生成"
  - "ADMM-PnP"
  - "扩散模型"
  - "score 函数"
  - "流形对齐"
  - "收敛性分析"
  - "AC-DC 去噪器"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/image_generation/taming_score-based_denoisers_in_admm_a_convergent_plug-and-play_framework/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/image_generation/taming_score-based_denoisers_in_admm_a_convergent_plug-and-play_framework/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Taming Score-Based Denoisers in ADMM: A Convergent Plug-and-Play Framework

**会议**: CVPR 2025  
**arXiv**: [2603.10281](https://arxiv.org/abs/2603.10281)  
**代码**: 补充材料提供  
**领域**: 逆问题求解 / 扩散先验  
**关键词**: ADMM-PnP, 扩散模型, score 函数, 流形对齐, 收敛性分析, AC-DC 去噪器  
**网页版**: [https://papernotes.org/CVPR2025/image_generation/taming_score-based_denoisers_in_admm_a_convergent_plug-and-play_framework/](https://papernotes.org/CVPR2025/image_generation/taming_score-based_denoisers_in_admm_a_convergent_plug-and-play_framework/)  

## 一句话总结

提出 AC-DC 去噪器（Auto-Correction + Directional Correction + Score-Based Denoising 三阶段），解决将 score-based 扩散先验嵌入 ADMM-PnP 框架时的流形不匹配问题，并首次建立了 score-based 去噪器在 ADMM 中的收敛性理论保证，在去噪、修复、去模糊、超分辨、相位恢复、HDR 等逆问题上一致超越现有基线。

## 研究背景与动机

**扩散模型作为逆问题先验的崛起**：预训练 score 函数能有效近似数据分布，已被广泛用于后验采样（DPS、DDRM）和即插即用优化（DiffPIR、RED-diff），但集成到 ADMM 仍然不自然

**流形不匹配问题**：score 函数在带有高斯噪声扰动的数据流形 $\mathcal{M}_{\sigma(t)}$ 上训练，而 ADMM 迭代产生的中间变量 $\tilde{z}^{(k)} = x^{(k+1)} + u^{(k)}$ 不一定落在这些流形上——对偶变量 $u^{(k)}$ 进一步扭曲噪声几何

**现有方案的不足**：DiffPIR 和 SNORE 通过加高斯噪声试图将迭代拉回训练流形，但添加噪声本身不保证流形对齐；purification 方案也只是近似

**收敛性理论的空白**：将 score-based 去噪器与 ADMM 结合的收敛性理论几乎为空白——对偶变量使得迭代的噪声分布更加复杂，现有 PnP 收敛分析（Ryu et al. 2019、Chan et al. 2016）不直接适用

**ADMM 的独特优势**：相比梯度下降/近端梯度等纯原始方法，ADMM 能灵活处理多个正则化项和约束，对逆问题更有实用价值——值得攻克其与 score 去噪器的集成难题

**核心思路**：设计三阶段 AC-DC 去噪器——AC 添加噪声拉向流形邻域、DC 通过条件 Langevin 动力学精细校正、最后 Tweedie 去噪——并证明该去噪器满足弱非扩张性，从而保证 ADMM 收敛

## 方法详解

### 整体框架

在标准 ADMM-PnP 框架（变量分裂 $x = z$）中，将 $z$-子问题的去噪步骤替换为 AC-DC 三阶段去噪器：

$$\min_{x,z} \ell(y \| \mathcal{A}(x)) + \gamma h(z) \quad \text{s.t.} \quad x = z$$

ADMM 更新：(a) $x^{(k+1)}$ 通过最小化正则化似然，(b) $z^{(k+1)}$ 通过 AC-DC 去噪，(c) $u^{(k+1)} = u^{(k)} + (x^{(k+1)} - z^{(k+1)})$

### 关键设计：AC-DC 三阶段去噪器

**Stage 1 — Auto-Correction (AC)**：
$$z_{\text{ac}}^{(k)} = \tilde{z}^{(k)} + \sigma^{(k)} n, \quad n \sim \mathcal{N}(0, I)$$
- 向当前迭代添加高斯噪声，使 $z_{\text{ac}}^{(k)}$ 更接近某个训练噪声流形 $\mathcal{M}_{\sigma^{(k)}}$ 的邻域
- 类似 DiffPIR 的噪声注入，但仅此一步不足以保证流形对齐

**Stage 2 — Directional Correction (DC)**：
$$w^{(k,j+1)} = w^{(k,j)} + \eta^{(k)} \left( \frac{1}{\sigma_{s^{(k)}}^2} (z_{\text{ac}}^{(k)} - w^{(k,j)}) + s_\theta(w^{(k,j)}, \sigma^{(k)}) \right) + \sqrt{2\eta^{(k)}} n$$
- 运行 $J$ 步条件 Langevin 动力学，目标分布为 $p(z_{\sigma^{(k)}} | z_{\text{ac}}^{(k)})$
- 关键洞察：$\text{supp}(z_{\sigma^{(k)}} | z_{\text{ac}}^{(k)}) \subseteq \mathcal{M}_{\sigma^{(k)}}$，因此 DC 在校正到训练流形的同时保留了测量信息
- 条件 score 分解为 score 函数 + 高斯似然梯度的近似

**Stage 3 — Score-Based Denoising**：
$$z_{\text{tw}}^{(k)} = z_{\text{dc}}^{(k)} + (\sigma^{(k)})^2 s_\theta(z_{\text{dc}}^{(k)}, \sigma^{(k)})$$
- 经过 AC-DC 校正后，迭代已在训练流形上，此时应用 Tweedie 公式去噪有效
- 也可替换为 ODE solver（10 步）获得更精细恢复

### 收敛性分析

**Theorem 1（固定步长，强凸损失）**：若 AC-DC 去噪器的残差 $R_\sigma = D_\sigma - I$ 满足弱非扩张性 $\|R_\sigma(\tilde{z}_1) - R_\sigma(\tilde{z}_2)\|^2 \leq \epsilon^2 \|\tilde{z}_1 - \tilde{z}_2\|^2 + \delta^2$，则 ADMM 收敛到固定点的 $r$-邻域球

**Theorem 2**：在 $\log p_{\text{data}}$ 的 $M$-光滑性和矫顽力条件下，AC-DC 去噪器以 $1 - 2e^{-\nu_k}$ 概率满足弱非扩张性

**Theorem 3（自适应步长，无凸性要求）**：放松凸性假设，在 Chan et al. 2016 的 $\rho$-递增规则下，AC-DC 去噪器是有界去噪器，保证高概率固定点收敛

### 超参数策略

- $\sigma^{(k)}$：线性衰减调度 $[0.1, 10]$，共 $W$ 步衰减窗口
- DC 步数 $J = 10$，学习率 $\eta^{(k)} = 5 \times 10^{-4} \sigma^{(k)}$
- $x$-子问题用 Adam 优化器求解（最多 1000 步，带提前停止）

## 实验关键数据

### 主实验（FFHQ 256×256，PSNR↑ / SSIM↑ / LPIPS↓，100 张测试图）

| 任务 | Ours-tweedie | Ours-ode | DAPS | DPS | DiffPIR |
|------|-------------|---------|------|-----|---------|
| 超分辨(4×) | **30.44** / **0.857** / 0.178 | 29.99 / 0.845 / **0.156** | 29.53 / 0.814 / 0.167 | 24.83 / 0.705 / 0.257 | 26.77 / 0.749 / 0.208 |
| 随机修复 | **32.84** / **0.906** / 0.122 | 32.13 / 0.894 / **0.095** | 31.65 / 0.847 / 0.124 | 29.08 / 0.828 / 0.181 | 28.56 / 0.709 / 0.230 |
| 运动去模糊 | **30.00** / **0.854** / 0.179 | 29.65 / 0.841 / **0.154** | 29.05 / 0.815 / 0.175 | 23.26 / 0.663 / 0.265 | — |
| 高斯去模糊 | **30.40** / **0.853** / 0.175 | 30.02 / 0.841 / **0.158** | 29.79 / 0.813 / 0.157 | 26.11 / 0.730 / 0.207 | 25.15 / 0.699 / 0.230 |
| 相位恢复 | **27.94** / **0.793** / 0.209 | 27.10 / 0.757 / 0.237 | 26.71 / 0.749 / 0.230 | 11.63 / 0.366 / 0.658 | — |

### ImageNet 256×256 上的趋势

- 趋势与 FFHQ 一致：Ours-tweedie 在 PSNR/SSIM 最优，Ours-ode 在 LPIPS 最优
- 超分辨：27.32 vs DAPS 26.65；随机修复：29.56 vs DAPS 28.14
- 相位恢复：17.77 vs DAPS 16.44（此任务对所有方法都具挑战性）

### 消融实验

| DC 步数 $J$ | 效果 |
|------------|------|
| $J = 0$（禁用 DC） | 严重伪影，恢复质量差 |
| $J = 5$ | 明显改善，部分伪影残留 |
| $J = 10$ | 最优平衡点 |
| $J > 10$ | 边际递减 |

### 关键发现

- **AC-DC 一致优于所有 PnP 基线**：显著超过 DiffPIR、RED-diff，验证了流形对齐的重要性
- **Tweedie vs ODE 去噪器的互补性**：Tweedie 变体在 PSNR/SSIM 更优（像素级精度），ODE 变体在 LPIPS 更优（感知质量），适用于不同需求
- **DC 步骤是关键**：禁用 DC（仅 AC + Tweedie）无法有效恢复，证明单纯加噪不足以对齐流形
- **在非凸问题（相位恢复）上也有效**：虽然理论分析在强凸下最强，但实验表明在非凸设置下也能稳定收敛

## 亮点与洞察

1. **流形对齐问题的清晰刻画**：对偶变量扭曲噪声几何的分析是本文最核心的观察——这解释了为什么此前很少有人将 score 去噪器与 ADMM 结合
2. **三阶段设计的递进逻辑**：AC（粗校正）→ DC（精校正）→ 去噪（投影），每一步都有明确的几何直觉和理论支撑
3. **首个 score-based ADMM-PnP 收敛性理论**：将 Ryu et al. 2019 的非扩张性框架推广到弱非扩张性设置，理论贡献扎实
4. **任务覆盖全面**：涵盖 6 种逆问题（修复、去模糊、超分辨、相位恢复、HDR），不是仅在有利设置下展示

## 局限性

- **计算开销高**：每次 ADMM 迭代需要多次 score 评估（$J$ 步 DC + 去噪），NFE 远高于 DPS/DAPS
- **固定点收敛 vs 驻点收敛**：理论结果限于固定点收敛（较弱），未能建立驻点收敛保证
- **非凸场景的理论要求自适应步长**：自适应 $\rho$ 调度在实际中不如固定步长方便，但实验显示固定步长在非凸场景也工作良好
- **噪声调度依赖经验启发式**：$\sigma^{(k)}$ 和 $\sigma_{s^{(k)}}$ 的衰减策略缺乏自适应机制
- **仅在 256×256 分辨率上验证**：未测试高分辨率（如 512、1024）的扩展性

## 相关工作与启发

- **vs DiffPIR**：DiffPIR 用变量分裂 + 近端去噪（加噪 + Tweedie），但仅靠加噪无法保证流形对齐；AC-DC 添加了 DC 精细校正步骤
- **vs DAPS**：DAPS 使用 annealed posterior sampling，是采样范式；AC-DC 是确定性优化范式，可组合多个正则化项
- **vs RED-diff / SNORE**：这些方法构造显式正则化器再做梯度下降，适合原始方法但不自然适配 ADMM
- **启发**：DC 步骤的条件 Langevin 动力学思路——用几步 MCMC 将迭代校正到目标流形——是一种通用的流形投影策略，可推广到其他需要流形对齐的场景

## 评分

- **新颖性**: ⭐⭐⭐⭐ — AC-DC 三阶段设计有几何直觉支撑，收敛分析有理论深度
- **实验充分度**: ⭐⭐⭐⭐ — 6 种逆问题、2 个数据集、完整对比，但缺少高分辨率实验
- **写作质量**: ⭐⭐⭐⭐ — 理论部分严谨清晰，但符号系统较重
- **实用性**: ⭐⭐⭐☆ — 方法有效但计算开销限制了实际部署
- **综合推荐**: ⭐⭐⭐⭐

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICCV 2025\] Trans-Adapter: A Plug-and-Play Framework for Transparent Image Inpainting](../../ICCV2025/image_generation/trans-adapter_a_plug-and-play_framework_for_transparent_image_inpainting.md)
- [\[CVPR 2025\] Decoupling Training-Free Guided Diffusion by ADMM](decoupling_training-free_guided_diffusion_by_admm.md)
- [\[CVPR 2025\] SCSA: A Plug-and-Play Semantic Continuous-Sparse Attention for Arbitrary Semantic Style Transfer](scsa_a_plug-and-play_semantic_continuous-sparse_attention_for_arbitrary_semantic.md)
- [\[CVPR 2025\] Traversing Distortion-Perception Tradeoff Using a Single Score-Based Generative Model](traversing_distortion-perception_tradeoff_using_a_single_score-based_generative_.md)
- [\[CVPR 2025\] Hiding Images in Diffusion Models by Editing Learned Score Functions](hiding_images_in_diffusion_models_by_editing_learned_score_functions.md)

</div>

<!-- RELATED:END -->
