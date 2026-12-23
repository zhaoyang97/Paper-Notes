---
title: >-
  [论文解读] Quaff: Quantized Parameter-Efficient Fine-Tuning under Outlier Spatial Stability Hypothesis
description: >-
  [ACL 2025][模型压缩][量化] 本文提出 Outlier Spatial Stability Hypothesis (OSSH)——微调期间激活异常通道的空间位置保持稳定——并基于此设计了 Quaff 框架，通过目标动量缩放仅处理少量不变的异常通道，实现 1.73× 延迟降低和 30% 内存节省，同时在 GPQA 上精度还提升了 0.6%。
tags:
  - "ACL 2025"
  - "模型压缩"
  - "量化"
  - "PEFT"
  - "activation outlier"
  - "fine-tuning"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/model_compression/quaff_quantized_peft/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/model_compression/quaff_quantized_peft/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Quaff: Quantized Parameter-Efficient Fine-Tuning under Outlier Spatial Stability Hypothesis

**会议**: ACL 2025  
**arXiv**: [2505.14742](https://arxiv.org/abs/2505.14742)  
**代码**: [https://github.com/Little0o0/Quaff.git](https://github.com/Little0o0/Quaff.git)  
**领域**: 模型压缩 / LLM效率  
**关键词**: quantization, PEFT, activation outlier, weight-activation quantization, fine-tuning  
**网页版**: [https://papernotes.org/ACL2025/model_compression/quaff_quantized_peft/](https://papernotes.org/ACL2025/model_compression/quaff_quantized_peft/)  

## 一句话总结
本文提出 Outlier Spatial Stability Hypothesis (OSSH)——微调期间激活异常通道的空间位置保持稳定——并基于此设计了 Quaff 框架，通过目标动量缩放仅处理少量不变的异常通道，实现 1.73× 延迟降低和 30% 内存节省，同时在 GPQA 上精度还提升了 0.6%。

## 研究背景与动机

**领域现状**：PEFT（如 LoRA）减少了可训练参数量，但在 billion 级模型上微调的计算/内存开销仍然很大。量化是提升效率的主要手段：权重量化（WOQ）只压缩权重但引入混合精度计算瓶颈；权重-激活量化（WAQ）将两者都压缩到 INT8，利用整数运算实现 4× 加速。

**现有痛点**：LLM 中存在"涌现性"通道级异常值——某些通道激活值比平均值大 100 倍。现有处理方案面临三元困境：(1) 静态缩放在校准数据上预定义缩放因子，但微调时激活分布变化导致失配；(2) 动态缩放实时调整但需要全精度权重存储和反复重量化，内存/计算成本过高；(3) 旋转变换替代缩放但引入计算低效。

**核心矛盾**：通道缩放将权重和激活的量化耦合在一起——缩放后的权重 $\hat{W} = sW$ 依赖于实时激活统计，导致无法独立量化。

**本文目标** 解耦权重和激活量化的依赖关系，使 INT8 WAQ 在微调场景下既高效又准确。

**切入角度**：观察到异常通道的空间位置在微调期间保持稳定（OSSH），因此只需预先识别这些通道并定向处理即可。

**核心 idea**：利用激活异常通道空间稳定性，仅对少量（<5%）不变通道做动态缩放，解耦权重-激活量化依赖。

## 方法详解

### 整体框架
预处理阶段：校准数据识别异常通道 $O$ → 量化冻结权重 $W_{int}$ + 保留异常通道全精度权重 $W_O$ → 微调阶段：注入 PEFT 参数 $\theta$ → 每步用动量缩放处理异常通道激活 → INT8 前向计算。

### 关键设计

1. **Outlier Spatial Stability Hypothesis (OSSH)**:

    - 功能：提出并验证假设——微调期间，激活异常通道的空间位置保持稳定
    - 核心证据：预定义 5% 异常通道，在微调过程中可达 >90% 命中率
    - 设计动机：如果异常通道位置稳定，就能提前识别它们，避免运行时全局扫描。这自然来自预训练特征的保持——异常通道编码高级语义原语，微调只做任务适应不会改变它们
    - 与之前方法的区别：之前工作只在推理场景观察到通道稳定性（模型固定），OSSH 将其扩展到微调场景（分布会变）

2. **解耦 WAQ 公式**:

    - 功能：将通道缩放 $Y = \hat{X}(sW)$ 分解为静态项和动态项
    - 核心思路：$Y = \hat{X}W + \hat{X}_{:,O}(s_O - 1)W_O$，其中主体 $\hat{X}W$ 可用预量化权重完成 INT8 计算，补偿项 $\hat{x}\hat{w}$ 只涉及少量异常通道
    - 因为 $(s-1)$ 对非异常通道为零，补偿项高度稀疏，计算开销 <5%

3. **目标动量缩放（Targeted Momentum Scaling）**:

    - 功能：仅对异常通道计算缩放因子，使用动量机制平滑更新
    - 核心公式：$s_t = \gamma s_{t-1} + (1-\gamma)\beta$，其中 $\beta_i = \max(1, \sqrt{\max(|X_{:,i}|)/\max(|W_i|)})$ 对异常通道，$\beta_i = 1$ 对非异常通道
    - 动量参数 $\gamma$ 控制更新惯性，防止对瞬时激活波动过度反应
    - 相比动态缩放减少 99% 重计算和内存开销

### 损失函数 / 训练策略
- 使用标准 STE（直通估计器）进行反向传播
- 兼容四种 PEFT 方法：LoRA、Prompt Tuning、P-tuning、IA3
- 异常通道预算控制在 5% 以内，跨层自适应分配（q_proj 少、down_proj 多）

## 实验关键数据

### 主实验：GPQA 推理基准（Phi-3 + LoRA）

| 方法 | 精度 | 延迟比(vs FP32)↓ | 内存比(vs FP32)↓ | GPQA Acc |
|------|------|-----------------|-----------------|----------|
| FP32 | FP32 | 1.0× | 1.0× | 基线 |
| SmoothQuant | W8A8 | ~0.65× | ~0.7× | 低于 Quaff |
| QuaRot | W8A8 | ~0.75× | ~0.75× | 低于 Quaff |
| LLM.int8() | W8A8 | 慢于 FP32 | ~0.85× | 低于 Quaff |
| **Quaff** | W8A8 | **0.58×** | **0.70×** | **FP32+0.6%** |

### 消融实验

| 配置 | 效果 | 说明 |
|------|------|------|
| Quaff 完整 | 最佳 | 目标动量缩放 + OSSH |
| w/o 动量（直接缩放） | 掉点明显 | 瞬时波动导致不稳定 |
| 静态缩放（SmoothQuant） | 掉 2.1% | 微调时分布偏移失配 |
| 全局动态缩放 | 相近但慢 | 需要全精度权重存储 |
| 不同 OSSH 通道比例 | 5% 最佳 | 过少覆盖不够，过多开销增加 |

### 关键发现
- **OSSH 验证充分**：5% 预定义通道在微调各迭代的命中率 >90%，且跨不同模型（LLaMA-2、Phi-3、OPT）一致
- **消费级 GPU 可行**：在 RTX 2080 Super（8GB）上成功运行 LLaMA-2-7B 微调
- **跨 PEFT 兼容**：Quaff 在 LoRA、Prompt Tuning、P-tuning、IA3 四种方法上都有效
- **$(s-1)$ 缩放比 $s$ 更稳定**：减小了权重对缩放因子的敏感度，提升量化稳定性

## 亮点与洞察
- **OSSH 假设的提出具有理论优雅性**：通过观察"异常通道位置不变"这一简单性质，巧妙地解耦了 WAQ 中权重-激活的耦合瓶颈。这个假设既直观又有实验支撑
- **公式分解的巧妙性**：将 $\hat{X}(sW)$ 分解为 $\hat{X}W + \hat{x}\hat{w}$，利用补偿项的稀疏性实现几乎免费地处理异常值。这个代数变换可以迁移到其他需要动态-静态分离的场景
- **实际部署价值**：使消费级 GPU 微调成为可能，对"民主化 LLM"有直接贡献
- **$(s-1)$ trick**：对非异常通道 $s_i = 1$，$(s-1)_i = 0$，自然实现稀疏化——这个小技巧非常实用

## 局限与展望
- 仅验证了 INT8 量化，未探索更极端的低比特（INT4/INT2）场景下 OSSH 是否仍然成立
- 校准数据选择对异常通道识别的影响未充分讨论
- 动量参数 $\gamma$ 需要手动调节，未提供自适应调整方案
- OSSH 的理论解释较直觉化（"特征保持+语义一致性"），缺乏严格数学证明

## 相关工作与启发
- **vs SmoothQuant (Xiao et al., 2023)**: SmoothQuant 使用静态通道缩放，在推理场景有效但微调时失败。Quaff 通过 OSSH 实现了"目标化的动态缩放"
- **vs LLM.int8() (Dettmers et al., 2022)**: 将异常通道保持全精度计算，但引入混合精度开销。Quaff 通过补偿项方式更高效
- **vs QuaRot (Ashkboos et al., 2024)**: 用旋转替代缩放来消除异常值，但旋转矩阵计算引入额外开销。Quaff 仅处理 5% 通道更轻量

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ OSSH 假设新颖且有说服力，公式解耦优雅
- 实验充分度: ⭐⭐⭐⭐⭐ 10 个基准、3 个模型、4 种 PEFT 方法，含消费级 GPU 部署验证
- 写作质量: ⭐⭐⭐⭐ 从问题→假设→方法→验证逻辑清晰
- 价值: ⭐⭐⭐⭐⭐ 兼顾理论贡献和实际部署价值，消费级 GPU 微调意义重大

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] C3A: Parameter-Efficient Fine-Tuning via Circular Convolution](parameter-efficient_fine-tuning_via_circular_convolution.md)
- [\[ACL 2025\] State-offset Tuning: State-based Parameter-Efficient Fine-Tuning for State Space Models](state_offset_tuning_ssm_peft.md)
- [\[ACL 2025\] Trans-PEFT: Transferable Parameter-Efficient Fine-Tuning on Evolving Base Models](trans_peft_transferable.md)
- [\[ACL 2025\] L4Q: Parameter Efficient Quantization-Aware Fine-Tuning on Large Language Models](l4q_parameter_efficient_quantization_aware_finetuning.md)
- [\[ICCV 2025\] Generalized Tensor-based Parameter-Efficient Fine-Tuning via Lie Group Transformations](../../ICCV2025/model_compression/generalized_tensor-based_parameter-efficient_fine-tuning_via_lie_group_transform.md)

</div>

<!-- RELATED:END -->
