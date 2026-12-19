---
title: >-
  ICLR2027 计算生物论文汇总 · 18篇论文解读
description: >-
  18篇ICLR2027的计算生物方向论文解读，涵盖生物分子、少样本学习、扩散模型等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "计算生物"
  - "论文解读"
  - "论文笔记"
  - "生物分子"
  - "少样本学习"
  - "扩散模型"
item_list:
  - u: "brainwidebench_benchmarking_large-scale_pretraining_and_across-animal_transfer_i/"
    t: "BrainWideBench: Benchmarking large-scale pretraining and across-animal transfer in multi-region neural recordings"
  - u: "calibhyper_chance-corrected_relational_hypergraphs_for_few-shot_molecular_proper/"
    t: "CalibHyper: Chance-Corrected Relational Hypergraphs for Few-Shot Molecular Property Prediction"
  - u: "co-folding_with_a_soup_of_representations/"
    t: "Co-folding with a Soup of Representations"
  - u: "continuous_variational_synthesis/"
    t: "Continuous Variational Synthesis"
  - u: "crndiff_count-native_diffusion_framework_via_chemical_reaction_networks/"
    t: "CRNDiff: Count-Native Diffusion Framework via Chemical Reaction Networks"
  - u: "designing_protein_structures_from_natural_language/"
    t: "Designing Protein Structures from Natural Language"
  - u: "evolutionary_one-step_generators_fast_and_diverse_sampling_for_discrete_design/"
    t: "Evolutionary One-Step Generators: Fast and Diverse Sampling for Discrete Design"
  - u: "few-shot_bioactivity_prediction_with_meta-learning_under_assay_heterogeneity/"
    t: "Few-Shot Bioactivity Prediction with Meta-Learning under Assay Heterogeneity"
  - u: "finsler_flow_matching_dynamics-aware_geodesic_interpolation_for_single-snapshot_/"
    t: "Finsler Flow Matching: Dynamics-Aware Geodesic Interpolation for Single-Snapshot Trajectory Inference"
  - u: "gems_molecular_structure_elucidation_as_learned_search_over_isomer_graphs/"
    t: "GEMS: MOLECULAR STRUCTURE ELUCIDATION AS LEARNED SEARCH OVER ISOMER GRAPHS"
  - u: "koopcell_koopman-based_generative_model_for_learning_single-cell_dynamics_from_d/"
    t: "KoopCell: Koopman-Based Generative Model for Learning Single-Cell Dynamics from Distribution Snapshots"
  - u: "neural_petri_flows_for_chemical_reactions/"
    t: "Neural Petri flows for chemical reactions"
  - u: "ragenome_scaling_retrieval-based_genomic_language_models_to_long_contexts/"
    t: "RAGenome: Scaling Retrieval-Based Genomic Language Models to Long Contexts"
  - u: "scalable_diffusion_sbi_for_compositional_inference_under_simulator_misspecificat/"
    t: "Scalable Diffusion SBI for Compositional Inference under Simulator Misspecification"
  - u: "sigma_semantic_identifier_grouping_for_molecular_autoregression/"
    t: "SIGMA: Semantic Identifier Grouping for Molecular Autoregression"
  - u: "supratito_transferable_generative_molecular_dynamics_for_supramolecular_systems/"
    t: "SupraTITO: Transferable Generative Molecular Dynamics for Supramolecular Systems"
  - u: "taxomfm_a_taxonomy-aware_foundation_model_for_the_human_gut_microbiome/"
    t: "TaxoMFM: A Taxonomy-Aware Foundation Model for the Human Gut Microbiome"
  - u: "when_do_biological_reasoning_models_use_their_biological_inputs/"
    t: "When Do Biological Reasoning Models Use Their Biological Inputs?"
item_total: 18
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🧬 计算生物

**🔬 ICLR2027** · **18** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (5)](../../AAAI2027/computational_biology/index.md) · [🧠 NeurIPS2026 (85)](../../NeurIPS2026/computational_biology/index.md) · [💬 EMNLP2026 (1)](../../EMNLP2026/computational_biology/index.md) · [🎞️ ECCV2026 (8)](../../ECCV2026/computational_biology/index.md) · [📷 CVPR2026 (21)](../../CVPR2026/computational_biology/index.md) · [🔬 ICLR2026 (155)](../../ICLR2026/computational_biology/index.md)

🔥 **高频主题：** 生物分子 ×5 · 少样本学习 ×2 · 扩散模型 ×2

**[BrainWideBench: Benchmarking large-scale pretraining and across-animal transfer in multi-region neural recordings](brainwidebench_benchmarking_large-scale_pretraining_and_across-animal_transfer_i.md)**

:   本文基于国际大脑实验室（IBL）覆盖 139 只小鼠、276 个脑区、超 600 小时的 Brainwide Map 单脉冲电生理数据，提出面向多脑区跨个体迁移的统一评测基准 BrainWideBench，涵盖行为解码、神经活动预测与脑区身份识别三大任务套件，并系统评测了主流单会话模型与大规模预训练模型的迁移能力与局限。

**[CalibHyper: Chance-Corrected Relational Hypergraphs for Few-Shot Molecular Property Prediction](calibhyper_chance-corrected_relational_hypergraphs_for_few-shot_molecular_proper.md)**

:   CalibHyper 用机会校正的四态联合标签残差替代二元标签一致性监督，并由预测残差直接驱动分子条件化的有符号三元超边消息传递，在 5 个基准、13 个数据集的 1-shot 与 10-shot 共 26 个评测条件上全面超越此前最强的 ReCoG 等基线。

**[Co-folding with a Soup of Representations](co-folding_with_a_soup_of_representations.md)**

:   本文提出 SOUPFOLD，无需重新训练任何基础模型，仅通过轻量级单层 MLP 将多个现成共折叠模型（AlphaFold3、Protenix、ESMFold2、OpenDDE）的配对表示映射到同一锚点表示空间进行加权融合，在抗体-抗原、蛋白-配体、分子胶、GPCR 和寡聚体等基准上一致超越单模型与样本级集成。

**[Continuous Variational Synthesis](continuous_variational_synthesis.md)**

:   本文提出连续变分合成（cVS），先在无约束的连续单纯形空间中通过梯度下降进行前向 KL 预训练与反向 KL 微调，再经后训练量化映射到合成仪的离散碱基混合目录，在酶、多肽、抗体 CDRH3 与启动子设计四类任务上全面推进质量-多样性帕累托前沿，并经湿实验测序验证其在体外得以保持。

**[CRNDiff: Count-Native Diffusion Framework via Chemical Reaction Networks](crndiff_count-native_diffusion_framework_via_chemical_reaction_networks.md)**

:   本文提出基于随机化学反应网络（CRN）的计数原生扩散框架 CRNDiff，通过独立生灭过程获得闭式转移核、数据驱动的终止加噪时间与倾斜 Feynman-Kac（FK）推理时引导，在不重训冻结生成器的前提下显著提升了人类心脏单细胞 RNA 测序中稀有细胞群的条件生成保真度与谱系多样性。

**[Designing Protein Structures from Natural Language](designing_protein_structures_from_natural_language.md)**

:   本文构建了包含 180 万结构与 5240 万文本描述的配对数据集 Prompteina-Data，并提出首个以自然语言为统一条件接口的全原子蛋白质结构与序列联合生成模型 Prompteina，在 18 项结构可控任务中 15 项领先、在 20 个靶点的智能体结合蛋白设计中将界面置信度提升 14%，并通过湿实验成功为尚无从头设计先例的 GM2A 靶点筛选出 9 个结合蛋白（最强表观 $K_D$ 达 107 nM）。

**[Evolutionary One-Step Generators: Fast and Diverse Sampling for Discrete Design](evolutionary_one-step_generators_fast_and_diverse_sampling_for_discrete_design.md)**

:   本文提出 EGO（Evolutionary Generators with One-step inference），利用共享 Gumbel 噪声的对偶低秩进化策略直接基于硬解码离散图的分布匹配、结构约束和历史稀缺度奖励来训练紧凑一步生成器，在分子生成、骨架补全和神经架构搜索上以单次前向推理产出远多于基线的去重有效候选。

**[Few-Shot Bioactivity Prediction with Meta-Learning under Assay Heterogeneity](few-shot_bioactivity_prediction_with_meta-learning_under_assay_heterogeneity.md)**

:   本文系统证实了元训练任务异质性会显著削弱少样本生物活性预测的元学习性能，并提出 MetaHeta 框架，通过将相关实验的辅助数据作为条件输入并结合精确上下文自注意力与 FAVOR+ 线性辅助自注意力，在 ChEMBL（FS-Mol）与 BindingDB 回顾性贝叶斯优化中取得全面领先。

**[Finsler Flow Matching: Dynamics-Aware Geodesic Interpolation for Single-Snapshot Trajectory Inference](finsler_flow_matching_dynamics-aware_geodesic_interpolation_for_single-snapshot_.md)**

:   本文提出 Finsler Flow Matching (FFM)，从单细胞马尔可夫转移矩阵的一阶与二阶局部矩构造受 Freidlin-Wentzell 最小作用量启发的 Randers 几何，进而指导神经测地线插值、非对称最优传输耦合与各向异性随机流匹配，在合成鞍面及胰腺/器官类分化基准上显著提升了缺失中间细胞群的恢复精度。

**[GEMS: MOLECULAR STRUCTURE ELUCIDATION AS LEARNED SEARCH OVER ISOMER GRAPHS](gems_molecular_structure_elucidation_as_learned_search_over_isomer_graphs.md)**

:   本文提出 GEMS，将已知分子式的小分子串联质谱（MS/MS）结构解析建模为同分异构体图上的学习式搜索：利用冻结的 MIST 指纹预测与候选分子局部原子环境的显式对齐，通过一次前向传播对所有保分子式、保化合价的 2-switch 键编辑打分并执行多起点束搜索，在 NPLIB1 和 MassSpecGym 上均取得领先的 Hit@1（29.64% / 30.22%）与 Hit@10（50.81% / 41.33%），且 NPLIB1 端到端推理仅需约 3.3 分钟（相较 FRIGID 的 26.2 小时提速数百倍）。

**[KoopCell: Koopman-Based Generative Model for Learning Single-Cell Dynamics from Distribution Snapshots](koopcell_koopman-based_generative_model_for_learning_single-cell_dynamics_from_d.md)**

:   本文提出基于 Koopman-Mori-Zwanzig 理论的生成式动力学框架 KoopCell 及其记忆增强版 KoopCell-M，仅从时间稀疏且无细胞配对的单细胞分布快照中交替学习线性潜空间动力学与表征，并引入非马尔可夫记忆显式建模发育分支，在三个高维 scRNA-seq 数据集的外推任务上将平均 $W_2$ 误差较最强基线降低 2.0%–7.3%。

**[Neural Petri flows for chemical reactions](neural_petri_flows_for_chemical_reactions.md)**

:   本文提出 Neural Petri Flow（NPF），将 Petri 网的激发形式、使能规则与状态方程硬编码为无参层，仅学习跃迁速率律或分类读出，在化合价网与电子网上统一解决了原子映射、反应分类、正向产物预测与基元机理预测，并在任意权重下严格保证化合价与电子守恒。

**[RAGenome: Scaling Retrieval-Based Genomic Language Models to Long Contexts](ragenome_scaling_retrieval-based_genomic_language_models_to_long_contexts.md)**

:   本文提出首个检索式基因组语言模型 RAGenome，通过丢弃全基因组比对中的空位（gap）并结合 RoPE 列位置对齐、系统发育预算采样与局部/跨物种交替注意力，将显式进化建模的上下文窗口扩展至 13,312 nt（约为现有 MSA 基因组模型的 100 倍），在仅用 168M 参数和 16,032 GPU 小时的条件下，将基因发现 MCC 从 GPN-Star 的 0.45 提升至 0.60，同时在 ClinVar 致病变异预测上保持 0.87 AUROC。

**[Scalable Diffusion SBI for Compositional Inference under Simulator Misspecification](scalable_diffusion_sbi_for_compositional_inference_under_simulator_misspecificat.md)**

:   本文提出了一套统一的扩散式基于模拟的推断（SBI）框架，通过观测数量自适应的连续时间组合采样（F-NPSE-SDE）、采样时分层块更新（HBDS）以及路径正则化似然微调与 Girsanov 路径散度定位，在单一预训练条件扩散模型上同时实现多观测组合、分层潜变量推断与模拟器失配校正，并成功应用于包含 940 条跨细胞系观测的 BMP 信号通路模型。

**[SIGMA: Semantic Identifier Grouping for Molecular Autoregression](sigma_semantic_identifier_grouping_for_molecular_autoregression.md)**

:   SIGMA 通过构造经化学校验的同后缀三元组，在不改动语言模型结构与推理开销的前提下，对等价分子序列化历史在共享后缀的每一个预测位置施加密集隐状态对齐与有限边界负例分离，在 SMILES/SELFIES 生成分布保真度与分子性质预测任务上取得一致提升。

**[SupraTITO: Transferable Generative Molecular Dynamics for Supramolecular Systems](supratito_transferable_generative_molecular_dynamics_for_supramolecular_systems.md)**

:   本文提出面向周期性超分子体系的可迁移生成式分子动力学框架 SupraTITO，通过分子一致的最小镜像位移目标与周期性几何感知的 Transformer 条件流匹配，在多肽自组装基准上实现对未见序列和训练外浓度的结构与动力学高保真泛化。

**[TaxoMFM: A Taxonomy-Aware Foundation Model for the Human Gut Microbiome](taxomfm_a_taxonomy-aware_foundation_model_for_the_human_gut_microbiome.md)**

:   本文提出分类学感知的人类肠道微生物组基础模型 TaxoMFM，将「种—属—科—目」生物分类层级融入关系偏置编码器与自顶向下层级成分解码器，并在新构建的 100,806 样本数据集 TaxoGut-HPP 上全面超越现有基础模型，在结直肠癌、2 型糖尿病和炎症性肠病的跨队列零样本迁移中分别取得 0.838、0.736 和 0.722 的 AUROC。

**[When Do Biological Reasoning Models Use Their Biological Inputs?](when_do_biological_reasoning_models_use_their_biological_inputs.md)**

:   本文提出了一套涵盖受控扰动、跨实体证据冲突、线性探针与推理轨迹审计的四维诊断框架，在 DNA、蛋白质和单细胞三大模态的 6 个生物推理模型上发现：BioReason 与 BioReason-Pro 在基准上取得高分却几乎未利用 Evo2 和 ESM3 表征（证据冲突中分别有 97.9% 与 99.7% 偏向文本），且 SFT/RL 后训练提升准确率并不意味着提升了生物表征的实际贡献。
