（交流可以用英文，所有文档中文，保留这句）

## 项目目标
编写一份多模态自回归世界模型的中文教程markdown，要包含大量的习题和参考答案（答案默认折叠）。
文件组织是 index.md + chapter1.md + ...
不写代码。提供 rule-of-thumb。

## Audience
veteran engineer 和 AI scientist

## 章节结构要求
每个章节应包含：
1. **开篇段落**：简要介绍本章内容和学习目标
2. **文字论述**：以文字论述为主，适当配上ASCII 图说明。数学用 latex。
3. **本章小结**：总结关键概念和公式
4. **练习题**：
   - 每章包含6-8道练习题
   - 50%基础题（帮助熟悉材料）
   - 50%挑战题（包括开放性思考题）
   - 每题提供提示（Hint）
   - 答案默认折叠，不包含代码
5. **常见陷阱与错误** (Gotchas)：每章包含该主题的常见错误和调试技巧

## 扩展章节规划（基于2025年最新论文）
第六章扩展为多个前沿技术章节：
- Chapter 6: ARMOR v0.1 - 非对称协同多模态生成
- Chapter 7: 多模态基础模型 - 视频+IMU+文本融合
- Chapter 8: 机器人世界模型 - 双自回归机制
- Chapter 9: 统一多模态架构 - AR vs 扩散vs混合模型
- Chapter 10: 视觉自回归模型进展
- Chapter 11: 自动驾驶世界模型 - Wayve GAIA系列深度解析
- Chapter 12: 具身AI与机器人应用
- Chapter 13: 未来发展方向与挑战

## 论文资源管理
**重要:** 生成相关章节时，需要参考papers 下已经下载好的论文
papers
├── README.md
├── application
│   ├── bevworld.pdf
│   ├── deepverse_2025.pdf
│   ├── embodied_ai_2025.pdf
│   ├── gaia1_wayve.pdf
│   ├── gaia2_wayve_2025.pdf
│   ├── gemini_robotics_2025.pdf
│   ├── humanoid_world_model.pdf
│   ├── midas_2025.pdf
│   ├── multimodal_llm_driving.pdf
│   └── muvo.pdf
├── core
│   ├── armor_v0.1.pdf
│   ├── emlm_survey_2025.pdf
│   ├── multimodal_imu.pdf
│   ├── unified_multimodal_survey.pdf
│   ├── unifluid_2025.pdf
│   ├── vargpt_2025.pdf
│   ├── world_models_driving_survey.pdf
│   ├── world_models_survey.pdf
│   └── worldvla_2025.pdf
└── technical
    ├── acdc.pdf
    ├── continuous_var_2025.pdf
    ├── multimodal_transformer.pdf
    ├── vfm_tokenizer_2025.pdf
    ├── vision_encoder_pretraining.pdf
    └── visual_autoregressive.pdf

### 原有核心论文
- 核心论文：ARMOR v0.1, 多模态基础模型(IMU), 统一多模态综述
- 应用论文：MUVO, BEVWorld, 人形机器人世界模型
- 技术论文：大规模视觉编码器预训练, ACDC

### 2025年最新论文（已更新）
**核心论文 (Core 2025):**
- WorldVLA: 自回归动作世界模型 (2506.21539)
- VARGPT: 统一视觉自回归多模态大语言模型 (2501.12327)
- UniFluid: 统一自回归视觉生成与理解 (2503.13436)
- 具身多模态大模型综述 (2502.15336)

**应用论文 (Application 2025):**
- DeepVerse: 4D自回归视频生成世界模型 (2506.01103)
- MIDAS: 多模态交互数字人合成 (2508.19320)
- Gemini Robotics: AI进入物理世界 (2503.20020)
- 具身AI智能体: 世界建模 (2506.22355)

**技术论文 (Technical 2025):**
- 视觉基础模型作为视觉分词器 (2507.08441)
- 连续视觉自回归生成 (2505.07812)

### Wayve GAIA系列论文（自动驾驶前沿）
**GAIA系列核心论文:**
- GAIA-1: 自动驾驶生成式世界模型 (2309.17080)
- GAIA-2: 可控多视角生成式世界模型 (2503.20523)
- 自动驾驶世界模型综述 (2403.02622)
- 多模态LLM作为驾驶世界模型 (2405.05956)
