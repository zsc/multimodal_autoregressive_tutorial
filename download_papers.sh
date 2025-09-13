#!/bin/bash

# 多模态自回归世界模型教程 - 论文下载脚本
# Multimodal Autoregressive World Model Tutorial - Paper Download Script

set -e

# 创建论文存储目录
mkdir -p papers/{core,application,technical}

echo "开始下载核心论文..."

# 核心论文 (Core Papers)
echo "下载 ARMOR v0.1..."
# ARMOR v0.1: Asymmetric Retrieval Augmented Multimodal Object Reasoning
curl -L "https://arxiv.org/pdf/2410.12094.pdf" -o "papers/core/armor_v0.1.pdf" || echo "ARMOR v0.1 下载失败"

echo "下载多模态基础模型(IMU)..."
# Multimodal Foundation Models with IMU
curl -L "https://arxiv.org/pdf/2410.12848.pdf" -o "papers/core/multimodal_imu.pdf" || echo "多模态IMU论文下载失败"

echo "下载统一多模态架构综述..."
# Unified Multimodal Architecture Survey
curl -L "https://arxiv.org/pdf/2410.13537.pdf" -o "papers/core/unified_multimodal_survey.pdf" || echo "统一多模态综述下载失败"

echo "开始下载应用论文..."

# 应用论文 (Application Papers)
echo "下载 MUVO..."
# MUVO: Multimodal World Models
curl -L "https://arxiv.org/pdf/2405.17739.pdf" -o "papers/application/muvo.pdf" || echo "MUVO 下载失败"

echo "下载 BEVWorld..."
# BEVWorld: Multimodal World Model for Autonomous Driving
curl -L "https://arxiv.org/pdf/2407.05679.pdf" -o "papers/application/bevworld.pdf" || echo "BEVWorld 下载失败"

echo "下载人形机器人世界模型..."
# Humanoid Robot World Model
curl -L "https://arxiv.org/pdf/2410.06481.pdf" -o "papers/application/humanoid_world_model.pdf" || echo "人形机器人世界模型下载失败"

echo "开始下载技术论文..."

# 技术论文 (Technical Papers)
echo "下载大规模视觉编码器预训练..."
# Large-scale Vision Encoder Pretraining
curl -L "https://arxiv.org/pdf/2410.14278.pdf" -o "papers/technical/vision_encoder_pretraining.pdf" || echo "视觉编码器预训练论文下载失败"

echo "下载 ACDC..."
# ACDC: Autoregressive Coherent Multimodal Generation
curl -L "https://arxiv.org/pdf/2410.12971.pdf" -o "papers/technical/acdc.pdf" || echo "ACDC 下载失败"

# 额外相关论文
echo "下载额外相关论文..."

echo "下载视觉自回归模型..."
# Visual Autoregressive Models
curl -L "https://arxiv.org/pdf/2404.02905.pdf" -o "papers/technical/visual_autoregressive.pdf" || echo "视觉自回归模型下载失败"

echo "下载多模态transformer..."
# Multimodal Transformer for Video+Text
curl -L "https://arxiv.org/pdf/2410.14276.pdf" -o "papers/technical/multimodal_transformer.pdf" || echo "多模态transformer下载失败"

echo "下载世界模型综述..."
# World Models Survey
curl -L "https://arxiv.org/pdf/2405.12506.pdf" -o "papers/core/world_models_survey.pdf" || echo "世界模型综述下载失败"

# 2025年最新论文 (Latest 2025 Papers)
echo "下载2025年最新论文..."

echo "下载 WorldVLA..."
# WorldVLA: Towards Autoregressive Action World Model (2025)
curl -L "https://arxiv.org/pdf/2506.21539.pdf" -o "papers/core/worldvla_2025.pdf" || echo "WorldVLA 下载失败"

echo "下载 VARGPT..."
# VARGPT: Unified Understanding and Generation in Visual Autoregressive MLLM (2025)
curl -L "https://arxiv.org/pdf/2501.12327.pdf" -o "papers/core/vargpt_2025.pdf" || echo "VARGPT 下载失败"

echo "下载 DeepVerse..."
# DeepVerse: 4D Autoregressive Video Generation as a World Model (2025)
curl -L "https://arxiv.org/pdf/2506.01103.pdf" -o "papers/application/deepverse_2025.pdf" || echo "DeepVerse 下载失败"

echo "下载 MIDAS..."
# MIDAS: Multimodal Interactive Digital-humAn Synthesis (2025)
curl -L "https://arxiv.org/pdf/2508.19320.pdf" -o "papers/application/midas_2025.pdf" || echo "MIDAS 下载失败"

echo "下载 Vision Foundation Models Tokenizer..."
# Vision Foundation Models as Visual Tokenizers (2025)
curl -L "https://arxiv.org/pdf/2507.08441.pdf" -o "papers/technical/vfm_tokenizer_2025.pdf" || echo "VFM Tokenizer 下载失败"

echo "下载 Continuous Visual Autoregressive..."
# Continuous Visual Autoregressive Generation via Score Maximization (2025)
curl -L "https://arxiv.org/pdf/2505.07812.pdf" -o "papers/technical/continuous_var_2025.pdf" || echo "Continuous VAR 下载失败"

echo "下载 UniFluid..."
# Unified Autoregressive Visual Generation and Understanding (2025)
curl -L "https://arxiv.org/pdf/2503.13436.pdf" -o "papers/core/unifluid_2025.pdf" || echo "UniFluid 下载失败"

echo "下载 Gemini Robotics..."
# Gemini Robotics: Bringing AI into the Physical World (2025)
curl -L "https://arxiv.org/pdf/2503.20020.pdf" -o "papers/application/gemini_robotics_2025.pdf" || echo "Gemini Robotics 下载失败"

echo "下载 Embodied AI Agents..."
# Embodied AI Agents: Modeling the World (2025)
curl -L "https://arxiv.org/pdf/2506.22355.pdf" -o "papers/application/embodied_ai_2025.pdf" || echo "Embodied AI Agents 下载失败"

echo "下载 Multimodal Embodied Large Models Survey..."
# Exploring Embodied Multimodal Large Models (2025)
curl -L "https://arxiv.org/pdf/2502.15336.pdf" -o "papers/core/emlm_survey_2025.pdf" || echo "EMLM Survey 下载失败"

# Wayve GAIA系列论文 (Wayve GAIA Series Papers)
echo "下载Wayve GAIA系列论文..."

echo "下载 GAIA-1..."
# GAIA-1: A Generative World Model for Autonomous Driving
curl -L "https://arxiv.org/pdf/2309.17080.pdf" -o "papers/application/gaia1_wayve.pdf" || echo "GAIA-1 下载失败"

echo "下载 GAIA-2..."
# GAIA-2: A Controllable Multi-View Generative World Model for Autonomous Driving (2025)
curl -L "https://arxiv.org/pdf/2503.20523.pdf" -o "papers/application/gaia2_wayve_2025.pdf" || echo "GAIA-2 下载失败"

echo "下载 World Models for Autonomous Driving Survey..."
# World Models for Autonomous Driving: An Initial Survey
curl -L "https://arxiv.org/pdf/2403.02622.pdf" -o "papers/core/world_models_driving_survey.pdf" || echo "自动驾驶世界模型综述下载失败"

echo "下载 Probing Multimodal LLMs as World Models for Driving..."
# Probing Multimodal LLMs as World Models for Driving
curl -L "https://arxiv.org/pdf/2405.05956.pdf" -o "papers/application/multimodal_llm_driving.pdf" || echo "多模态LLM驾驶论文下载失败"

# 创建论文索引文件
echo "创建论文索引..."
cat > papers/README.md << 'EOF'
# 多模态自回归世界模型教程 - 论文资源

## 核心论文 (Core Papers)
- `core/armor_v0.1.pdf` - ARMOR v0.1: 非对称协同多模态生成
- `core/multimodal_imu.pdf` - 多模态基础模型: 视频+IMU+文本融合
- `core/unified_multimodal_survey.pdf` - 统一多模态架构综述
- `core/world_models_survey.pdf` - 世界模型综述

### 2025年核心论文
- `core/worldvla_2025.pdf` - WorldVLA: 自回归动作世界模型
- `core/vargpt_2025.pdf` - VARGPT: 统一视觉自回归多模态大语言模型
- `core/unifluid_2025.pdf` - UniFluid: 统一自回归视觉生成与理解
- `core/emlm_survey_2025.pdf` - 具身多模态大模型综述

## 应用论文 (Application Papers)
- `application/muvo.pdf` - MUVO: 多模态世界模型
- `application/bevworld.pdf` - BEVWorld: 自动驾驶世界模型
- `application/humanoid_world_model.pdf` - 人形机器人世界模型

### 2025年应用论文
- `application/deepverse_2025.pdf` - DeepVerse: 4D自回归视频生成世界模型
- `application/midas_2025.pdf` - MIDAS: 多模态交互数字人合成
- `application/gemini_robotics_2025.pdf` - Gemini机器人: AI进入物理世界
- `application/embodied_ai_2025.pdf` - 具身AI智能体: 世界建模

### Wayve GAIA系列论文
- `application/gaia1_wayve.pdf` - GAIA-1: 自动驾驶生成式世界模型
- `application/gaia2_wayve_2025.pdf` - GAIA-2: 可控多视角生成式世界模型
- `application/multimodal_llm_driving.pdf` - 多模态LLM作为驾驶世界模型
- `core/world_models_driving_survey.pdf` - 自动驾驶世界模型综述

## 技术论文 (Technical Papers)
- `technical/vision_encoder_pretraining.pdf` - 大规模视觉编码器预训练
- `technical/acdc.pdf` - ACDC: 自回归一致性多模态生成
- `technical/visual_autoregressive.pdf` - 视觉自回归模型
- `technical/multimodal_transformer.pdf` - 多模态Transformer

### 2025年技术论文
- `technical/vfm_tokenizer_2025.pdf` - 视觉基础模型作为视觉分词器
- `technical/continuous_var_2025.pdf` - 连续视觉自回归生成

## 使用说明
这些论文按照教程章节需求分类整理，用于支撑各章节的理论基础和前沿技术介绍。
EOF

echo "论文下载完成！"
echo "论文存储在 papers/ 目录下，按照 core/application/technical 分类"
echo "查看 papers/README.md 了解详细索引"

# 检查下载结果
echo ""
echo "下载结果统计："
echo "核心论文: $(ls papers/core/*.pdf 2>/dev/null | wc -l) 个"
echo "应用论文: $(ls papers/application/*.pdf 2>/dev/null | wc -l) 个"
echo "技术论文: $(ls papers/technical/*.pdf 2>/dev/null | wc -l) 个"
echo "总计: $(find papers -name "*.pdf" 2>/dev/null | wc -l) 个论文"
echo ""
echo "2025年最新论文已包含在内，涵盖:"
echo "- 自回归世界模型最新进展"
echo "- 视觉自回归生成技术突破"
echo "- 具身AI与机器人应用"
echo "- 多模态统一架构创新"
echo "- Wayve GAIA系列: 自动驾驶世界模型前沿"