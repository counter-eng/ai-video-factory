# AI Video Factory

[English](README.md)

**AI 视频生产流水线** — 给个主题，出成品视频。

## 工作流程

```
主题 → [LLM 写剧本] → [TTS 配音] → [AI 生图] → [图转视频] → [BGM + 组装] → MP4
```

图片生成和视频转换在你的本地 GPU 上运行。写剧本需要 LLM（有免费方案）。

## 快速开始（3 条命令）

```bash
# 1. 安装
git clone https://github.com/YOUR_USERNAME/ai-video-factory.git
cd ai-video-factory && pip install -r requirements.txt

# 2. 配置（交互式向导 — 选一下 LLM 提供商就行）
python setup.py

# 3. 生成视频
python generate_plan.py "雷达的工作原理" --language zh-cn --produce
```

就这么简单。脚本会调用你选的 LLM 写旁白和画面描述，然后在本地生产视频。

## 配置向导

```bash
python setup.py
```

向导只问 3 个问题：
1. **选 LLM 提供商** — Ollama（免费本地）/ DeepSeek / OpenAI / Gemini / 硅基流动 / 自定义
2. **ComfyUI 路径** — 你的 ComfyUI 输出目录
3. **视频编码** — NVIDIA GPU 还是 CPU

自动写好 `config.json` 和 `.env`。完事。

**或者手动配置：** 把 `.env.example` 复制成 `.env`，取消注释你的提供商那两行：
```bash
# 例如用 DeepSeek
OPENAI_BASE_URL=https://api.deepseek.com/v1
OPENAI_API_KEY=sk-你的密钥

# 或者用硅基流动
OPENAI_BASE_URL=https://api.siliconflow.cn/v1
OPENAI_API_KEY=sk-你的密钥
```

## 使用方法

### 一键生成（推荐）

```bash
# 中文视频
python generate_plan.py "量子计算原理" --language zh-cn --produce

# 英文视频
python generate_plan.py "How GPS works" --produce

# 竖版短视频 (9:16)
python generate_plan.py "为什么冰是滑的" --language zh-cn --short --produce
```

### 分步执行

```bash
# 第1步：只生成剧本（先看看质量）
python generate_plan.py "雷达工作原理" --language zh-cn

# 第2步：检查剧本
cat output/plan_20260307_/production_plan.json

# 第3步：满意了再生产
python produce_from_plan.py output/plan_20260307_.../production_plan.json
```

### 用自己写的剧本

也可以跳过 `generate_plan.py`，自己写 `production_plan.json`。格式见 `examples/minimal_plan.json`。

## LLM 提供商

任何 OpenAI 兼容接口都能用。只需要设置 2 个环境变量：

| 提供商 | Base URL | 说明 |
|--------|----------|------|
| **Ollama** (本地) | `http://localhost:11434/v1` | 免费，不要 key。安装: [ollama.com](https://ollama.com) |
| **DeepSeek** | `https://api.deepseek.com/v1` | 便宜，国内直连 |
| **硅基流动** | `https://api.siliconflow.cn/v1` | 国内，多模型可选 |
| **智谱 AI** | `https://open.bigmodel.cn/api/paas/v4` | 国内，GLM 系列 |
| **OpenAI** | `https://api.openai.com/v1` | 推荐 GPT-4o-mini |
| **Gemini** | `https://generativelanguage.googleapis.com/v1beta/openai` | 有免费额度 |
| **自定义** | `http://你的服务器/v1` | LM Studio, vLLM 等 |

## 硬件要求

| 组件 | 最低配置 | 推荐配置 |
|------|---------|---------|
| GPU | 8GB 显存（仅生图） | 16GB 显存（生图 + 图转视频） |
| 内存 | 16GB | 32GB |
| 硬盘 | 50GB 可用空间 | 100GB+ |

还需要: [ComfyUI](https://github.com/comfyanonymous/ComfyUI) + Flux.1-dev 模型 + ffmpeg

## 生产管线

| 阶段 | 引擎 | 需要 GPU？ |
|------|------|-----------|
| 写剧本 | 你选的 LLM（本地或云端） | 不需要 |
| 配音 | Edge-TTS（微软免费） | 不需要 |
| 生图 | ComfyUI + Flux | 需要 |
| 图转视频 | HunyuanVideo（可选） | 需要 |
| 背景音乐 | 本地文件或 Vertex AI | 不需要 |
| 视频组装 | moviepy + ffmpeg | 不需要 |

支持**断点续传** — 随时中断，重新运行同一命令自动跳过已完成步骤。

## 项目结构

```
ai-video-factory/
  setup.py                # 交互式配置向导
  generate_plan.py        # 主题 → 生产计划（调用 LLM）
  produce_from_plan.py    # 计划 → 成品视频
  main.py                 # 生产管线核心
  config.example.json     # 配置模板
  .env.example            # API Key 模板（选你的提供商）
  examples/               # 示例生产计划
  modules/
    llm_brain.py          # LLM 接口（OpenAI 兼容）
    tts_engine.py         # TTS 配音（Edge-TTS）
    comfyui_bridge.py     # ComfyUI 通信（Flux 生图 + HunyuanVideo）
    video_assembler.py    # 视频组装（moviepy + ffmpeg）
    bgm_engine.py         # 背景音乐（本地文件 / Vertex AI）
    youtube_uploader.py   # YouTube 上传（可选）
    system_monitor.py     # 系统监控（GPU/内存/硬盘）
    semantic_firewall.py  # 内容安全过滤
    utils.py              # 工具函数
```

## 许可证

MIT
