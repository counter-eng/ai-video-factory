# AI Video Factory

[中文说明](README_CN.md)

**AI-powered video production pipeline** — give it a topic, get a finished video.

## How It Works

```
Topic → [LLM writes script] → [TTS voice] → [AI images] → [img2vid] → [BGM + assembly] → MP4
```

Everything runs on your local GPU. Cloud LLM is needed for script writing (free options available).

## Quick Start (3 commands)

```bash
# 1. Install
git clone https://github.com/YOUR_USERNAME/ai-video-factory.git
cd ai-video-factory && pip install -r requirements.txt

# 2. Setup (interactive wizard — pick your LLM provider, done)
python setup.py

# 3. Make a video
python generate_plan.py "How radar works" --produce
```

That's it. The script calls your LLM to write the narration and image prompts, then produces the video locally.

## Setup Wizard

```bash
python setup.py
```

The wizard asks 3 questions:
1. **Pick your LLM** — Ollama (free local) / DeepSeek / OpenAI / Gemini / SiliconFlow / custom
2. **ComfyUI path** — where your ComfyUI output folder is
3. **Video codec** — NVIDIA GPU or CPU

It writes `config.json` and `.env` for you. Done.

**Or configure manually:** copy `.env.example` to `.env`, uncomment 2 lines for your provider:
```bash
# Example: using DeepSeek
OPENAI_BASE_URL=https://api.deepseek.com/v1
OPENAI_API_KEY=sk-your-key-here
```

## Usage

### Generate + Produce (one command)

```bash
# English video
python generate_plan.py "How GPS satellites work" --produce

# Chinese video
python generate_plan.py "量子计算原理" --language zh-cn --produce

# Short video (vertical 9:16)
python generate_plan.py "Why ice is slippery" --short --produce
```

### Step by Step

```bash
# Step 1: Generate script only (review before producing)
python generate_plan.py "How radar works"

# Step 2: Review the plan
cat output/plan_20260307_how_radar_works/production_plan.json

# Step 3: Start production
python produce_from_plan.py output/plan_20260307_how_radar_works/production_plan.json
```

### Use Your Own Script

You can skip `generate_plan.py` entirely and write your own `production_plan.json`. See `examples/minimal_plan.json` for the schema.

## LLM Providers

Any OpenAI-compatible API works. Just set 2 environment variables:

| Provider | Base URL | Notes |
|----------|----------|-------|
| **Ollama** (local) | `http://localhost:11434/v1` | Free, no key needed. Install: [ollama.com](https://ollama.com) |
| **DeepSeek** | `https://api.deepseek.com/v1` | Cheap, China-friendly |
| **OpenAI** | `https://api.openai.com/v1` | GPT-4o-mini recommended |
| **Gemini** | `https://generativelanguage.googleapis.com/v1beta/openai` | Free tier available |
| **SiliconFlow** | `https://api.siliconflow.cn/v1` | China, many models |
| **Zhipu AI** | `https://open.bigmodel.cn/api/paas/v4` | China, GLM models |
| **Custom** | `http://your-server/v1` | LM Studio, vLLM, etc. |

## Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU | 8GB VRAM (images only) | 16GB VRAM (images + img2vid) |
| RAM | 16GB | 32GB |
| Disk | 50GB free | 100GB+ |

Also need: [ComfyUI](https://github.com/comfyanonymous/ComfyUI) + Flux.1-dev model + ffmpeg

## Production Pipeline

| Stage | Engine | GPU? |
|-------|--------|------|
| Script writing | Your LLM (local or cloud) | No |
| TTS voice | Edge-TTS (free Microsoft) | No |
| Image generation | ComfyUI + Flux | Yes |
| Image-to-video | HunyuanVideo (optional) | Yes |
| Background music | Local files or Vertex AI | No |
| Video assembly | moviepy + ffmpeg | No |

Supports **checkpoint resume** — interrupt anytime, re-run to continue.

## Project Structure

```
ai-video-factory/
  setup.py                # Interactive setup wizard
  generate_plan.py        # Topic → production plan (via LLM)
  produce_from_plan.py    # Plan → finished video
  main.py                 # Core production pipeline
  config.example.json     # Config template
  .env.example            # API key template (pick your provider)
  examples/               # Example production plans
  modules/
    llm_brain.py          # LLM interface (OpenAI-compatible)
    tts_engine.py         # TTS (Edge-TTS)
    comfyui_bridge.py     # ComfyUI (Flux images + HunyuanVideo)
    video_assembler.py    # Video assembly (moviepy + ffmpeg)
    bgm_engine.py         # BGM (local files / Vertex AI)
    youtube_uploader.py   # YouTube upload (optional)
    system_monitor.py     # GPU/RAM/disk monitoring
    semantic_firewall.py  # Content safety filter
    utils.py              # Shared utilities
```

## License

MIT
