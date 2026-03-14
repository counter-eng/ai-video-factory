# AI Video Factory International

AI video production for international users. This edition keeps the codebase focused on globally accessible providers and avoids region-switching logic.

## Supported Providers

| Component | Providers |
| --- | --- |
| LLM | Ollama, OpenAI, Gemini, OpenAI-compatible APIs |
| Image | ComfyUI + Flux, Gemini, OpenAI, Together AI, Fireworks AI, Replicate, Custom URL |
| Video | Local HunyuanVideo, FAL.ai, Replicate, RunwayML, Ken Burns fallback |
| TTS | Edge-TTS, local CosyVoice, Custom API |
| BGM | Built-in pack, local ACE-Step, custom audio file |

## Quick Start

```bash
git clone https://github.com/counter-eng/ai-video-factory-international.git
cd ai-video-factory-international
pip install -r requirements.txt
python setup.py
python generate_plan.py "Why do planes leave white trails?" --produce
```

Recommended starter stack:

- LLM: Ollama
- Image: Gemini or local ComfyUI
- TTS: Edge-TTS
- Video: Ken Burns or local HunyuanVideo

## Examples

- Script example: [examples/sample_script.txt](examples/sample_script.txt)
- Minimal config: [examples/sample_config.json](examples/sample_config.json)
- Manual production plan: [examples/minimal_plan.json](examples/minimal_plan.json)

## Notes

- This repository is independent from the China edition.
- No region toggle logic is shared between editions.
- Existing `modules/` production logic is preserved; new work should integrate around it.

## License

[Business Source License 1.1](LICENSE)

Free for individuals and small teams (5 people or fewer). Converts to Apache License 2.0 on 2029-03-14.
