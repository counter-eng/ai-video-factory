# -*- coding: utf-8 -*-
"""
generate_plan.py - Generate a production_plan.json from a topic using LLM,
then optionally start production.

Usage:
    python generate_plan.py "How radar works"
    python generate_plan.py "量子计算原理" --language zh-cn
    python generate_plan.py "How GPS works" --language en --scenes 10 --produce
    python generate_plan.py "AI芯片制造" --language zh-cn --short

Options:
    --language  Language code: en / zh-cn / zh-tw (default: en)
    --scenes    Number of scenes (default: 8 for long, 6 for short)
    --short     Generate a vertical short video (9:16) instead of landscape (16:9)
    --produce   Immediately start production after generating the plan
"""

import sys, os, json, argparse, asyncio
from pathlib import Path
from datetime import datetime

os.environ.setdefault("PYTHONIOENCODING", "utf-8")

FACTORY_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(FACTORY_ROOT))

from modules.utils import load_config, log
from modules.llm_brain import _call_llm, _safe_json_loads


# ── Prompt template for script generation ──
# Deliberately simple — the quality ceiling is the user's LLM, not this prompt.

_SYSTEM_PROMPT_EN = """You are a video scriptwriter. Given a topic, create a complete video production plan as JSON.

Each scene needs:
- "scene_id": sequential number starting from 1
- "vo": narration text (spoken by narrator, conversational tone, avoid jargon)
- "flux_prompt": image generation prompt in English (photorealistic, cinematic, NO text/humans/faces)
- "duration_hint": estimated duration in seconds (based on narration length)
- "hero_scene": true for 2-3 key scenes that deserve video animation, false for others
- "motion_hint": camera motion description for hero scenes (e.g. "slow push-in on circuit board")
- "voice_emotion": narrator emotion (neutral/excited/serious/contemplative/dramatic)

For multi-image scenes (when narration covers multiple concepts):
- "vo_sentences": split narration into sentences
- "sub_prompts": one image prompt per sentence
- "sentence_char_ratios": character ratio of each sentence (should sum to ~1.0)

Rules:
- Start with a hook that grabs attention in the first 5 seconds
- Each scene should cover ONE core concept
- End with a thought-provoking conclusion
- flux_prompt must be detailed: subject + composition + lighting + lens + texture
- flux_prompt must start with "photorealistic 16:9, " (or "photorealistic 9:16, " for shorts)
- NEVER include text, watermarks, human faces, or cartoon elements in flux_prompt
- Keep narration conversational — imagine explaining to a curious friend

Return ONLY valid JSON, no other text."""

_SYSTEM_PROMPT_ZH = """你是一个视频编剧。根据给定主题，创建完整的视频生产计划（JSON格式）。

每个场景需要:
- "scene_id": 从1开始的连续编号
- "vo": 旁白文本（口语化，避免学术用语，像给朋友讲故事）
- "flux_prompt": 英文图片生成提示词（写实风、电影感，禁止文字/人物/人脸）
- "duration_hint": 预估时长秒数（根据旁白字数，中文约每4字1秒）
- "hero_scene": 2-3个关键场景设为true（会生成视频动画），其余false
- "motion_hint": hero场景的镜头运动描述（英文，如 "slow push-in on circuit board"）
- "voice_emotion": 情绪标记 (neutral/excited/serious/contemplative/dramatic)

多图场景（旁白涉及多个概念时）:
- "vo_sentences": 将旁白按句拆分
- "sub_prompts": 每句对应一个图片提示词
- "sentence_char_ratios": 每句字符占比（总和约为1.0）

规则:
- 开头必须有吸引注意力的钩子（5秒内）
- 每个场景只讲一个核心概念
- 结尾要有升华或引发思考
- flux_prompt 必须详细：主体 + 构图 + 灯光 + 镜头 + 质感
- flux_prompt 必须以 "photorealistic 16:9, " 开头（竖版用 "photorealistic 9:16, "）
- flux_prompt 禁止出现文字、水印、人脸、卡通元素
- 旁白要口语化 — 想象你在给好奇的朋友讲解

只返回合法JSON，不要其他文字。"""


def _build_user_prompt(topic, language, scene_count, is_short):
    """Build the user message for the LLM"""
    aspect = "9:16 vertical (short video/Shorts)" if is_short else "16:9 landscape"
    duration = "60-90 seconds" if is_short else f"about {scene_count * 20} seconds"

    if language.startswith("zh"):
        return f"""主题: {topic}
语言: {"简体中文" if "cn" in language else "繁体中文"}
场景数: {scene_count}
画面比例: {aspect}
目标时长: {duration}
{"注意: 这是竖版短视频，节奏要快，每场5-15秒" if is_short else ""}

请生成完整的 production_plan.json（包含所有场景）。"""
    else:
        return f"""Topic: {topic}
Language: English
Scenes: {scene_count}
Aspect ratio: {aspect}
Target duration: {duration}
{"Note: This is a vertical short video. Fast pace, 5-15 seconds per scene." if is_short else ""}

Generate the complete production_plan.json with all scenes."""


def _wrap_plan(raw_scenes, topic, language, is_short):
    """Wrap LLM-generated scenes into a full production plan"""
    timestamp = datetime.now().strftime("%Y%m%d")
    # Create a safe project ID from the topic
    safe_topic = "".join(c if c.isalnum() or c == '_' else '_' for c in topic[:30]).strip('_').lower()
    project_id = f"plan_{timestamp}_{safe_topic}"

    plan = {
        "project_id": project_id,
        "workflow": "abstract",
        "stage": "A",
        "topic": topic,
        "language": language,
        "_brand_color": "rgb(0, 150, 255), electric blue",
        "_image_backend": "comfyui",
        "_is_short": is_short,
        "_bgm_prompt": "ambient electronic, cinematic underscore",
    }

    if is_short:
        plan["_ori_dims"] = {"flux_w": 768, "flux_h": 1344}
    else:
        plan["_ori_dims"] = {"flux_w": 1280, "flux_h": 720}

    # Handle different LLM response formats
    if isinstance(raw_scenes, dict):
        # LLM returned a full plan object
        if "scenes" in raw_scenes:
            plan.update({k: v for k, v in raw_scenes.items() if k != "scenes"})
            scenes = raw_scenes["scenes"]
        else:
            scenes = [raw_scenes]
    elif isinstance(raw_scenes, list):
        scenes = raw_scenes
    else:
        raise ValueError(f"Unexpected LLM response type: {type(raw_scenes)}")

    # Normalize scene fields
    for i, scene in enumerate(scenes):
        scene.setdefault("scene_id", i + 1)
        scene.setdefault("vo", "")
        scene.setdefault("flux_prompt", "")
        scene.setdefault("duration_hint", 15)
        scene.setdefault("hero_scene", False)
        scene.setdefault("motion_hint", "")
        scene.setdefault("voice_role", "narrator")
        scene.setdefault("voice_gender", "male")
        scene.setdefault("voice_emotion", "neutral")
        scene.setdefault("_workflow", "abstract")
        scene.setdefault("_cosyvoice_speed", 1.05)
        scene.setdefault("audio_path", "")
        scene.setdefault("image_path", "")

    plan["scenes"] = scenes
    return plan


def generate_plan(topic, language="en", scene_count=8, is_short=False, config=None):
    """Generate a production plan from a topic using LLM.

    Returns:
        dict: Complete production plan ready for produce_from_plan.py
    """
    if config is None:
        config = load_config()

    # Choose system prompt by language
    if language.startswith("zh"):
        system_prompt = _SYSTEM_PROMPT_ZH
    else:
        system_prompt = _SYSTEM_PROMPT_EN

    user_prompt = _build_user_prompt(topic, language, scene_count, is_short)
    full_prompt = f"{system_prompt}\n\n{user_prompt}"

    log("PlanGen", f"Generating plan: \"{topic}\" ({language}, {scene_count} scenes)")
    log("PlanGen", f"Calling LLM...")

    # Call LLM with higher token limit for full plan generation
    original_max = config.get("llm", {}).get("max_tokens", 4096)
    config.setdefault("llm", {})["max_tokens"] = max(8192, original_max)

    raw_response = _call_llm(full_prompt, config, task="plan_generation")
    config["llm"]["max_tokens"] = original_max  # restore

    # Parse JSON from response
    parsed = _safe_json_loads(raw_response)
    if parsed is None:
        log("PlanGen", "Failed to parse LLM response as JSON", "ERROR")
        log("PlanGen", f"Raw response (first 500 chars): {raw_response[:500]}")
        raise ValueError("LLM did not return valid JSON")

    # Wrap into full plan
    plan = _wrap_plan(parsed, topic, language, is_short)

    scene_count_actual = len(plan.get("scenes", []))
    hero_count = sum(1 for s in plan["scenes"] if s.get("hero_scene"))
    log("PlanGen", f"Plan generated: {scene_count_actual} scenes, {hero_count} hero scenes", "OK")

    return plan


def main():
    parser = argparse.ArgumentParser(
        description="Generate a video production plan from a topic using LLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python generate_plan.py "How radar works"
  python generate_plan.py "量子计算的未来" --language zh-cn --scenes 12
  python generate_plan.py "AI chips" --short --produce
  python generate_plan.py "黑洞物理" --language zh-cn --produce"""
    )
    parser.add_argument("topic", help="Video topic (any language)")
    parser.add_argument("--language", default="en",
                        choices=["en", "zh-cn", "zh-tw"],
                        help="Output language (default: en)")
    parser.add_argument("--scenes", type=int, default=0,
                        help="Number of scenes (default: 8 long / 6 short)")
    parser.add_argument("--short", action="store_true",
                        help="Generate vertical short video (9:16)")
    parser.add_argument("--produce", action="store_true",
                        help="Start production immediately after plan generation")
    args = parser.parse_args()

    # Default scene count
    if args.scenes <= 0:
        args.scenes = 6 if args.short else 8

    config = load_config()

    # Check LLM availability
    llm_cfg = config.get("llm", {})
    base_url = os.getenv("OPENAI_BASE_URL", llm_cfg.get("base_url", ""))
    api_key = os.getenv("OPENAI_API_KEY", llm_cfg.get("api_key", ""))

    if not base_url:
        print("\nERROR: No LLM configured.")
        print("Run 'python setup.py' first, or set OPENAI_BASE_URL in .env")
        sys.exit(1)

    if "localhost" not in base_url and "127.0.0.1" not in base_url and not api_key:
        print(f"\nWARNING: Using cloud LLM ({base_url}) but no API key found.")
        print("Set OPENAI_API_KEY in .env or run 'python setup.py'\n")

    # Generate plan
    try:
        plan = generate_plan(
            topic=args.topic,
            language=args.language,
            scene_count=args.scenes,
            is_short=args.short,
            config=config,
        )
    except Exception as e:
        log("PlanGen", f"Plan generation failed: {e}", "ERROR")
        sys.exit(1)

    # Save plan
    output_root = Path(config["paths"]["output_root"])
    project_dir = output_root / plan["project_id"]
    for sub in ("scenes", "video", "final"):
        (project_dir / sub).mkdir(parents=True, exist_ok=True)

    plan_path = project_dir / "production_plan.json"
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2, ensure_ascii=False)

    log("PlanGen", f"Plan saved: {plan_path}", "OK")

    # Print summary
    print(f"\n{'='*55}")
    print(f"  Topic:    {plan['topic']}")
    print(f"  Language: {plan['language']}")
    print(f"  Scenes:   {len(plan['scenes'])}")
    print(f"  Type:     {'Short (9:16)' if args.short else 'Long (16:9)'}")
    print(f"  Plan:     {plan_path}")
    print(f"{'='*55}")

    # Show first scene as preview
    if plan["scenes"]:
        s1 = plan["scenes"][0]
        print(f"\n  Scene 1 preview:")
        print(f"  VO: {s1.get('vo', '')[:100]}...")
        print(f"  Image: {s1.get('flux_prompt', '')[:80]}...")
    print()

    if args.produce:
        log("PlanGen", "Starting production...")
        from produce_from_plan import main as produce_main
        sys.argv = [sys.argv[0], str(plan_path), "--skip-audio-eval"]
        produce_main()
    else:
        print("  To start production:")
        print(f"  python produce_from_plan.py \"{plan_path}\"\n")


if __name__ == "__main__":
    main()
