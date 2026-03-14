"""Unified generation entrypoint for AI Video Factory International."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path

from modules.llm_brain import _call_llm, _safe_json_loads
from modules.utils import load_config, log


FACTORY_ROOT = Path(__file__).resolve().parent
DEFAULT_LANGUAGE = "en"

SCENE_SYSTEM_PROMPT = """You are a video storyboard director.
Return strict JSON with these top-level keys:
- safe_topic: short snake_case slug in English
- title: polished video title
- script: the final narration script
- bgm_prompt: short English background music prompt
- scenes: array of scene objects

Each scene object must include:
- scene_id: integer starting from 1
- vo: narration text for the scene
- flux_prompt: English photorealistic 16:9 prompt in the format "photorealistic 16:9, subject, composition, lighting, lens"
- duration_hint: estimated seconds
- hero_scene: boolean
- zoom_direction: one of in/out/left/right/up/down

Rules:
- Match visuals to narration exactly
- One core image idea per scene
- No faces, no readable text, no watermarks
- Alternate zoom_direction when possible
- Return 6 to 12 scenes unless the script is extremely short
"""

SCRIPT_WRITER_PROMPT = """Write a clean, engaging explainer video narration script.
Requirements:
- Language: {language}
- Topic: {topic}
- Length: about {target_minutes} minutes of spoken narration
- No markdown
- No stage directions
- Use short paragraphs
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a production plan from a topic or script.")
    parser.add_argument("topic", nargs="?", help="One-line topic prompt.")
    parser.add_argument("--script", help="Path to an existing narration script.")
    parser.add_argument("--language", default=DEFAULT_LANGUAGE, help="Language code.")
    parser.add_argument("--plan-only", action="store_true", help="Generate the plan but do not start production.")
    parser.add_argument("--scene-count", type=int, default=8, help="Preferred scene count.")
    parser.add_argument("--target-minutes", type=int, default=3, help="Target narration length for topic mode.")
    parser.add_argument("--output-root", help="Override config paths.output_root.")
    parser.add_argument("--yes", action="store_true", help="Pass --yes to produce.py.")
    return parser.parse_args()


def safe_topic_slug(raw: str) -> str:
    text = raw.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "video_topic"


def atomic_write_json(path: Path, payload: dict) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def generate_script_from_topic(topic: str, config: dict, language: str, target_minutes: int) -> str:
    prompt = SCRIPT_WRITER_PROMPT.format(language=language, topic=topic, target_minutes=target_minutes)
    return _call_llm(prompt, config, task="script").strip()


def generate_scene_payload(script: str, topic: str, config: dict, language: str, scene_count: int) -> dict:
    prompt = (
        f"{SCENE_SYSTEM_PROMPT}\n\n"
        f"Preferred language: {language}\n"
        f"Preferred scene count: {scene_count}\n"
        f"Topic: {topic}\n\n"
        f"Script:\n{script}\n"
    )
    raw = _call_llm(prompt, config, task="storyboard")
    data = _safe_json_loads(raw)
    if not isinstance(data, dict) or not isinstance(data.get("scenes"), list):
        raise RuntimeError("LLM did not return a valid storyboard JSON payload.")
    return data


def build_plan(payload: dict, language: str, project_id: str) -> dict:
    scenes = []
    for idx, scene in enumerate(payload["scenes"], start=1):
        scenes.append(
            {
                "scene_id": idx,
                "vo": scene.get("vo", "").strip(),
                "flux_prompt": scene.get("flux_prompt", "").strip(),
                "duration_hint": max(3, int(scene.get("duration_hint", 8))),
                "hero_scene": bool(scene.get("hero_scene", False)),
                "zoom_direction": scene.get("zoom_direction", "in"),
                "voice_role": "narrator",
                "voice_gender": "male",
                "voice_emotion": "neutral",
                "_workflow": "abstract",
            }
        )

    title = payload.get("title") or payload.get("safe_topic") or project_id
    return {
        "project_id": project_id,
        "workflow": "abstract",
        "stage": "A",
        "topic": title,
        "language": language,
        "_image_backend": "comfyui",
        "_is_short": False,
        "_ori_dims": {"flux_w": 1280, "flux_h": 720},
        "_bgm_prompt": payload.get("bgm_prompt", "ambient cinematic underscore"),
        "visual_style": {
            "scene_count": len(scenes),
            "target_duration": sum(scene["duration_hint"] for scene in scenes),
        },
        "scenes": scenes,
    }


def main() -> None:
    args = parse_args()
    if not args.topic and not args.script:
        raise SystemExit("Provide either a topic or --script.")

    config = load_config()
    output_root = Path(args.output_root or config["paths"]["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)

    if args.script:
        script_text = Path(args.script).read_text(encoding="utf-8").strip()
        topic = args.topic or Path(args.script).stem.replace("_", " ")
    else:
        topic = args.topic.strip()
        script_text = generate_script_from_topic(topic, config, args.language, args.target_minutes)

    payload = generate_scene_payload(script_text, topic, config, args.language, args.scene_count)
    slug = safe_topic_slug(payload.get("safe_topic") or topic)
    project_id = f"{datetime.now():%Y%m%d}_{slug}"
    project_dir = output_root / project_id
    for subdir in ("scenes", "video", "final"):
        (project_dir / subdir).mkdir(parents=True, exist_ok=True)

    plan = build_plan(payload, args.language, project_id)
    plan_path = project_dir / "production_plan.json"
    script_path = project_dir / "script.txt"
    atomic_write_json(plan_path, plan)
    script_path.write_text(script_text + "\n", encoding="utf-8")
    log("Generate", f"Plan saved to {plan_path}", "OK")

    if args.plan_only:
        return

    cmd = ["python", "produce.py", str(plan_path)]
    if args.yes:
        cmd.append("--yes")
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    subprocess.run(cmd, cwd=str(FACTORY_ROOT), check=True, env=env)


if __name__ == "__main__":
    main()
