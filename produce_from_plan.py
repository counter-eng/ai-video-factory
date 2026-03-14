# -*- coding: utf-8 -*-
"""
produce_from_plan.py - Start production from a Claude-generated production_plan.json

Usage:
    python produce_from_plan.py <plan_json_path>
    python produce_from_plan.py <plan_json_path> --skip-audio-eval  # skip Gemini audio speed eval

Reads a complete production_plan.json from Claude interactive session,
skips all Gemini creative steps, enters production pipeline directly:
  TTS -> audio pacing(optional) -> measure duration -> ComfyUI image gen -> img2vid -> BGM -> video assembly
"""

import sys
import os
import json
import asyncio
import shutil
from pathlib import Path

# Encoding rule
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

# Ensure NEW factory modules are importable
FACTORY_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(FACTORY_ROOT))

from modules.utils import load_config, log, gpu_cleanup


def validate_plan(plan):
    """Validate plan structure completeness, returns (ok, errors)"""
    errors = []

    # Top-level field check
    required_top = ["project_id", "workflow", "scenes"]
    for key in required_top:
        if key not in plan:
            errors.append(f"Missing top-level field: {key}")

    scenes = plan.get("scenes", [])
    if not scenes:
        errors.append("scenes is empty")
        return False, errors

    # Scene field check
    required_scene = ["scene_id", "vo", "flux_prompt"]
    for i, scene in enumerate(scenes):
        for key in required_scene:
            if not scene.get(key):
                errors.append(f"scene[{i}] Missing field: {key}")

        # duration_hint check
        if scene.get("duration_hint", 0) <= 0:
            errors.append(f"scene[{i}] duration_hint invalid: {scene.get('duration_hint')}")

    # hero_scene count check (Shorts: all scenes are hero, skip this check)
    if not plan.get("_is_short"):
        hero_count = sum(1 for s in scenes if s.get("hero_scene"))
        max_hero = int(len(scenes) * 0.35)  # relaxed to 35% tolerance
        if hero_count > max_hero:
            errors.append(f"hero_scene too many: {hero_count}/{len(scenes)} (upper limit {max_hero})")

    return len(errors) == 0, errors


def prepare_project(plan, config):
    """Create project directory, copy plan to project directory"""
    project_id = plan["project_id"]
    output_root = Path(config["paths"]["output_root"])
    project_dir = output_root / project_id

    for sub in ("scenes", "video", "final"):
        (project_dir / sub).mkdir(parents=True, exist_ok=True)

    return project_dir


def ensure_plan_defaults(plan):
    """Fill in missing default values in plan to ensure run_production() compatibility"""
    # Top-level defaults
    plan.setdefault("stage", "A")
    plan.setdefault("language", "en")
    plan.setdefault("_image_backend", "comfyui")
    plan.setdefault("_ori_dims", {"flux_w": 1280, "flux_h": 720})
    plan.setdefault("_audio_speed_factor", None)
    plan.setdefault("_audio_speed_applied", False)
    plan.setdefault("_is_short", False)

    # Scene defaults
    for scene in plan.get("scenes", []):
        scene.setdefault("voice_role", "narrator")
        scene.setdefault("voice_gender", "male")
        scene.setdefault("voice_archetype", "")
        scene.setdefault("voice_emotion", "neutral")
        scene.setdefault("audio_duration", 0)
        scene.setdefault("hook_score", 5.0)
        scene.setdefault("hero_scene", False)
        scene.setdefault("motion_hint", "")
        scene.setdefault("_workflow", "abstract")
        scene.setdefault("_cosyvoice_speed", 1.05)
        scene.setdefault("audio_path", "")
        scene.setdefault("image_path", "")
        scene.setdefault("ref_image", None)
        # Audio-guided visuals new fields (backward compatible, falls back to single image equal split)
        scene.setdefault("vo_sentences", [])
        scene.setdefault("sub_prompts", [])
        scene.setdefault("sentence_char_ratios", [])

    return plan


def main():
    if len(sys.argv) < 2:
        print("Usage: python produce_from_plan.py <plan_json_path> [--skip-audio-eval]")
        print("Example: python produce_from_plan.py output/claude_20260302_topic/production_plan.json")
        sys.exit(1)

    plan_path = Path(sys.argv[1])
    skip_audio_eval = "--skip-audio-eval" in sys.argv

    if not plan_path.exists():
        print(f"Error: plan file not found: {plan_path}")
        sys.exit(1)

    # Loading plan
    log("Producer", f"Loading plan: {plan_path}")
    with open(plan_path, "r", encoding="utf-8") as f:
        plan = json.load(f)

    # Validation
    ok, errors = validate_plan(plan)
    if not ok:
        log("Producer", "plan validation failed:", "ERROR")
        for err in errors:
            log("Producer", f"  - {err}", "ERROR")
        sys.exit(1)
    log("Producer", f"plan validation passed: {plan['project_id']}, {len(plan['scenes'])} scenes", "OK")

    # Fill in defaults
    plan = ensure_plan_defaults(plan)

    # If user requested skipping audio speed eval, set flag
    if skip_audio_eval:
        plan["_audio_speed_factor"] = 1.0
        plan["_audio_speed_applied"] = True
        log("Producer", "Audio speed evaluation skipped (--skip-audio-eval)")

    # Loading config
    config = load_config()

    # Create project directory
    project_dir = prepare_project(plan, config)
    log("Producer", f"Project directory: {project_dir}")

    # Save plan to project directory (run_production will keep updating this file)
    from main import save_plan
    save_plan(plan, project_dir)

    # If original plan is not in project directory, back up a copy
    plan_in_project = project_dir / "production_plan.json"
    if plan_path.resolve() != plan_in_project.resolve():
        log("Producer", f"plan copied to project directory")

    # Starting production
    log("Producer", "=" * 60)
    log("Producer", f"Starting production: {plan['project_id']}")
    log("Producer", f"Topic: {plan.get('topic', 'N/A')}")
    log("Producer", f"Scene count: {len(plan['scenes'])}")
    log("Producer", f"hero scenes: {sum(1 for s in plan['scenes'] if s.get('hero_scene'))}")
    log("Producer", f"Image backend: {plan.get('_image_backend', 'comfyui')}")
    log("Producer", "=" * 60)

    # Call production pipeline
    from main import run_production
    language = plan.get("language", "en")
    result = asyncio.run(run_production(plan, project_dir, config, language))

    if result:
        log("Producer", "=" * 60)
        log("Producer", f"Production complete! Final video: {result}", "OK")
        log("Producer", "=" * 60)
    else:
        log("Producer", "Production failed, check logs", "ERROR")
        sys.exit(1)


if __name__ == "__main__":
    main()
