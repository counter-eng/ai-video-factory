"""Unified production entrypoint for AI Video Factory International."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
from pathlib import Path

from main import run_production
from modules.cloud_bgm import generate_bgm
from modules.cloud_image_gen import generate_image as generate_cloud_image
from modules.cloud_tts import generate_speech
from modules.cloud_video_gen import generate_video as generate_cloud_video
from modules.comfyui_bridge import generate_image as generate_local_image
from modules.comfyui_bridge import generate_multi_images, generate_video_clip
from modules.tts_engine import synthesize_scene_audio
from modules.utils import get_audio_duration, load_config, log


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Produce a video from a production plan.")
    parser.add_argument("plan_path", help="Path to production_plan.json")
    parser.add_argument("--estimate-only", action="store_true", help="Only print cost estimate.")
    parser.add_argument("--yes", action="store_true", help="Skip interactive confirmation.")
    return parser.parse_args()


def atomic_write_json(path: Path, payload: dict) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def load_plan(plan_path: Path) -> dict:
    with plan_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def ensure_plan_defaults(plan: dict) -> dict:
    plan.setdefault("stage", "A")
    plan.setdefault("language", "en")
    plan.setdefault("_is_short", False)
    plan.setdefault("_ori_dims", {"flux_w": 1280, "flux_h": 720})
    plan.setdefault("_bgm_prompt", "ambient cinematic underscore")
    for scene in plan.get("scenes", []):
        scene.setdefault("voice_role", "narrator")
        scene.setdefault("voice_gender", "male")
        scene.setdefault("voice_emotion", "neutral")
        scene.setdefault("audio_duration", 0)
        scene.setdefault("hero_scene", False)
        scene.setdefault("motion_hint", "")
        scene.setdefault("_workflow", "abstract")
        scene.setdefault("audio_path", "")
        scene.setdefault("image_path", "")
        scene.setdefault("image_paths", [])
        scene.setdefault("video_clips", [])
    return plan


def estimate_cost(plan: dict, config: dict) -> list[str]:
    scenes = plan.get("scenes", [])
    hero_scenes = sum(1 for scene in scenes if scene.get("hero_scene"))
    image_cfg = config.get("image", {})
    video_cfg = config.get("video", {})
    tts_cfg = config.get("tts", {})
    bgm_cfg = config.get("bgm", {})

    image_provider = image_cfg.get("cloud_provider") or image_cfg.get("backend", "comfyui")
    video_provider = video_cfg.get("cloud_video_provider") or video_cfg.get("img2vid_backend", "ken_burns")
    tts_engine = tts_cfg.get("engine", "edge-tts")
    bgm_engine = bgm_cfg.get("engine", "builtin")

    image_rate = {
        "openai": 0.01,
        "together": 0.0,
        "fireworks": 0.01,
        "gemini": 0.0,
        "replicate": 0.003,
        "custom": 0.0,
        "comfyui": 0.0,
    }.get(str(image_provider).lower(), 0.0)
    video_rate = {
        "fal": 0.25,
        "replicate": 0.35,
        "runway": 0.30,
        "ken_burns": 0.0,
        "hunyuan": 0.0,
    }.get(str(video_provider).lower(), 0.0)
    tts_cost = 0.0 if tts_engine in {"edge-tts", "cosyvoice", "builtin"} else 0.02
    bgm_cost = 0.0 if bgm_engine in {"builtin", "ace-step", "custom"} else 0.03

    return [
        f"TTS: {tts_engine} (~${tts_cost:.2f})",
        f"Images: {len(scenes)} x {image_provider} (~${len(scenes) * image_rate:.2f})",
        f"Video: {hero_scenes} hero scenes x {video_provider} (~${hero_scenes * video_rate:.2f})",
        f"BGM: {bgm_engine} (~${bgm_cost:.2f})",
        f"Estimated total: ~${tts_cost + bgm_cost + len(scenes) * image_rate + hero_scenes * video_rate:.2f}",
    ]


def ensure_project_dir(plan: dict, config: dict) -> Path:
    output_root = Path(config["paths"]["output_root"])
    project_dir = output_root / plan["project_id"]
    for subdir in ("scenes", "video", "final"):
        (project_dir / subdir).mkdir(parents=True, exist_ok=True)
    return project_dir


def save_plan(plan: dict, project_dir: Path) -> Path:
    path = project_dir / "production_plan.json"
    atomic_write_json(path, plan)
    return path


def synthesize_audio(scene: dict, output_path: str, language: str, config: dict) -> str | None:
    engine = config.get("tts", {}).get("engine", "edge-tts")
    if engine == "cosyvoice":
        return asyncio.run(synthesize_scene_audio(scene, output_path, language))
    return generate_speech(scene["vo"], scene, output_path, config=config, engine=engine)


def generate_images(plan: dict, project_dir: Path, config: dict) -> None:
    image_cfg = config.get("image", {})
    backend = image_cfg.get("backend", "comfyui")
    scenes_dir = project_dir / "scenes"
    for scene in plan.get("scenes", []):
        if scene.get("sub_prompts"):
            if scene.get("image_paths") and all(Path(p).exists() for p in scene["image_paths"]):
                continue
            if backend == "comfyui":
                paths = generate_multi_images(scene, str(scenes_dir))
            else:
                paths = []
                for idx, prompt in enumerate(scene["sub_prompts"], start=1):
                    output_path = scenes_dir / f"scene_{scene['scene_id']:02d}_{idx:02d}.png"
                    result = generate_cloud_image(prompt, str(output_path), config=config)
                    if result:
                        paths.append(result)
            if paths:
                scene["image_paths"] = paths
                scene["image_path"] = paths[0]
            continue

        if scene.get("image_path") and Path(scene["image_path"]).exists():
            continue
        output_path = scenes_dir / f"scene_{scene['scene_id']:02d}_image.png"
        if backend == "comfyui":
            result = generate_local_image(scene["flux_prompt"], str(output_path))
        else:
            result = generate_cloud_image(scene["flux_prompt"], str(output_path), config=config)
        if result:
            scene["image_path"] = result


def generate_video_clips(plan: dict, project_dir: Path, config: dict) -> None:
    video_cfg = config.get("video", {})
    backend = video_cfg.get("img2vid_backend", "ken_burns")
    provider = video_cfg.get("cloud_video_provider", "")
    scenes_dir = project_dir / "scenes" / "videos"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    hero_filter = any("hero_scene" in scene for scene in plan.get("scenes", []))
    for scene in plan.get("scenes", []):
        if scene.get("video_clips"):
            continue
        if hero_filter and not scene.get("hero_scene"):
            continue
        source_image = scene.get("image_path")
        if not source_image or not Path(source_image).exists():
            continue
        if backend == "ken_burns":
            continue
        output_path = scenes_dir / f"scene_{scene['scene_id']:02d}_clip.mp4"
        duration = max(scene.get("audio_duration", 0), scene.get("duration_hint", 5))
        if backend == "hunyuan":
            result = generate_video_clip(source_image, str(output_path), config, motion_hint=scene.get("motion_hint"))
        else:
            target_provider = provider or backend
            result = generate_cloud_video(source_image, scene.get("motion_hint", ""), duration, str(output_path), provider=target_provider, config=config)
        if result:
            scene["video_clips"] = [result]


def generate_bgm_track(plan: dict, project_dir: Path, config: dict) -> None:
    if plan.get("_bgm_path") and Path(plan["_bgm_path"]).exists():
        return
    duration = sum(max(scene.get("audio_duration", 0), scene.get("duration_hint", 5)) for scene in plan.get("scenes", []))
    output_path = project_dir / "video" / "bgm_track.wav"
    result = generate_bgm(plan.get("_bgm_prompt", "ambient cinematic underscore"), duration, str(output_path), config=config)
    if result:
        plan["_bgm_path"] = result


def main() -> None:
    args = parse_args()
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    plan_path = Path(args.plan_path).resolve()
    config = load_config()
    plan = ensure_plan_defaults(load_plan(plan_path))

    estimate_lines = estimate_cost(plan, config)
    log("Produce", "Estimated cost summary:")
    for line in estimate_lines:
        log("Produce", f"  {line}")
    if args.estimate_only:
        return
    if not args.yes and os.isatty(0):
        answer = input("Continue? (Y/n) ").strip().lower()
        if answer not in {"", "y", "yes"}:
            raise SystemExit(0)

    project_dir = ensure_project_dir(plan, config)
    save_plan(plan, project_dir)
    if plan_path != project_dir / "production_plan.json":
        shutil.copy2(plan_path, project_dir / "production_plan.source.json")

    for scene in plan.get("scenes", []):
        if scene.get("audio_path") and Path(scene["audio_path"]).exists():
            continue
        output_path = project_dir / "scenes" / f"scene_{scene['scene_id']:02d}_audio.wav"
        result = synthesize_audio(scene, str(output_path), plan.get("language", "en"), config)
        if result:
            scene["audio_path"] = result
            scene["audio_duration"] = round(get_audio_duration(result, config), 2)
        save_plan(plan, project_dir)

    generate_images(plan, project_dir, config)
    save_plan(plan, project_dir)
    generate_video_clips(plan, project_dir, config)
    save_plan(plan, project_dir)
    generate_bgm_track(plan, project_dir, config)
    save_plan(plan, project_dir)

    final_path = asyncio.run(
        run_production(
            plan,
            project_dir,
            config,
            plan.get("language", "en"),
            phase="post",
            cosyvoice_externally_managed=False,
        )
    )
    if not final_path:
        raise SystemExit(1)
    log("Produce", f"Final video ready: {final_path}", "OK")


if __name__ == "__main__":
    main()
