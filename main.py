# -*- coding: utf-8 -*-
"""
Production pipeline for AI Video Factory.
Reads a production_plan.json and executes: TTS -> Images -> img2vid -> BGM -> Assembly
"""

import sys, os, json, time, asyncio, shutil
from pathlib import Path

FACTORY_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(FACTORY_ROOT))

from modules.utils import load_config, log, gpu_cleanup, get_audio_duration
from modules.tts_engine import synthesize_scene_audio, adjust_audio_speed, ensure_cosyvoice_ready, shutdown_cosyvoice
from modules.comfyui_bridge import generate_image, generate_multi_images, generate_video_clip
from modules.video_assembler import assemble_stage_a, generate_srt, dump_script_text


# Keys that contain non-serializable objects (e.g. PIL Images) and must be
# stripped before writing the plan to disk.
_NON_SERIALIZABLE_KEYS = {"_ref_cache"}


def save_plan(plan, project_dir):
    """Save the production plan to JSON, filtering out non-serializable fields."""
    path = project_dir / "production_plan.json"
    clean = {k: v for k, v in plan.items() if k not in _NON_SERIALIZABLE_KEYS}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2, ensure_ascii=False)
    return path


def load_plan(project_dir):
    """Load the production plan from JSON. Returns None if not found."""
    path = project_dir / "production_plan.json"
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


async def run_production(plan, project_dir, config, language="en",
                         phase=None, cosyvoice_externally_managed=False):
    """Main production pipeline.

    Args:
        plan: The production plan dict (loaded from production_plan.json).
        project_dir: Path to the project directory.
        config: Factory configuration dict.
        language: Language code ("en", "zh-tw", "zh-cn", etc.).
        phase: Execution phase filter. Controls which stages to run:
            - None:     Full pipeline (all stages, backward compatible)
            - "tts":    TTS synthesis + optional audio speed calibration + duration measurement
            - "images": Image generation via ComfyUI (local)
            - "i2v":    img2vid via ComfyUI / HunyuanVideo (local)
            - "post":   BGM generation + final video assembly
        cosyvoice_externally_managed: If True, skip CosyVoice start/stop
            (managed by an external orchestrator).

    Returns:
        Path to the final assembled video, or None.
    """
    scenes = plan.get("scenes", [])
    scenes_dir = project_dir / "scenes"
    stage = config.get("stage", "A")
    brand_color = plan.get("_brand_color")

    # Orientation override (for vertical/horizontal layout)
    ori_dims = plan.get("_ori_dims", {})
    flux_w = ori_dims.get("flux_w")
    flux_h = ori_dims.get("flux_h")

    # Visual anchor image for IPAdapter style reference.
    # Abstract workflows (WF2) use pure Flux generation without IPAdapter.
    wf_name = plan.get("workflow", "")
    if "abstract" in wf_name:
        anchor_image = None
    else:
        anchor_image = plan.get("_anchor_image")
        if anchor_image and not os.path.exists(anchor_image):
            anchor_image = None

    # ═══ Phase flags ═══
    _do_tts = (phase is None or phase == "tts")
    _do_images = (phase is None or phase == "images")
    _do_i2v = (phase is None or phase == "i2v")
    _do_post = (phase is None or phase == "post")

    # ═══════════════════════════════════════════════════════════════════
    # TTS Phase — synthesize audio for each scene
    # ═══════════════════════════════════════════════════════════════════

    # Start CosyVoice on demand (if scenes need it and not externally managed)
    _cosyvoice_needed = any(
        s.get("_workflow") == "abstract" and not (s.get("audio_path") and os.path.exists(s["audio_path"]))
        for s in scenes
    )
    if _do_tts and _cosyvoice_needed and not cosyvoice_externally_managed:
        if not ensure_cosyvoice_ready():
            log("Main", "CosyVoice not ready; TTS may fall back or be skipped", "WARN")

    if _do_tts:
        log("Main", f"Audio synthesis ({len(scenes)} scenes)...")
        for scene in scenes:
            if scene.get("audio_path") and os.path.exists(scene["audio_path"]):
                continue
            audio_path = str(scenes_dir / f"scene_{scene['scene_id']:02d}_audio.wav")
            result = await synthesize_scene_audio(scene, audio_path, language)
            if result:
                scene["audio_path"] = result
            save_plan(plan, project_dir)

    # Shut down CosyVoice after TTS to free VRAM for ComfyUI
    if _do_tts and _cosyvoice_needed and not cosyvoice_externally_managed:
        shutdown_cosyvoice()

    if _do_tts:
        # ── Audio pacing calibration ──
        # Evaluate a sample audio clip and apply global tempo adjustment.
        # Default: skip evaluation, factor = 1.0 (no change).
        if not plan.get("_audio_speed_applied"):
            speed_factor = plan.get("_audio_speed_factor", 1.0)

            # Optional: enable Gemini-based pacing evaluation by removing the
            # default above and uncommenting the block below.
            # ---------------------------------------------------------------
            # if speed_factor is None:
            #     sample = next((s["audio_path"] for s in scenes
            #                    if s.get("audio_path") and os.path.exists(s["audio_path"])), None)
            #     if sample:
            #         from modules.gemini_brain import evaluate_audio_pacing
            #         speed_factor = evaluate_audio_pacing(sample, language)
            #         plan["_audio_speed_factor"] = speed_factor
            #         save_plan(plan, project_dir)
            # ---------------------------------------------------------------

            if speed_factor and abs(speed_factor - 1.0) >= 0.02:
                log("Main", f"Adjusting audio speed: x{speed_factor:.2f}...")
                for scene in scenes:
                    ap = scene.get("audio_path", "")
                    if ap and os.path.exists(ap):
                        adjust_audio_speed(ap, speed_factor, config)
            plan["_audio_speed_applied"] = True
            save_plan(plan, project_dir)

        # Measure actual audio duration for each scene
        log("Main", "Measuring audio durations...")
        for scene in scenes:
            ap = scene.get("audio_path", "")
            if ap and os.path.exists(ap):
                dur = get_audio_duration(ap, config)
                if dur > 0:
                    scene["audio_duration"] = round(dur, 2)
        save_plan(plan, project_dir)

    if phase == "tts":
        return None

    # ═══════════════════════════════════════════════════════════════════
    # Image Phase — generate images via ComfyUI (local only)
    # ═══════════════════════════════════════════════════════════════════
    if _do_images:
        log("Main", f"Image generation ({len(scenes)} scenes)..."
             + (" [anchor style ref]" if anchor_image else ""))
        for scene in scenes:
            sid = scene.get("scene_id", 0)

            # Lightweight system checkpoint every 10 scenes
            if sid > 0 and sid % 10 == 0:
                from modules.system_monitor import scene_checkpoint as _sc_img
                _ck_img = _sc_img(sid, config)
                if _ck_img["force_gc"]:
                    gpu_cleanup()

            # needs_footage: placeholder image (black frame), skip ComfyUI
            if scene.get("needs_footage"):
                placeholder_path = str(scenes_dir / f"scene_{sid:02d}_image.png")
                if not os.path.exists(placeholder_path):
                    from modules.utils import generate_placeholder_image
                    desc = scene.get("footage_description", scene.get("vo", "Footage placeholder"))
                    fw = flux_w or config.get("flux", {}).get("width", 1280)
                    fh = flux_h or config.get("flux", {}).get("height", 720)
                    generate_placeholder_image(desc, placeholder_path, fw, fh)
                scene["image_path"] = placeholder_path
                save_plan(plan, project_dir)
                continue

            has_sub = scene.get("sub_prompts") and len(scene["sub_prompts"]) > 1
            if has_sub:
                # Multi-image scene (sub_prompts)
                existing = scene.get("image_paths", [])
                if existing and all(os.path.exists(p) for p in existing):
                    continue
                paths = generate_multi_images(scene, str(scenes_dir),
                                              brand_color=brand_color, flux_w=flux_w, flux_h=flux_h,
                                              anchor_image=anchor_image)
                if paths:
                    scene["image_paths"] = paths
                    scene["image_path"] = paths[0]
            else:
                # Single image scene
                if scene.get("image_path") and os.path.exists(scene["image_path"]):
                    continue
                image_path = str(scenes_dir / f"scene_{sid:02d}_image.png")
                ref_image = scene.get("ref_image")
                result = generate_image(scene["flux_prompt"], image_path,
                                        reference_image=ref_image, brand_color=brand_color,
                                        flux_w=flux_w, flux_h=flux_h,
                                        anchor_image=anchor_image)
                if result:
                    scene["image_path"] = result
            save_plan(plan, project_dir)

        # ── Post-generation image completeness check + auto-retry ──
        missing_count = 0
        for scene in scenes:
            sid = scene.get("scene_id", 0)
            has_sub = scene.get("sub_prompts") and len(scene["sub_prompts"]) > 1
            if has_sub:
                expected_paths = scene.get("image_paths", [])
                missing = [p for p in expected_paths if not os.path.exists(p)]
                if not expected_paths:
                    # No image_paths recorded; infer from sub_prompts count
                    for idx in range(len(scene["sub_prompts"])):
                        suffix = chr(ord('a') + idx)
                        p = str(scenes_dir / f"scene_{sid:02d}_{suffix}_image.png")
                        if not os.path.exists(p):
                            missing.append(p)
                if missing:
                    missing_count += len(missing)
            else:
                ip = scene.get("image_path", "")
                if not ip or not os.path.exists(ip):
                    missing_count += 1

        if missing_count > 0:
            log("Main", f"Image audit found {missing_count} missing, retrying...", "WARN")
            # Retry missing images using ComfyUI
            for scene in scenes:
                sid = scene.get("scene_id", 0)
                has_sub = scene.get("sub_prompts") and len(scene["sub_prompts"]) > 1
                if has_sub:
                    for idx, sp in enumerate(scene.get("sub_prompts", [])):
                        suffix = chr(ord('a') + idx)
                        dest = str(scenes_dir / f"scene_{sid:02d}_{suffix}_image.png")
                        if not os.path.exists(dest):
                            result = generate_image(sp, dest,
                                                    brand_color=brand_color,
                                                    flux_w=flux_w, flux_h=flux_h,
                                                    anchor_image=anchor_image)
                            if result:
                                log("Main", f"Recovered: scene_{sid:02d}_{suffix}", "OK")
                    # Rebuild image_paths
                    all_paths = []
                    for idx in range(len(scene.get("sub_prompts", []))):
                        suffix = chr(ord('a') + idx)
                        p = str(scenes_dir / f"scene_{sid:02d}_{suffix}_image.png")
                        if os.path.exists(p):
                            all_paths.append(p)
                    scene["image_paths"] = all_paths
                    scene["image_path"] = all_paths[0] if all_paths else ""
                else:
                    ip = scene.get("image_path", "")
                    if not ip or not os.path.exists(ip):
                        dest = str(scenes_dir / f"scene_{sid:02d}_image.png")
                        prompt = scene.get("flux_prompt", "")
                        result = generate_image(prompt, dest,
                                                brand_color=brand_color,
                                                flux_w=flux_w, flux_h=flux_h,
                                                anchor_image=anchor_image)
                        if result:
                            scene["image_path"] = result
                            log("Main", f"Recovered: scene_{sid:02d}", "OK")
                save_plan(plan, project_dir)
            log("Main", "Image recovery complete", "OK")
        else:
            log("Main", "Image audit passed: all present", "OK")

    if phase == "images":
        return None

    # ═══════════════════════════════════════════════════════════════════
    # img2vid Phase — image-to-video via ComfyUI / HunyuanVideo (local)
    # ═══════════════════════════════════════════════════════════════════
    if _do_i2v:
        i2v_config = config.get("img2vid", {})
        if i2v_config.get("enabled", False) and not plan.get("_skip_img2vid"):
            i2v_backend = i2v_config.get("backend", "svd")
            log("Main", f"[img2vid] Image-to-video ({i2v_backend}) ({len(scenes)} scenes)...")
            from modules.comfyui_bridge import reset_restart_count
            reset_restart_count()

            # HunyuanVideo shares GPU 0 with Flux; flush Flux models first
            if i2v_backend == "hunyuan":
                from modules.comfyui_bridge import _flush_vram
                log("Main", "Flushing Flux models to free VRAM for HunyuanVideo...")
                _flush_vram(config)
                time.sleep(3)
                _flush_vram(config)  # Double flush to ensure full unload
                time.sleep(5)
                log("Main", "VRAM flush complete, waiting for async release...")

            videos_dir = project_dir / "scenes" / "videos"
            videos_dir.mkdir(exist_ok=True, parents=True)

            # hero_scene filtering: only generate i2v for hero-marked scenes,
            # remaining scenes fall back to Ken Burns pan/zoom
            has_hero_filter = any("hero_scene" in s for s in scenes)
            if has_hero_filter:
                hero_count = sum(1 for s in scenes if s.get("hero_scene"))
                log("Main", f"hero_scene filter (motion_hint driven): "
                    f"{hero_count}/{len(scenes)} scenes get i2v, rest use Ken Burns")

            i2v_ok = 0; i2v_fail = 0; i2v_skip = 0
            for scene in scenes:
                sid = scene.get("scene_id", 0)

                # System resource checkpoint
                from modules.system_monitor import scene_checkpoint as _sc
                _ck = _sc(sid, config)
                if not _ck["ok"]:
                    log("Main", f"[img2vid] Insufficient resources at scene#{sid}, aborting", "WARN")
                    break
                if _ck["force_gc"]:
                    gpu_cleanup()
                if _ck["pause_sec"] > 0:
                    log("Main", f"[img2vid] Thermal throttle, pausing {_ck['pause_sec']}s...")
                    time.sleep(_ck["pause_sec"])
                if _ck["skip_img2vid"]:
                    i2v_skip += 1
                    log("Main", f"[img2vid] scene#{sid} VRAM low, falling back to Ken Burns", "WARN")
                    continue

                # Skip placeholder scenes (needs_footage)
                if scene.get("needs_footage"):
                    i2v_skip += 1
                    continue

                # Skip non-hero scenes (fall back to Ken Burns)
                if has_hero_filter and not scene.get("hero_scene", False):
                    i2v_skip += 1
                    continue

                # Skip inner_thought scenes (static frame + reverb is more evocative)
                if scene.get("vo_type") == "inner_thought":
                    i2v_skip += 1
                    continue

                img_paths = scene.get("image_paths", [])
                if not img_paths:
                    single = scene.get("image_path", "")
                    img_paths = [single] if single else []
                img_paths = [p for p in img_paths if p and os.path.exists(p)]
                if not img_paths:
                    continue

                video_clips = []
                for idx, img_p in enumerate(img_paths):
                    # For long-form hero scenes, only i2v the first sub-image;
                    # remaining sub-images fall back to Ken Burns.
                    # Shorts are unaffected (single image per scene).
                    if idx > 0 and not plan.get("_is_short"):
                        break
                    suffix = chr(ord('a') + idx) if len(img_paths) > 1 else ""
                    vid_dest = str(videos_dir / f"scene_{sid:02d}_{suffix}_clip.mp4") if suffix \
                        else str(videos_dir / f"scene_{sid:02d}_clip.mp4")
                    # Default orientation: vertical for drama workflow, horizontal otherwise
                    default_ori = "vertical" if "drama" in plan.get("workflow", "") else "horizontal"
                    result = generate_video_clip(img_p, vid_dest, config,
                                                orientation=plan.get("_orientation", default_ori),
                                                motion_hint=scene.get("motion_hint"))
                    if result:
                        video_clips.append(result)
                        i2v_ok += 1
                    else:
                        i2v_fail += 1

                if video_clips:
                    scene["video_clips"] = video_clips
                save_plan(plan, project_dir)

            skip_msg = f", {i2v_skip} skipped (Ken Burns)" if i2v_skip else ""
            log("Main", f"img2vid done: {i2v_ok} ok, {i2v_fail} failed{skip_msg}"
                + (", failed scenes will fall back to Ken Burns" if i2v_fail else ""),
                "OK" if i2v_fail == 0 else "WARN")
            from modules.comfyui_bridge import reset_restart_count
            reset_restart_count()
        else:
            log("Main", "img2vid disabled, using Ken Burns pan/zoom", "INFO")

    if phase == "i2v":
        return None

    # ═══════════════════════════════════════════════════════════════════
    # Post Phase — BGM generation + final video assembly
    # ═══════════════════════════════════════════════════════════════════

    # ── BGM generation (based on actual VO duration) ──
    bgm_prompt = plan.get("_bgm_prompt")
    if bgm_prompt and not plan.get("_bgm_path"):
        actual_dur = sum(float(s.get("audio_duration", s.get("duration_hint", 20)))
                         for s in scenes)
        try:
            from modules.bgm_engine import generate_bgm_track
            bgm_path = generate_bgm_track(bgm_prompt, actual_dur, project_dir, config)
            if bgm_path:
                plan["_bgm_path"] = bgm_path
                save_plan(plan, project_dir)
        except Exception as e:
            log("Main", f"BGM generation failed (non-fatal): {e}", "WARN")

    # ── Pre-assembly completeness gate: reject if below 80% threshold ──
    total = len(scenes)
    has_audio = sum(1 for s in scenes if s.get("audio_path") and os.path.exists(s.get("audio_path", "")))
    has_image = sum(1 for s in scenes if (
        (s.get("image_path") and os.path.exists(s.get("image_path", ""))) or
        (s.get("image_paths") and any(os.path.exists(p) for p in s["image_paths"]))
    ))
    min_ratio = 0.8  # At least 80% of scenes must have assets to proceed
    audio_ratio = has_audio / total if total else 0
    image_ratio = has_image / total if total else 0

    if image_ratio < min_ratio:
        log("Main", f"Assembly aborted: images only {has_image}/{total} ({image_ratio:.0%}), "
            f"below {min_ratio:.0%} threshold. Fix image generation then resume.", "ERROR")
        save_plan(plan, project_dir)
        gpu_cleanup()
        return None
    if audio_ratio < min_ratio:
        log("Main", f"Assembly aborted: audio only {has_audio}/{total} ({audio_ratio:.0%}), "
            f"below {min_ratio:.0%} threshold. Fix audio generation then resume.", "ERROR")
        save_plan(plan, project_dir)
        gpu_cleanup()
        return None

    log("Main", f"Completeness check passed: audio {has_audio}/{total}, images {has_image}/{total}")
    log("Main", "Assembling final video...")
    final = assemble_stage_a(plan, project_dir)
    if final:
        plan["final_video"] = final
        save_plan(plan, project_dir)
        log("Main", f"Final output: {final}", "OK")
    else:
        log("Main", "Assembly failed", "ERROR")
    gpu_cleanup()
    return final
