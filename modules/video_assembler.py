# -*- coding: utf-8 -*-
"""modules/video_assembler.py - Ken Burns + elastic duration + FFmpeg + subtitles"""
import os, gc, random, re, subprocess, shutil, tempfile
from pathlib import Path
from modules.utils import load_config, log, get_audio_duration, get_ffmpeg, gpu_cleanup


# ── ASS subtitle generation (embedded styles, best compatibility) ──

def _ass_header(w=1920, h=1080):
    """Generate ASS subtitle header, font size auto-scales with resolution"""
    # Industry standard: subtitle height occupies 5-7% of frame
    # Landscape 58/1080=5.4%, portrait 46/1920=2.4% (portrait long videos are very rare)
    fontsize = 46 if h > w else 58
    margin_v = 80 if h > w else 50  # vertical screens need more bottom margin
    return f"""[Script Info]
Title: Factory Subtitles
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Microsoft YaHei,{fontsize},&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,2,20,20,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

def _fmt_ass_time(seconds):
    """Seconds -> ASS timestamp H:MM:SS.cc"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    cs = int((seconds % 1) * 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"

def _split_vo_for_subs(vo, num_subs):
    """Split VO text by Chinese punctuation, evenly distribute across sub-image time slots.

    Args:
        vo: Full narration text
        num_subs: Number of sub-images
    Returns:
        list[str]: Subtitle text for each sub-image
    """
    if num_subs <= 1 or not vo.strip():
        return [vo]

    # Split by CJK/English sentence-ending punctuation，preserve punctuation
    parts = re.split(r'([。！？；!?;])', vo)
    sentences = []
    for i in range(0, len(parts), 2):
        s = parts[i]
        if i + 1 < len(parts):
            s += parts[i + 1]
        s = s.strip()
        if s:
            sentences.append(s)

    if not sentences:
        return [vo] + [""] * (num_subs - 1)

    # sentence count <= sub-image count: one sentence per sub-image (pad with empty if not enough)
    if len(sentences) <= num_subs:
        result = list(sentences) + [""] * (num_subs - len(sentences))
        return result[:num_subs]

    # sentence count > sub-image count：group evenly by character count
    total_chars = sum(len(s) for s in sentences)
    target_per_sub = total_chars / num_subs

    result = []
    buf = []
    buf_chars = 0

    for s in sentences:
        buf.append(s)
        buf_chars += len(s)
        if buf_chars >= target_per_sub and len(result) < num_subs - 1:
            result.append("".join(buf))
            buf = []
            buf_chars = 0

    # remaining all go to last group
    if buf:
        result.append("".join(buf))

    while len(result) < num_subs:
        result.append("")
    return result[:num_subs]


def _split_vo_sentences(vo, max_chars=80):
    """Split VO text by Chinese/English punctuation, return independent sentence list.
    Each subtitle line max max_chars characters, auto-split by comma if too long.
    Shorts portrait suggests max_chars=45, landscape defaults to 80.
    """
    if not vo or not vo.strip():
        return []
    # Split by CJK/English sentence-ending punctuation，preserve punctuation
    # English period uses ". " (period+space) avoid splitting at decimal points/abbreviations
    # First process ". " as special marker, then split uniformly
    text = re.sub(r'\. ', '.\x00', vo)  # ". " → ".\x00"
    parts = re.split(r'([\x00。！？；!?;])', text)
    sentences = []
    for i in range(0, len(parts), 2):
        s = parts[i]
        if i + 1 < len(parts):
            s += parts[i + 1]
        s = s.replace('\x00', ' ').strip()
        if s:
            sentences.append(s)

    # If no sentence-end split (only commas), re-split by comma
    if len(sentences) <= 1 and len(vo) > 30:
        parts2 = re.split(r'([，,、])', vo)
        sentences2 = []
        for i in range(0, len(parts2), 2):
            s = parts2[i]
            if i + 1 < len(parts2):
                s += parts2[i + 1]
            s = s.strip()
            if s:
                sentences2.append(s)
        if len(sentences2) > 1:
            sentences = sentences2

    # Re-split overlong subtitle entries by comma (each <= max_chars chars)
    final = []
    for sent in (sentences if sentences else [vo.strip()]):
        if len(sent) <= max_chars:
            final.append(sent)
        else:
            # Split by comma
            sub_parts = re.split(r'([，,、])', sent)
            buf = ""
            for j in range(0, len(sub_parts), 2):
                piece = sub_parts[j]
                if j + 1 < len(sub_parts):
                    piece += sub_parts[j + 1]
                if buf and len(buf) + len(piece) > max_chars:
                    final.append(buf.strip())
                    buf = piece
                else:
                    buf += piece
            if buf.strip():
                final.append(buf.strip())

    # Tier 4: Hard truncation fallback -- force line break at char boundary for lines still over max_chars
    result = []
    for line in final:
        while len(line) > max_chars:
            result.append(line[:max_chars])
            line = line[max_chars:]
        if line.strip():
            result.append(line)
    return result


def _generate_ass(scenes, output_path, video_w=1920, video_h=1080, language="zh-tw"):
    """Generate ASS subtitle file from scene vo + audio_duration.
    All scene VOs are displayed line by line (synced to speech rhythm), no longer crammed into a single block.
    Prefer plan's vo_sentences + sentence_char_ratios for subtitle/visual sync.
    language: controls max_chars - Chinese 28 chars, English 55 chars
    """
    # CJK char width ≈ 57px, English average ≈ 31px, effective width 1880px
    max_chars = 55 if language == "en" else 28
    events = []; t = 0.0; count = 0
    for s in scenes:
        ad = float(s.get("audio_duration", 0))
        if ad <= 0:
            ad = float(s.get("duration_hint", 5.0))
        vo = (s.get("vo") or "").strip()
        if not vo:
            t += ad
            continue

        # Prefer plan-predefined vo_sentences (synced with scene transitions)
        plan_sents = s.get("vo_sentences", [])
        plan_ratios = s.get("sentence_char_ratios", [])

        if plan_sents and len(plan_sents) > 0:
            # Use plan-predefined sentences, allocate duration by char_ratios
            sents = plan_sents
            if plan_ratios and len(plan_ratios) == len(sents) and sum(plan_ratios) > 0:
                total_ratio = sum(plan_ratios)
                ratios = [r / total_ratio for r in plan_ratios]
            else:
                total_chars = sum(len(ss) for ss in sents)
                ratios = [len(ss) / total_chars if total_chars > 0 else 1 / len(sents) for ss in sents]
        else:
            # fallback: Auto sentence split (backward compatible with old plans)
            sents = _split_vo_sentences(vo, max_chars=max_chars)
            total_chars = sum(len(ss) for ss in sents)
            ratios = [len(ss) / total_chars if total_chars > 0 else 1 / len(sents) for ss in sents]

        # Re-split plan_sents by max_chars (a sentence may be too long)
        final_sents = []
        final_ratios = []
        for i, ss in enumerate(sents):
            if len(ss) <= max_chars:
                final_sents.append(ss)
                final_ratios.append(ratios[i])
            else:
                # Re-split overlong sentences by comma
                sub = _split_vo_sentences(ss, max_chars=max_chars)
                sub_total = len(ss)
                for sub_s in sub:
                    final_sents.append(sub_s)
                    final_ratios.append(ratios[i] * (len(sub_s) / sub_total) if sub_total > 0 else ratios[i] / len(sub))

        # Normalize ratios
        ratio_sum = sum(final_ratios)
        if ratio_sum > 0:
            final_ratios = [r / ratio_sum for r in final_ratios]

        st2 = t
        for j, ss in enumerate(final_sents):
            dur2 = ad * final_ratios[j] if j < len(final_ratios) else ad / len(final_sents)
            start = _fmt_ass_time(st2)
            end = _fmt_ass_time(st2 + dur2)
            clean = ss.replace("\n", "\\N")
            events.append(f"Dialogue: 0,{start},{end},Default,,0,0,0,,{clean}")
            count += 1
            st2 += dur2

        t += ad
    if count == 0:
        return None
    with open(output_path, "w", encoding="utf-8-sig") as f:
        f.write(_ass_header(video_w, video_h))
        f.write("\n".join(events) + "\n")
    log("Video", f"Subtitles generated: {count} entries (sentence-by-sentence display)", "OK")
    return output_path

def _escape_filter_path(p):
    """Escape file path for FFmpeg ass/subtitles filter (Windows-safe)
    Windows paths need: backslash->forward slash, colon->escaped colon, single quote->escaped
    """
    return p.replace('\\', '/').replace(':', '\\\\:').replace("'", "\\\\'")

def _dynamic_crop(clip, w, h, cx_func, cy_func):
    """Frame-level dynamic crop: cx/cy can vary over time"""
    import numpy as np

    def _fl(get_frame, t):
        frame = get_frame(t)
        fh, fw = frame.shape[:2]
        cx = cx_func(t) if callable(cx_func) else cx_func
        cy = cy_func(t) if callable(cy_func) else cy_func
        x1 = max(0, min(int(cx - w / 2), fw - w))
        y1 = max(0, min(int(cy - h / 2), fh - h))
        return frame[y1:y1 + h, x1:x1 + w]

    return clip.transform(_fl)


def _ken_burns(clip, w, h):
    """Ken Burns dynamic camera movement: zoom + pan combo, inspired by Kurzgesagt/Veritasium pacing.

    Dynamically adjust camera movement based on clip.duration:
    - <= 6s: Light motion (zoom 2-4%, pan 1-2.5%), prefer simple mode, anti-shake
    - 7-12s: Moderate motion (zoom 3-6%, pan 1.5-4%)
    - > 12s: Full motion (zoom 3-8%, pan 2-5%), allow compound movement
    """
    from moviepy.video.fx import Resize

    config = load_config()
    clip = clip.resized(config["video"]["base_scale"])
    wi, hi = clip.size; dur = clip.duration

    # Adjust camera movement parameters based on duration tiers
    if dur <= 6:
        # Short duration: light motion, prefer simple mode (zoom_in/zoom_out), disable compound motion
        zoom_range = (0.02, 0.04)
        pan_range = (0.01, 0.025)
        modes = [
            "zoom_in", "zoom_in", "zoom_in",   # push in (high weight)
            "zoom_out", "zoom_out", "zoom_out", # pull out (high weight)
            "pan_left", "pan_right",             # pan
        ]
    elif dur <= 12:
        # Medium duration: moderate motion
        zoom_range = (0.03, 0.06)
        pan_range = (0.015, 0.04)
        modes = [
            "zoom_in", "zoom_in",
            "zoom_out", "zoom_out",
            "pan_left", "pan_right",
            "tilt_up",
            "zoom_pan_diag",
            "drift_zoom",
        ]
    else:
        # Long duration: full motion, allow compound movement
        zoom_range = (0.03, 0.08)
        pan_range = (0.02, 0.05)
        modes = [
            "zoom_in", "zoom_in",
            "zoom_out", "zoom_out",
            "pan_left", "pan_right",
            "tilt_up",
            "zoom_pan_diag", "zoom_pan_diag",
            "drift_zoom",
        ]

    mode = random.choice(modes)
    cx_fixed = wi / 2
    cy_fixed = hi / 2

    if mode == "zoom_in":
        zoom = random.uniform(*zoom_range)
        zoomed = clip.with_effects([Resize(lambda t: 1 + zoom * (t / dur))])
        return _dynamic_crop(zoomed, w, h, cx_fixed, cy_fixed)

    elif mode == "zoom_out":
        zoom = random.uniform(*zoom_range)
        zoomed = clip.with_effects([Resize(lambda t: 1 + zoom - zoom * (t / dur))])
        return _dynamic_crop(zoomed, w, h, cx_fixed, cy_fixed)

    elif mode == "pan_left":
        pan = int(wi * random.uniform(*pan_range))
        cx_s, cx_e = cx_fixed + pan, cx_fixed - pan
        return _dynamic_crop(clip, w, h,
                             lambda t: cx_s + (cx_e - cx_s) * (t / dur), cy_fixed)

    elif mode == "pan_right":
        pan = int(wi * random.uniform(*pan_range))
        cx_s, cx_e = cx_fixed - pan, cx_fixed + pan
        return _dynamic_crop(clip, w, h,
                             lambda t: cx_s + (cx_e - cx_s) * (t / dur), cy_fixed)

    elif mode == "tilt_up":
        pan_y = int(hi * random.uniform(pan_range[0], pan_range[1] * 0.8))
        cy_s, cy_e = cy_fixed + pan_y, cy_fixed - pan_y
        return _dynamic_crop(clip, w, h,
                             cx_fixed, lambda t: cy_s + (cy_e - cy_s) * (t / dur))

    elif mode == "zoom_pan_diag":
        # Diagonal push: zoom in + drift
        zoom = random.uniform(zoom_range[0], zoom_range[1] * 0.75)
        pan_x = int(wi * random.uniform(pan_range[0], pan_range[1] * 0.7))
        pan_y = int(hi * random.uniform(pan_range[0] * 0.5, pan_range[1] * 0.6))
        dx = random.choice([-1, 1])
        dy = random.choice([-1, 1])
        cx_s = cx_fixed - dx * pan_x
        cx_e = cx_fixed + dx * pan_x
        cy_s = cy_fixed - dy * pan_y
        cy_e = cy_fixed + dy * pan_y
        zoomed = clip.with_effects([Resize(lambda t: 1 + zoom * (t / dur))])
        return _dynamic_crop(zoomed, w, h,
                             lambda t: cx_s + (cx_e - cx_s) * (t / dur),
                             lambda t: cy_s + (cy_e - cy_s) * (t / dur))

    else:  # drift_zoom: slow drift + micro zoom, suitable for long scenes
        zoom = random.uniform(zoom_range[0] * 0.7, zoom_range[1] * 0.6)
        pan_x = int(wi * random.uniform(pan_range[0] * 0.5, pan_range[1] * 0.6))
        pan_y = int(hi * random.uniform(pan_range[0] * 0.4, pan_range[1] * 0.5))
        dx = random.choice([-1, 1])
        cx_s = cx_fixed - dx * pan_x
        cx_e = cx_fixed + dx * pan_x
        cy_s = cy_fixed - pan_y
        cy_e = cy_fixed + pan_y
        zoomed = clip.with_effects([Resize(lambda t: 1 + zoom * (t / dur))])
        return _dynamic_crop(zoomed, w, h,
                             lambda t: cx_s + (cx_e - cx_s) * (t / dur),
                             lambda t: cy_s + (cy_e - cy_s) * (t / dur))

def _durations_from_audio(scenes, is_short=False):
    """Per-image display duration: audio-driven, video strictly follows audio duration.

    is_short=True: duration = audio_duration + 0.3 (Shorts tight pacing)
    is_short=False: duration = audio_duration + 0.5 (long video slight buffer)
    Scenes without audio keep hint as fallback.
    """
    durs = []
    for s in scenes:
        ad = float(s.get("audio_duration", 0))
        hint = float(s.get("duration_hint", 5.0))
        if ad > 0:
            if is_short:
                durs.append(ad + 0.3)  # Shorts: tight pacing
            else:
                durs.append(ad + 0.5)  # Long video: audio-driven + 0.5s buffer
        else:
            durs.append(max(2.5, hint))  # No-audio scene: hint fallback
    return durs

def _build_scene_clip(scene, duration, w, h, fps, trans_dur, is_first, is_short=False):
    """Build clip for a single scene.
    Prefer img2vid video clip + Ken Burns to fill remaining duration (hybrid mode),
    fallback to pure static image Ken Burns.

    When is_short=True (short video):
    - More aggressive slow-mo (0.4x), let motion fill more duration
    - Ken Burns first, motion video second within scene -> crossfade from motion->static is more natural between scenes
    """
    from moviepy import ImageClip, VideoFileClip, concatenate_videoclips
    from moviepy.video.fx import CrossFadeIn

    # -- inner_thought forced Ken Burns (no img2vid, static image + reverb is more atmospheric) --
    force_ken_burns = scene.get("vo_type") == "inner_thought"

    # -- Prefer: img2vid video clip + Ken Burns fill (except inner_thought) --
    video_clips_paths = scene.get("video_clips", []) if not force_ken_burns else []
    video_clips_paths = [p for p in video_clips_paths if p and os.path.exists(p)]

    if video_clips_paths:
        vid_parts = []
        total_vid_dur = 0.0
        n_clips = len(video_clips_paths)
        per_clip_target = duration / n_clips if n_clips > 0 else duration
        crossfade = 0.4
        # Shorts allow more aggressive slow-mo: 0.4x (2s->5s), long video conservative: 0.65x
        min_slow = 0.4 if is_short else 0.65
        for vp in video_clips_paths:
            try:
                c = VideoFileClip(vp)
                if c.duration < 1.0:
                    log("Video", f"Skipping too-short video clip ({c.duration:.2f}s < 1.0s): {Path(vp).name}", "WARN")
                    c.close()
                    continue
                if c.duration > 0 and per_clip_target > 0:
                    effective_target = per_clip_target
                    slow = max(min_slow, min(1.0, c.duration / effective_target))
                    if slow < 1.0:
                        c = c.with_speed_scaled(slow)
                c = c.resized((w, h))
                vid_parts.append(c)
                total_vid_dur += c.duration
            except Exception as e:
                log("Video", f"Video clip load failed {Path(vp).name}: {e}", "WARN")

        # -- Fill remaining duration --
        remaining = duration - total_vid_dur
        fill_clip = None
        if remaining > 0.5:
            if is_short and vid_parts:
                # Shorts: ping-pong loop - fill with reversed video, eliminate still frames
                last_vid = vid_parts[-1]
                from moviepy.video import fx as vfx
                reversed_vid = last_vid.with_effects([vfx.TimeMirror()])
                # Forward+reverse forms one loop unit, trim as needed
                bounce = concatenate_videoclips([last_vid.copy(), reversed_vid], method="compose")
                # Extract remaining seconds from loop (from forward end = reverse start)
                fill_dur = min(remaining, bounce.duration)
                # Take start of reverse segment (visually natural reverse from forward's last frame)
                rev_start = last_vid.duration
                fill_clip = bounce.subclipped(rev_start, rev_start + fill_dur)
                fill_clip = fill_clip.with_fps(fps)
                log("Video", f"Shorts ping-pong: {total_vid_dur:.1f}s forward + {fill_dur:.1f}s reverse")
            elif not is_short:
                # Long video: Ken Burns fill
                img_paths = scene.get("image_paths", [])
                if not img_paths:
                    single = scene.get("image_path", "")
                    img_paths = [single] if single else []
                img_paths = [p for p in img_paths if p and os.path.exists(p)]
                if img_paths:
                    kb_img = img_paths[-1]
                    fill_clip = ImageClip(kb_img).with_duration(remaining).with_fps(fps)
                    fill_clip = _ken_burns(fill_clip, w, h)
                    log("Video", f"Hybrid mode: {total_vid_dur:.1f}s video + {remaining:.1f}s Ken Burns")

        # -- Assembly order: video first + fill after --
        sub_clips = []
        for i, vc in enumerate(vid_parts):
            if i > 0:
                vc = vc.with_effects([CrossFadeIn(crossfade)])
            sub_clips.append(vc)
        if fill_clip:
            if not is_short:
                fill_clip = fill_clip.with_effects([CrossFadeIn(0.5)])  # Long video keeps crossfade
            sub_clips.append(fill_clip)

        if sub_clips:
            if len(sub_clips) > 1:
                clip = concatenate_videoclips(sub_clips, method="compose", padding=-0.4)
            else:
                clip = sub_clips[0]
            if clip.duration > duration + 0.5:
                clip = clip.subclipped(0, duration)
            if not is_first:
                clip = clip.with_effects([CrossFadeIn(trans_dur)])
            return clip

    # -- Fallback: static image Ken Burns --
    img_paths = scene.get("image_paths", [])
    if not img_paths:
        single = scene.get("image_path", "")
        img_paths = [single] if single else []
    img_paths = [p for p in img_paths if p and os.path.exists(p)]
    if not img_paths:
        return None

    if len(img_paths) > 1:
        # Allocate duration by sentence ratio (new), fallback to equal split
        char_ratios = scene.get("sentence_char_ratios", [])
        n_imgs = len(img_paths)
        if char_ratios and len(char_ratios) == n_imgs and sum(char_ratios) > 0:
            # Allocate by ratio, ensure minimum 2.5s per image
            total_ratio = sum(char_ratios)
            raw_durs = [(r / total_ratio) * duration for r in char_ratios]
            min_dur = 2.5
            # Force minimum 2.5s, borrow time from excess
            adjusted = [max(min_dur, d) for d in raw_durs]
            adj_total = sum(adjusted)
            if adj_total > 0:
                scale = duration / adj_total
                sub_durs = [d * scale for d in adjusted]
            else:
                sub_durs = [duration / n_imgs] * n_imgs
        else:
            # Fallback: equal split (backward compatible with old plans)
            sub_durs = [duration / n_imgs] * n_imgs

        # Sub-image crossfade 0.3s (shorter than 0.5s between scenes, keeps smooth)
        sub_crossfade = 0.3
        sub_clips = []
        for i, img in enumerate(img_paths):
            c = ImageClip(img).with_duration(sub_durs[i]).with_fps(fps)
            c = _ken_burns(c, w, h)
            if sub_clips:
                c = c.with_effects([CrossFadeIn(sub_crossfade)])
            sub_clips.append(c)
        clip = concatenate_videoclips(sub_clips, method="compose", padding=-sub_crossfade)
    else:
        clip = ImageClip(img_paths[0]).with_duration(duration).with_fps(fps)
        clip = _ken_burns(clip, w, h)

    if not is_first:
        clip = clip.with_effects([CrossFadeIn(trans_dur)])
    return clip


def _maybe_upscale_4k(fp, config):
    """Apply 4K upscaling to final output (if enabled)"""
    up_cfg = config.get("img2vid", {}).get("upscale_4k", {})
    if not up_cfg.get("enabled", False) or not fp or not os.path.exists(fp):
        return fp
    fp_4k = upscale_video_4k(fp, config)
    if fp_4k and fp_4k != fp:
        try:
            os.replace(fp_4k, fp)
            log("Video", "4K upscale complete, replaced original file", "OK")
        except Exception as e:
            log("Video", f"4K replacement failed: {e}", "WARN")
            return fp_4k
    return fp


def assemble_stage_a(plan, project_dir):
    from moviepy import concatenate_videoclips
    config = load_config(); v = config["video"]
    # Support plan-level dimension override (WF3 horizontal/vertical)
    ori_dims = plan.get("_ori_dims", {})
    w = ori_dims.get("video_w", v["width"])
    h = ori_dims.get("video_h", v["height"])
    fps,trans = v["fps"],v["transition_dur"]
    scenes = plan.get("scenes",[])
    if not scenes: log("Video","No scenes","ERROR"); return None
    afs = [s["audio_path"] for s in scenes if s.get("audio_path") and os.path.exists(s["audio_path"])]
    ma = str(Path(project_dir)/"video"/"merged_audio.wav")
    if afs: _cat_audio(afs,ma,config)

    # -- BGM mix (VO + BGM -> final audio track) --
    bgm_path = plan.get("_bgm_path", "")
    if bgm_path and os.path.exists(bgm_path) and os.path.exists(ma):
        from modules.bgm_engine import mix_audio_tracks
        mixed = str(Path(project_dir) / "video" / "mixed_audio.wav")
        result = mix_audio_tracks(ma, bgm_path, mixed, config)
        if result and result != ma:
            ma = result
            log("Video", "Using BGM mixed audio track", "OK")
    durs = _durations_from_audio(scenes)

    # Phase 1: render each scene to temp file (avoid 37+ scenes in memory causing numpy OOM)
    temp_dir = Path(project_dir) / "video" / "_temp_scenes"
    temp_dir.mkdir(exist_ok=True, parents=True)
    temp_paths = []
    for i, s in enumerate(scenes):
        try:
            c = _build_scene_clip(s, durs[i], w, h, fps, trans, is_first=(i==0), is_short=False)
            if c:
                tp = str(temp_dir / f"s{i:03d}.mp4")
                c.write_videofile(tp, fps=fps, codec="libx264", bitrate=v["bitrate"],
                                  preset="ultrafast", audio=False, threads=4, logger=None)
                c.close(); del c; gc.collect()
                temp_paths.append(tp)
                log("Video", f"scenes{i+1}/{len(scenes)} render complete")
        except Exception as e:
            log("Video", f"scenes{i+1}failed: {e}", "ERROR")

    if not temp_paths:
        log("Video", "No clips", "ERROR")
        shutil.rmtree(str(temp_dir), ignore_errors=True)
        return None

    # Phase 2: batch concatenation (BATCH_SIZE clips per batch, avoid 29+ ffmpeg readers causing OOM)
    from moviepy import VideoFileClip as _VFC
    from moviepy.video.fx import CrossFadeIn as _CFI
    vp = str(Path(project_dir) / "video" / "visual.mp4")
    BATCH_SIZE = 10

    try:
        if len(temp_paths) <= BATCH_SIZE:
            # Few scenes, concatenate directly
            clips = []
            for i, tp in enumerate(temp_paths):
                c = _VFC(tp)
                if i > 0:
                    c = c.with_effects([_CFI(trans)])
                clips.append(c)
            f = concatenate_videoclips(clips, method="compose", padding=-trans)
            f.write_videofile(vp, fps=fps, codec="libx264", bitrate=v["bitrate"],
                              preset="medium", audio=False, threads=4, logger=None)
            f.close()
            for c in clips: c.close()
            del clips; gc.collect()
        else:
            # Many scenes, batch concatenation to avoid OOM
            batch_outputs = []
            for batch_start in range(0, len(temp_paths), BATCH_SIZE):
                batch = temp_paths[batch_start:batch_start + BATCH_SIZE]
                clips = []
                for j, tp in enumerate(batch):
                    c = _VFC(tp)
                    # First clip of each batch also gets crossfade (except the very first scene)
                    if j > 0 or batch_start > 0:
                        c = c.with_effects([_CFI(trans)])
                    clips.append(c)
                batch_out = str(temp_dir / f"batch_{batch_start:03d}.mp4")
                log("Video", f"Batch concat: scenes {batch_start+1}-{batch_start+len(batch)}/{len(temp_paths)}")
                bf = concatenate_videoclips(clips, method="compose", padding=-trans)
                bf.write_videofile(batch_out, fps=fps, codec="libx264", bitrate=v["bitrate"],
                                   preset="medium", audio=False, threads=4, logger=None)
                bf.close()
                for c in clips: c.close()
                del clips, bf; gc.collect()
                batch_outputs.append(batch_out)

            if len(batch_outputs) == 1:
                shutil.move(batch_outputs[0], vp)
            else:
                # ffmpeg concat demuxer merge batches (zero memory, no decoding needed)
                concat_list = str(temp_dir / "concat.txt")
                with open(concat_list, "w", encoding="utf-8") as cf:
                    for bp in batch_outputs:
                        cf.write(f"file '{bp.replace(os.sep, '/')}'\n")
                import subprocess
                cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0",
                       "-i", concat_list, "-c", "copy", vp]
                r = subprocess.run(cmd, capture_output=True, text=True)
                if r.returncode != 0:
                    log("Video", f"ffmpeg concat failed: {r.stderr[:200]}", "ERROR")
                    raise RuntimeError(f"ffmpeg concat failed: {r.returncode}")
                log("Video", f"Batch merge complete: {len(batch_outputs)} batches -> visual.mp4", "OK")
    except Exception as e:
        log("Video", f"Visual flow failed: {e}", "ERROR")
        shutil.rmtree(str(temp_dir), ignore_errors=True)
        return None
    finally:
        shutil.rmtree(str(temp_dir), ignore_errors=True)

    # -- Generate ASS subtitles --
    has_footage_placeholder = any(s.get("needs_footage") for s in scenes)
    if has_footage_placeholder:
        log("Video", f"Detected {sum(1 for s in scenes if s.get('needs_footage'))}  footage placeholder scenes -> draft mode, skipping subtitles", "WARN")
    ass_path = str(Path(project_dir)/"video"/"subtitles.ass")
    lang = plan.get("language", "zh-tw")
    has_sub = False if has_footage_placeholder else bool(_generate_ass(scenes, ass_path, w, h, language=lang))
    has_audio = os.path.exists(ma)

    fp = str(Path(project_dir)/"final"/(plan.get("project_id","out")+".mp4"))
    if not has_audio and not has_sub:
        shutil.copy2(vp, fp)
        fp = _maybe_upscale_4k(fp, config)
        gpu_cleanup(); return fp

    # Copy ASS to temp path without spaces
    tmp_ass = None
    if has_sub:
        tmp_ass = os.path.join(tempfile.gettempdir(), "factory_sub.ass")
        shutil.copy2(ass_path, tmp_ass)

    final_bitrate = v["bitrate"]

    def _build_cmd(with_sub):
        cmd = [get_ffmpeg(config), "-y", "-i", vp]
        if has_audio:
            cmd += ["-i", ma]
        if with_sub and tmp_ass:
            esc = _escape_filter_path(tmp_ass)
            cmd += ["-vf", f"ass={esc}",
                    "-c:v", "libx264", "-b:v", final_bitrate, "-preset", "medium"]
        else:
            cmd += ["-c:v", "copy"]
        if has_audio:
            cmd += ["-c:a", "aac", "-b:a", "192k"]
        cmd += ["-pix_fmt", v["pix_fmt"], fp]
        return cmd

    try:
        # Try with subtitles
        if has_sub:
            r = subprocess.run(_build_cmd(True), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if r.returncode == 0:
                log("Video", f"Output (with subtitles): {fp}", "OK")
                fp = _maybe_upscale_4k(fp, config)
                gpu_cleanup(); return fp
            err = r.stderr.decode("utf-8", errors="replace")[-300:]
            log("Video", f"Subtitle burn failed, falling back to no subtitles: {err}", "WARN")

        # Fallback: no subtitles
        r = subprocess.run(_build_cmd(False), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if r.returncode != 0:
            err = r.stderr.decode("utf-8", errors="replace")[-300:]
            log("Video", f"FFmpeg error: {err}", "ERROR")
            raise RuntimeError(f"FFmpeg exit {r.returncode}")
        log("Video", f"Output (no subtitles): {fp}", "OK")
        fp = _maybe_upscale_4k(fp, config)
        gpu_cleanup(); return fp
    except Exception as e:
        log("Video", f"Mux failed: {e}", "ERROR"); return None
    finally:
        if tmp_ass:
            try: os.remove(tmp_ass)
            except: pass

def upscale_video_4k(input_path, config):
    """Upscale final output video to 4K.

    Two paths:
    - RealESRGAN available -> frame extraction + upscale + reassembly (best quality)
    - RealESRGAN unavailable -> FFmpeg lanczos direct video scaling (zero temp files)

    Temp files stored in factory dir _temp_4k/ (D drive), avoid filling C drive.
    Input is final product with audio, output keeps original audio track.
    """
    up_cfg = config.get("img2vid", {}).get("upscale_4k", {})
    if not up_cfg.get("enabled", False):
        return None

    if not os.path.exists(input_path):
        log("Video", f"Upscale source not found: {input_path}", "ERROR")
        return None

    base, ext = os.path.splitext(input_path)
    output_path = f"{base}_4k{ext}"
    if os.path.exists(output_path) and os.path.getsize(output_path) > 10000:
        log("Video", f"4K version already exists: {Path(output_path).name}", "SKIP")
        return output_path

    ffmpeg = get_ffmpeg(config)
    realesrgan_bin = up_cfg.get("realesrgan_bin", "")
    model_name = up_cfg.get("model_name", "realesrgan-x4plus")
    scale = up_cfg.get("scale", 4)
    v_cfg = config["video"]
    use_realesrgan = realesrgan_bin and os.path.exists(realesrgan_bin)

    # -- Path A: FFmpeg lanczos direct video scaling (zero temp files) --
    if not use_realesrgan:
        log("Video", f"FFmpeg lanczos {scale}x direct video scaling (no frame extraction needed)", "WARN")
        cmd = [
            ffmpeg, "-y", "-i", input_path,
            "-vf", f"scale=iw*{scale}:ih*{scale}:flags=lanczos",
            "-c:v", "libx264", "-b:v", "30000k", "-preset", "medium",
            "-c:a", "copy",
            "-pix_fmt", v_cfg.get("pix_fmt", "yuv420p"),
            output_path
        ]
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode != 0:
            err = r.stderr.decode("utf-8", errors="replace")[-300:]
            log("Video", f"lanczos upscale failed: {err}", "ERROR")
            return None
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        log("Video", f"lanczos 4K Complete: {Path(output_path).name} ({size_mb:.1f}MB)", "OK")
        return output_path

    # -- Path B: RealESRGAN per-frame upscale (best quality) --
    # Get original fps
    ffprobe = config["paths"].get("ffprobe_bin", "ffprobe")
    try:
        r = subprocess.run(
            [ffprobe, "-v", "quiet", "-select_streams", "v:0",
             "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", input_path],
            capture_output=True, text=True
        )
        num, den = r.stdout.strip().split("/")
        fps = round(int(num) / int(den), 2)
    except Exception:
        fps = 24

    # Temp dir in factory directory (D drive), avoid filling C drive
    factory_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    temp_base = os.path.join(factory_root, "_temp_4k")
    os.makedirs(temp_base, exist_ok=True)

    # Clean up potentially leftover temp dirs (finally may not run if process crashes)
    import time as _time
    _now = _time.time()
    for old_run in Path(temp_base).iterdir():
        try:
            if old_run.is_dir() and (_now - old_run.stat().st_mtime) > 3600:
                shutil.rmtree(str(old_run), ignore_errors=True)
                log("Video", f"Cleaned leftover: {old_run.name}", "OK")
        except Exception:
            pass

    tmp_dir = tempfile.mkdtemp(prefix="run_", dir=temp_base)
    frames_dir = os.path.join(tmp_dir, "frames")
    out_dir = os.path.join(tmp_dir, "out")
    os.makedirs(frames_dir)
    os.makedirs(out_dir)

    try:
        # 1. Extract frames
        log("Video", "4K upscale: extracting frames...")
        r = subprocess.run(
            [ffmpeg, "-y", "-i", input_path, "-qscale:v", "1", "-qmin", "1",
             os.path.join(frames_dir, "frame_%05d.png")],
            capture_output=True
        )
        if r.returncode != 0:
            err = r.stderr.decode("utf-8", errors="replace")[-500:]
            log("Video", f"Frame extraction failed (rc={r.returncode}): {err}", "ERROR")
            return None

        frame_count = len([f for f in os.listdir(frames_dir) if f.endswith(".png")])
        if frame_count == 0:
            log("Video", "No frames to upscale", "ERROR")
            return None
        log("Video", f"4K upscale: {frame_count}  frames, starting upscale...")

        # 2. RealESRGAN upscale
        r = subprocess.run(
            [realesrgan_bin, "-i", frames_dir, "-o", out_dir,
             "-n", model_name, "-s", str(scale), "-f", "png"],
            capture_output=True, timeout=3600
        )
        if r.returncode != 0:
            # RealESRGAN failed -> clean up frames, fallback to lanczos direct video processing
            log("Video", f"RealESRGAN failed (rc={r.returncode}), fallback to lanczos", "WARN")
            shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir = None  # Mark as cleaned up, finally won't double-delete
            cmd = [
                ffmpeg, "-y", "-i", input_path,
                "-vf", f"scale=iw*{scale}:ih*{scale}:flags=lanczos",
                "-c:v", "libx264", "-b:v", "30000k", "-preset", "medium",
                "-c:a", "copy",
                "-pix_fmt", v_cfg.get("pix_fmt", "yuv420p"),
                output_path
            ]
            r2 = subprocess.run(cmd, capture_output=True)
            if r2.returncode == 0:
                size_mb = os.path.getsize(output_path) / (1024 * 1024)
                log("Video", f"lanczos fallback complete: {Path(output_path).name} ({size_mb:.1f}MB)", "OK")
                return output_path
            return None

        upscaled_count = len([f for f in os.listdir(out_dir) if f.endswith(".png")])
        if upscaled_count == 0:
            log("Video", "No upscaled frames", "ERROR")
            return None
        log("Video", f"4K upscale: {upscaled_count}  frames upscaled, reassembling video...")

        # 3. Reassemble video + copy original audio track
        cmd = [
            ffmpeg, "-y",
            "-framerate", str(fps),
            "-i", os.path.join(out_dir, "frame_%05d.png"),
            "-i", input_path,
            "-map", "0:v", "-map", "1:a?",
            "-c:v", "libx264", "-b:v", "30000k", "-preset", "medium",
            "-c:a", "copy",
            "-pix_fmt", v_cfg.get("pix_fmt", "yuv420p"),
            output_path
        ]
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode != 0:
            err = r.stderr.decode("utf-8", errors="replace")[-300:]
            log("Video", f"4K reassembly failed: {err}", "ERROR")
            return None

        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        log("Video", f"4K upscale complete: {Path(output_path).name} ({size_mb:.1f}MB)", "OK")
        return output_path

    except Exception as e:
        log("Video", f"4K upscale error: {e}", "ERROR")
        return None
    finally:
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def derive_vertical_image(src, dest, config):
    """Convert landscape image (16:9) to portrait (9:16): blurred background fill + original image scaled centered.

    FFmpeg filter:
      1. Scale and gaussian-blur original as 1080x1920 background
      2. Scale original proportionally to center 60% of frame, overlay centered
    """
    if not os.path.exists(src):
        log("Video", f"Landscape source not found: {src}", "ERROR")
        return None

    shorts_v = config.get("workflow_2_shorts", {}).get("video", {})
    out_w = shorts_v.get("width", 1080)
    out_h = shorts_v.get("height", 1920)
    ffmpeg = get_ffmpeg(config)

    # Place original in center 60% height region -> naturally avoids top/bottom safe zones
    inner_h = int(out_h * 0.6)
    vf = (
        f"split[fg][bg];"
        f"[bg]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
        f"crop={out_w}:{out_h},boxblur=25:25[blurred];"
        f"[fg]scale={out_w}:{inner_h}:force_original_aspect_ratio=decrease,"
        f"pad={out_w}:{inner_h}:(ow-iw)/2:(oh-ih)/2:color=black@0[scaled];"
        f"[blurred][scaled]overlay=0:(H-h)/2"
    )

    cmd = [ffmpeg, "-y", "-i", src, "-vf", vf, dest]
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if r.returncode == 0 and os.path.exists(dest):
            return dest
        err = r.stderr.decode("utf-8", errors="replace")[-300:]
        log("Video", f"Portrait conversion failed: {err}", "ERROR")
    except Exception as e:
        log("Video", f"Portrait conversion error: {e}", "ERROR")
    return None


def _ass_header_shorts(w=1080, h=1920):
    """Generate Shorts-specific ASS subtitle header, avoiding YouTube Shorts safe zones.

    Bottom 22% covered by YouTube UI -> MarginV = h x 0.22
    Right 17% covered by interaction buttons -> MarginR = w x 0.17
    Font size 62 (3.2% of 1920), industry standard 5-7%, conservative but much larger than 38.
    """
    margin_v = int(h * 0.22)
    margin_r = int(w * 0.17)
    margin_l = int(w * 0.05)  # Left margin 5%, prevent text from being clipped at edge
    fontsize = 62
    return f"""[Script Info]
Title: Factory Shorts Subtitles
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Microsoft YaHei,{fontsize},&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,2,{margin_l},{margin_r},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _generate_ass_shorts(scenes, output_path, w=1080, h=1920):
    """Generate ASS subtitles from Shorts scenes (using Shorts safe zone style, line by line)"""
    events = []; t = 0.0; count = 0
    for s in scenes:
        ad = float(s.get("audio_duration", 0))
        if ad <= 0:
            ad = float(s.get("duration_hint", 5.0))
        vo = (s.get("vo") or "").strip()
        if not vo:
            t += ad
            continue
        # Display line by line (portrait max 45 chars per line, avoid crowding)
        sents = _split_vo_sentences(vo, max_chars=14)  # fontsize=62 + margins, usable width ~13 chars
        total_chars = sum(len(ss) for ss in sents)
        st2 = t
        for ss in sents:
            ratio = len(ss) / total_chars if total_chars > 0 else 1 / len(sents)
            dur2 = ad * ratio
            start = _fmt_ass_time(st2)
            end = _fmt_ass_time(st2 + dur2)
            clean = ss.replace("\n", "\\N")
            events.append(f"Dialogue: 0,{start},{end},Default,,0,0,0,,{clean}")
            count += 1
            st2 += dur2
        t += ad
    if count == 0:
        return None
    with open(output_path, "w", encoding="utf-8-sig") as f:
        f.write(_ass_header_shorts(w, h))
        f.write("\n".join(events) + "\n")
    log("Video", f"Shorts subtitles: {count}  lines (per-sentence)", "OK")
    return output_path


def assemble_short(plan, project_dir):
    """Short video assembly: portrait 1080x1920, hero scenes use img2vid, rest Ken Burns.

    Adapted from assemble_stage_a, differences:
    - Portrait 1080x1920, faster transition 0.4s
    - hook+payoff use img2vid dynamic video (retention curve optimization)
    - Other scenes Ken Burns
    - No 4K upscale (1080p sufficient for mobile viewing)
    - Use _ass_header_shorts for subtitle burn
    """
    from moviepy import concatenate_videoclips

    config = load_config()
    shorts_v = config.get("workflow_2_shorts", {}).get("video", {})
    w = shorts_v.get("width", 1080)
    h = shorts_v.get("height", 1920)
    fps = shorts_v.get("fps", 24)
    trans = 0  # Shorts hard cut, no crossfade. TikTok/Shorts rhythm = CUT CUT CUT
    bitrate = shorts_v.get("bitrate", "8000k")

    scenes = plan.get("scenes", [])
    if not scenes:
        log("Video", "Shorts: No scenes", "ERROR")
        return None

    project_dir = Path(project_dir)
    video_dir = project_dir / "video"
    video_dir.mkdir(parents=True, exist_ok=True)
    final_dir = project_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)

    # Concatenate audio
    afs = [s["audio_path"] for s in scenes if s.get("audio_path") and os.path.exists(s["audio_path"])]
    ma = str(video_dir / "merged_audio.wav")
    if afs:
        _cat_audio(afs, ma, config)

    # BGM mix
    bgm_path = plan.get("_bgm_path", "")
    if bgm_path and os.path.exists(bgm_path) and os.path.exists(ma):
        from modules.bgm_engine import mix_audio_tracks
        mixed = str(video_dir / "mixed_audio.wav")
        result = mix_audio_tracks(ma, bgm_path, mixed, config)
        if result and result != ma:
            ma = result
            log("Video", "Shorts: Using BGM mixed audio track", "OK")

    # Build clips: hero scenes prefer img2vid, rest Ken Burns
    durs = _durations_from_audio(scenes, is_short=True)
    clips = []
    for i, s in enumerate(scenes):
        try:
            c = _build_scene_clip(s, durs[i], w, h, fps, trans, is_first=(i == 0), is_short=True)
            if c:
                clips.append(c)
        except Exception as e:
            log("Video", f"Shorts scenes{i+1}failed: {e}", "ERROR")

    if not clips:
        log("Video", "Shorts: no clips", "ERROR")
        return None

    # -- Burn cover as first frame: Shorts don't support custom thumbnails, use cover as video opening --
    thumb_dur = 1.5  # Cover display duration (seconds)
    pid = plan.get("project_id", "short")
    thumb_candidates = [
        final_dir / f"thumb_{pid}.jpg",
        final_dir / f"thumb_{pid}.png",
    ]
    thumb_path = None
    for tp in thumb_candidates:
        if tp.exists() and tp.stat().st_size > 5000:
            thumb_path = tp
            break

    if thumb_path:
        try:
            from moviepy import ImageClip
            thumb_clip = ImageClip(str(thumb_path)).with_duration(thumb_dur).resized((w, h))
            clips.insert(0, thumb_clip)
            log("Video", f"Shorts cover burned as first frame: {thumb_path.name} ({thumb_dur}s)")
        except Exception as e:
            log("Video", f"Shorts cover burn failed: {e}", "WARN")
    else:
        log("Video", "Shorts no cover image, skipping first frame burn", "WARN")

    vp = str(video_dir / "visual.mp4")
    try:
        f = concatenate_videoclips(clips, method="compose", padding=-trans)
        f.write_videofile(vp, fps=fps, codec="libx264", bitrate=bitrate,
                          preset="medium", audio=False, threads=4,
                          logger=None)
        f.close()
        for c in clips:
            c.close()
        del clips
        gc.collect()
    except Exception as e:
        log("Video", f"Shorts Visual flow failed: {e}", "ERROR")
        return None

    # ASS subtitles
    ass_path = str(video_dir / "subtitles.ass")
    has_sub = bool(_generate_ass_shorts(scenes, ass_path, w, h))
    has_audio = os.path.exists(ma)

    fp = str(final_dir / (plan.get("project_id", "short") + ".mp4"))

    if not has_audio and not has_sub:
        shutil.copy2(vp, fp)
        gpu_cleanup()
        return fp

    tmp_ass = None
    if has_sub:
        tmp_ass = os.path.join(tempfile.gettempdir(), "factory_short_sub.ass")
        shutil.copy2(ass_path, tmp_ass)

    v_cfg = config.get("video", {})

    def _build_cmd(with_sub):
        cmd = [get_ffmpeg(config), "-y", "-i", vp]
        if has_audio:
            cmd += ["-i", ma]
        if with_sub and tmp_ass:
            esc = _escape_filter_path(tmp_ass)
            cmd += ["-vf", f"ass={esc}",
                    "-c:v", "libx264", "-b:v", bitrate, "-preset", "medium"]
        else:
            cmd += ["-c:v", "copy"]
        if has_audio:
            cmd += ["-c:a", "aac", "-b:a", "192k"]
        cmd += ["-pix_fmt", v_cfg.get("pix_fmt", "yuv420p"), fp]
        return cmd

    try:
        if has_sub:
            r = subprocess.run(_build_cmd(True), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if r.returncode == 0:
                log("Video", f"Shorts Output (with subtitles): {fp}", "OK")
                gpu_cleanup()
                return fp
            err = r.stderr.decode("utf-8", errors="replace")[-300:]
            log("Video", f"Shorts subtitle burn failed, falling back: {err}", "WARN")

        r = subprocess.run(_build_cmd(False), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if r.returncode != 0:
            err = r.stderr.decode("utf-8", errors="replace")[-300:]
            log("Video", f"Shorts FFmpeg error: {err}", "ERROR")
            raise RuntimeError(f"FFmpeg exit {r.returncode}")
        log("Video", f"Shorts Output (no subtitles): {fp}", "OK")
        gpu_cleanup()
        return fp
    except Exception as e:
        log("Video", f"Shorts Mux failed: {e}", "ERROR")
        return None
    finally:
        if tmp_ass:
            try:
                os.remove(tmp_ass)
            except:
                pass


def assemble_stage_b(plan,pd): log("Video","B not implemented, fallback to A","WARN"); return assemble_stage_a(plan,pd)
def assemble_stage_c(plan,pd): log("Video","C not implemented, fallback to A","WARN"); return assemble_stage_a(plan,pd)

def _cat_audio(fl, o, c):
    """Concatenate scene audio + denoise (highpass removes low rumble + lowpass removes high noise + afftdn adaptive denoise)"""
    lf = o + ".list.txt"
    with open(lf, "w", encoding="utf-8") as f:
        for fp in fl:
            # ffmpeg concat single quotes ' need escaping as '\''
            safe = fp.replace(os.sep, '/').replace("'", "'\\''")
            f.write(f"file '{safe}'\n")
    # Audio concat + denoise filter chain
    denoise_filter = "highpass=f=80,lowpass=f=10000,afftdn=nf=-25"
    r = subprocess.run(
        [get_ffmpeg(c), "-y", "-f", "concat", "-safe", "0", "-i", lf,
         "-af", denoise_filter,
         "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", o],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    if r.returncode != 0:
        log("Video", f"Audio concat failed: {r.stderr.decode('utf-8', errors='replace')[-200:]}", "ERROR")
    try:
        os.remove(lf)
    except:
        pass


# -- Standalone SRT generation (for YouTube upload) --

def _fmt_srt_time(seconds):
    """Seconds -> SRT time format HH:MM:SS,mmm"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

def generate_srt(scenes, output_path):
    """Generate SRT subtitle file from scene list (per-sentence, for YouTube upload)"""
    count = 0
    with open(output_path, "w", encoding="utf-8") as f:
        t = 0.0
        for i, s in enumerate(scenes):
            ad = float(s.get("audio_duration", 0))
            if ad <= 0:
                ad = float(s.get("duration_hint", 5.0))
            vo = (s.get("vo") or "").strip()
            if not vo:
                t += ad
                continue

            # Generate SRT line by line
            sents = _split_vo_sentences(vo)
            total_chars = sum(len(ss) for ss in sents)
            st2 = t
            for ss in sents:
                ratio = len(ss) / total_chars if total_chars > 0 else 1 / len(sents)
                dur2 = ad * ratio
                count += 1
                f.write(f"{count}\n")
                f.write(f"{_fmt_srt_time(st2)} --> {_fmt_srt_time(st2 + dur2)}\n")
                f.write(f"{ss}\n\n")
                st2 += dur2
            t += ad
    if count > 0:
        log("Video", f"SRT subtitles: {count}  lines -> {output_path}", "OK")
        return output_path
    return None


def dump_script_text(scenes, output_path):
    """Export full script as plain text (for reading/review)"""
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            for s in scenes:
                vo = (s.get("vo") or "").strip()
                if vo:
                    sid = s.get("scene_id", "")
                    f.write(f"[Scene {sid:02d}]\n{vo}\n\n")
        log("Video", f"Script export: {output_path}", "OK")
        return output_path
    except Exception as e:
        log("Video", f"Script exportfailed: {e}", "WARN")
        return None


# -- Portrait -> Landscape derivative (blurred background fill) --

def derive_horizontal(vertical_path, config, out_w=1920, out_h=1080):
    """Derive landscape version (16:9) from portrait video (9:16): center original + blurred magnified sides

    FFmpeg filter:
      1. Scale and gaussian-blur original as 1920x1080 background
      2. Scale original proportionally to 1080 height, overlay centered
    """
    if not os.path.exists(vertical_path):
        log("Video", f"Portrait source not found: {vertical_path}", "ERROR")
        return None

    base, ext = os.path.splitext(vertical_path)
    h_path = f"{base}_horizontal{ext}"

    ffmpeg = get_ffmpeg(config)
    v = config["video"]

    # Complex filter: background blur + foreground centered
    vf = (
        f"split[fg][bg];"
        f"[bg]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
        f"crop={out_w}:{out_h},boxblur=25:25[blurred];"
        f"[fg]scale=-2:{out_h}[scaled];"
        f"[blurred][scaled]overlay=(W-w)/2:0"
    )

    cmd = [
        ffmpeg, "-y", "-i", vertical_path,
        "-vf", vf,
        "-c:v", "libx264", "-b:v", v["bitrate"], "-preset", "medium",
        "-c:a", "copy",
        "-pix_fmt", v["pix_fmt"],
        h_path
    ]

    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if r.returncode == 0 and os.path.exists(h_path):
            log("Video", f"Landscape derivative complete: {h_path}", "OK")
            return h_path
        err = r.stderr.decode("utf-8", errors="replace")[-300:]
        log("Video", f"Landscape derivative failed: {err}", "ERROR")
    except Exception as e:
        log("Video", f"Landscape derivative error: {e}", "ERROR")
    return None
