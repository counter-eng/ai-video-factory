# -*- coding: utf-8 -*-
"""
modules/bgm_engine.py - BGM (Background Music) engine

Supports two backends:
  - "local" (default): Pick from local BGM files in a bgm/ directory,
    loop/trim to fit video duration. Falls back to silence if no files found.
  - "vertex": Generate BGM via Vertex AI Lyria 002 (requires GCP credentials).

Config example (config.json):
  "bgm": {
      "enabled": true,
      "backend": "local",
      "local_bgm_dir": "bgm",
      "vo_duck_ratio": 0.12,
      "pause_ratio": 0.30,
      "fade_out_sec": 4.0,
      "project_id": "YOUR_GCP_PROJECT_ID",
      "location": "us-central1",
      "model": "lyria-002",
      "service_account_key": "path/to/key.json",
      "segment_sec": 32.8,
      "crossfade_sec": 3.0,
      "unique_segments": 5
  }
"""

import os, random, subprocess, tempfile, shutil, base64
from pathlib import Path

from modules.utils import load_config, log, get_ffmpeg

# ---------------------------------------------------------------------------
# Mood keyword mapping for local BGM selection
# Maps descriptive keywords to filename substrings for fuzzy matching.
# ---------------------------------------------------------------------------
_MOOD_KEYWORDS = {
    "epic": ["epic", "grand", "powerful", "cinematic"],
    "calm": ["calm", "peaceful", "gentle", "soft", "ambient"],
    "tense": ["tense", "suspense", "dark", "dramatic", "intense"],
    "upbeat": ["upbeat", "happy", "bright", "energetic", "fun"],
    "melancholy": ["sad", "melancholy", "somber", "reflective"],
    "wonder": ["wonder", "curiosity", "discovery", "explore"],
    "tech": ["tech", "electronic", "digital", "synth", "cyber"],
}


# ============================================================================
#  Public API
# ============================================================================

def generate_bgm_track(prompt, duration_sec, project_dir, config):
    """Main entry point: produce a BGM WAV file for the video.

    Args:
        prompt: English music description / mood keywords
        duration_sec: Target duration in seconds
        project_dir: Project output directory
        config: Full config dict

    Returns:
        str | None: Path to the final BGM WAV file, or None on failure / disabled.
    """
    bgm_cfg = config.get("bgm", {})
    if not bgm_cfg.get("enabled", False):
        log("BGM", "BGM disabled in config", "SKIP")
        return None

    bgm_dir = Path(project_dir) / "audio" / "bgm"
    bgm_dir.mkdir(parents=True, exist_ok=True)
    final_path = str(bgm_dir / "bgm_full.wav")

    # Skip if already generated
    if os.path.exists(final_path) and os.path.getsize(final_path) > 10000:
        log("BGM", f"BGM track already exists: {Path(final_path).name}", "SKIP")
        return final_path

    backend = bgm_cfg.get("backend", "local")
    fade_out = bgm_cfg.get("fade_out_sec", 4.0)

    if backend == "vertex":
        return _generate_bgm_vertex(prompt, duration_sec, project_dir, config,
                                    final_path, bgm_dir)
    else:
        return _generate_bgm_local(prompt, duration_sec, config,
                                   final_path, fade_out)


def mix_audio_tracks(vo_path, bgm_path, output_path, config):
    """Mix VO + BGM into a single audio track with sidechain ducking.

    The BGM volume is reduced when VO is present (sidechaincompress),
    and fades out at the end.

    Args:
        vo_path: Path to the merged VO WAV file
        bgm_path: Path to the full BGM WAV file
        output_path: Destination path for the mixed WAV
        config: Full config dict

    Returns:
        str: Path to mixed WAV on success, or vo_path as fallback.
    """
    ffmpeg = get_ffmpeg(config)
    bgm_cfg = config.get("bgm", {})

    if not bgm_path or not os.path.exists(bgm_path):
        return vo_path

    duck_ratio = bgm_cfg.get("vo_duck_ratio", 0.12)
    pause_ratio = bgm_cfg.get("pause_ratio", 0.30)

    # Sidechain ducking filter chain:
    #   - Split VO into two streams (one for sidechain reference, one for final mix)
    #   - Apply base volume to BGM (pause_ratio)
    #   - sidechaincompress ducks BGM when VO signal is present
    #   - amix combines VO + ducked BGM
    filter_complex = (
        f"[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
        f"asplit=2[vo_sc][vo_mix];"
        f"[1:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
        f"volume={pause_ratio}[bgm_vol];"
        f"[bgm_vol][vo_sc]sidechaincompress="
        f"threshold=0.05:ratio=6:attack=200:release=800:makeup=1"
        f"[bgm_duck];"
        f"[vo_mix][bgm_duck]amix=inputs=2:duration=first:"
        f"dropout_transition=2:normalize=0[mixed]"
    )

    cmd = [
        ffmpeg, "-y",
        "-i", vo_path,
        "-i", bgm_path,
        "-filter_complex", filter_complex,
        "-map", "[mixed]",
        "-ar", "48000", "-ac", "2",
        output_path
    ]

    try:
        r = subprocess.run(cmd, capture_output=True, timeout=300)
        if r.returncode != 0:
            err = r.stderr.decode("utf-8", errors="replace")[-300:]
            log("BGM", f"Mix failed: {err}", "WARN")
            log("BGM", "Fallback: pure VO without BGM", "WARN")
            return vo_path

        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        log("BGM", f"Mix complete: {Path(output_path).name} ({size_mb:.1f}MB)", "OK")
        return output_path

    except Exception as e:
        log("BGM", f"Mix exception: {e}", "WARN")
        return vo_path


# ============================================================================
#  Local backend helpers
# ============================================================================

def _generate_bgm_local(prompt, duration_sec, config, final_path, fade_out):
    """Local backend: pick a BGM file from local directory, loop to duration.

    If no matching files are found, generates silence.
    """
    bgm_cfg = config.get("bgm", {})
    local_dir = bgm_cfg.get("local_bgm_dir", "bgm")

    # Resolve relative path against project root
    if not os.path.isabs(local_dir):
        factory_root = config.get("paths", {}).get("factory_root", "")
        if factory_root:
            local_dir = os.path.join(factory_root, local_dir)
        else:
            # Fallback: relative to this module's grandparent (project root)
            local_dir = str(Path(__file__).resolve().parent.parent / local_dir)

    # Collect available BGM files
    candidates = _find_local_bgm_files(local_dir)

    if not candidates:
        log("BGM", f"No BGM files found in {local_dir}, generating silence", "WARN")
        return _generate_silence(duration_sec, final_path, config)

    # Pick best match based on prompt keywords
    chosen = _pick_bgm_by_mood(prompt, candidates)
    log("BGM", f"Selected local BGM: {Path(chosen).name}", "OK")

    # Loop/trim to target duration with fade-out
    return _loop_audio(chosen, duration_sec, final_path, fade_out, config)


def _find_local_bgm_files(directory):
    """Scan directory for .wav and .mp3 files.

    Returns:
        list[str]: List of absolute file paths, empty if directory doesn't exist.
    """
    if not os.path.isdir(directory):
        return []

    extensions = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
    files = []
    for entry in os.scandir(directory):
        if entry.is_file() and Path(entry.name).suffix.lower() in extensions:
            files.append(entry.path)
    return sorted(files)


def _pick_bgm_by_mood(prompt, candidates):
    """Pick the best BGM file based on mood keyword matching.

    Scores each candidate filename against mood keywords extracted from the prompt.
    Falls back to random selection if no matches found.

    Args:
        prompt: Music description / mood string
        candidates: List of file paths

    Returns:
        str: Chosen file path
    """
    if not prompt or len(candidates) == 1:
        return candidates[0] if candidates else None

    prompt_lower = prompt.lower()

    # Extract relevant keywords from the prompt
    prompt_moods = set()
    for mood, keywords in _MOOD_KEYWORDS.items():
        for kw in keywords:
            if kw in prompt_lower:
                prompt_moods.add(mood)
                break

    if not prompt_moods:
        # No mood detected, pick randomly
        return random.choice(candidates)

    # Score each candidate by filename keyword overlap
    best_score = -1
    best_file = None
    for fpath in candidates:
        fname = Path(fpath).stem.lower().replace("_", " ").replace("-", " ")
        score = 0
        for mood in prompt_moods:
            # Check if mood name or any of its keywords appear in filename
            if mood in fname:
                score += 2
            for kw in _MOOD_KEYWORDS.get(mood, []):
                if kw in fname:
                    score += 1
        if score > best_score:
            best_score = score
            best_file = fpath

    # If nothing matched by name, pick randomly
    if best_score <= 0:
        return random.choice(candidates)

    return best_file


def _generate_silence(duration_sec, dest, config):
    """Generate a silent WAV file of the specified duration.

    Args:
        duration_sec: Duration in seconds
        dest: Output file path
        config: Config dict (for ffmpeg path)

    Returns:
        str | None: Path to silent WAV on success, None on failure.
    """
    ffmpeg = get_ffmpeg(config)
    os.makedirs(os.path.dirname(dest), exist_ok=True)

    cmd = [
        ffmpeg, "-y",
        "-f", "lavfi",
        "-i", f"anullsrc=r=44100:cl=stereo",
        "-t", str(duration_sec),
        "-ar", "44100", "-ac", "2",
        dest
    ]

    try:
        r = subprocess.run(cmd, capture_output=True, timeout=60)
        if r.returncode != 0:
            err = r.stderr.decode("utf-8", errors="replace")[-200:]
            log("BGM", f"Silence generation failed: {err}", "ERROR")
            return None
        log("BGM", f"Generated silence track: {duration_sec:.0f}s", "OK")
        return dest
    except Exception as e:
        log("BGM", f"Silence generation exception: {e}", "ERROR")
        return None


def _loop_audio(src, duration_sec, dest, fade_out, config):
    """Loop an audio file to fill the target duration, then trim and fade out.

    Uses ffmpeg's aloop or stream_loop for seamless looping.

    Args:
        src: Source audio file path
        duration_sec: Target duration in seconds
        dest: Output file path
        fade_out: Fade-out duration at the end (seconds)
        config: Config dict (for ffmpeg path)

    Returns:
        str | None: Path to looped WAV on success, None on failure.
    """
    ffmpeg = get_ffmpeg(config)
    os.makedirs(os.path.dirname(dest), exist_ok=True)

    fade_start = max(0, duration_sec - fade_out)

    # stream_loop=-1 loops the input indefinitely; -t trims to target duration
    cmd = [
        ffmpeg, "-y",
        "-stream_loop", "-1",
        "-i", src,
        "-af", f"afade=t=out:st={fade_start}:d={fade_out}",
        "-t", str(duration_sec),
        "-ar", "48000", "-ac", "2",
        dest
    ]

    try:
        r = subprocess.run(cmd, capture_output=True, timeout=120)
        if r.returncode != 0:
            err = r.stderr.decode("utf-8", errors="replace")[-200:]
            log("BGM", f"Loop/trim failed: {err}", "ERROR")
            return None

        size_mb = os.path.getsize(dest) / (1024 * 1024)
        log("BGM", f"BGM track (local): {Path(dest).name} "
            f"({size_mb:.1f}MB, {duration_sec:.0f}s)", "OK")
        return dest
    except Exception as e:
        log("BGM", f"Loop/trim exception: {e}", "ERROR")
        return None


# ============================================================================
#  Vertex AI Lyria backend (optional, requires GCP credentials)
# ============================================================================

_vertex_creds = None


def _get_vertex_credentials(config):
    """Get Vertex AI access token from service account JSON (auto-refresh).

    Requires: pip install google-auth
    """
    global _vertex_creds
    if _vertex_creds and _vertex_creds.valid:
        return _vertex_creds

    from google.oauth2 import service_account
    from google.auth.transport.requests import Request

    bgm_cfg = config.get("bgm", {})
    key_path = bgm_cfg.get("service_account_key", "")
    if not os.path.isabs(key_path):
        key_path = os.path.join(config["paths"]["factory_root"], key_path)

    _vertex_creds = service_account.Credentials.from_service_account_file(
        key_path,
        scopes=["https://www.googleapis.com/auth/cloud-platform"]
    )
    _vertex_creds.refresh(Request())
    log("BGM", f"Vertex AI auth OK: {_vertex_creds.service_account_email}", "OK")
    return _vertex_creds


def _generate_vertex_segment(prompt, dest, config, seed=None):
    """Call Vertex AI Lyria 002 to generate a ~33s instrumental WAV segment.

    Args:
        prompt: English music description
        dest: Output WAV path
        config: Config dict
        seed: Random seed (None = random)

    Returns:
        str | None: Path on success, None on failure.
    """
    import requests as req

    if os.path.exists(dest) and os.path.getsize(dest) > 10000:
        log("BGM", f"Segment already exists: {Path(dest).name}", "SKIP")
        return dest

    bgm_cfg = config.get("bgm", {})
    project_id = bgm_cfg["project_id"]
    location = bgm_cfg.get("location", "us-central1")
    model = bgm_cfg.get("model", "lyria-002")

    creds = _get_vertex_credentials(config)
    if not creds.valid:
        from google.auth.transport.requests import Request
        creds.refresh(Request())

    url = (f"https://{location}-aiplatform.googleapis.com/v1/"
           f"projects/{project_id}/locations/{location}/"
           f"publishers/google/models/{model}:predict")

    instance = {"prompt": prompt}
    if seed is not None:
        instance["seed"] = seed
    instance["negative_prompt"] = "vocals, singing, voice, lyrics, speech, words"

    payload = {"instances": [instance], "parameters": {}}

    try:
        resp = req.post(url, json=payload, headers={
            "Authorization": f"Bearer {creds.token}",
            "Content-Type": "application/json"
        }, timeout=180)

        if resp.status_code != 200:
            log("BGM", f"Lyria API error {resp.status_code}: "
                f"{resp.text[:200]}", "ERROR")
            return None

        data = resp.json()
        preds = data.get("predictions", [])
        if not preds:
            log("BGM", "Lyria returned empty prediction", "ERROR")
            return None

        audio_b64 = preds[0].get("bytesBase64Encoded", "")
        if not audio_b64:
            log("BGM", "Lyria returned no audio data", "ERROR")
            return None

        os.makedirs(os.path.dirname(dest), exist_ok=True)

        # Write raw audio, then trim leading silence + fade in
        raw_path = dest + ".raw.wav"
        with open(raw_path, "wb") as f:
            f.write(base64.b64decode(audio_b64))

        ffmpeg = get_ffmpeg(load_config())
        r = subprocess.run([
            ffmpeg, "-y", "-i", raw_path,
            "-af", ("silenceremove=start_periods=1:start_threshold=-40dB"
                    ":start_silence=0.1,afade=t=in:d=0.5"),
            "-ar", "48000", "-ac", "2",
            dest
        ], capture_output=True)

        if r.returncode != 0 or not os.path.exists(dest):
            os.replace(raw_path, dest)
        else:
            try:
                os.remove(raw_path)
            except OSError:
                pass

        size_kb = os.path.getsize(dest) // 1024
        log("BGM", f"Segment generated: {Path(dest).name} ({size_kb}KB)", "OK")
        return dest

    except Exception as e:
        log("BGM", f"Lyria call failed: {e}", "ERROR")
        return None


def _generate_bgm_vertex(prompt, duration_sec, project_dir, config,
                         final_path, bgm_dir):
    """Vertex backend: generate multiple Lyria segments, crossfade-concat to duration."""
    bgm_cfg = config.get("bgm", {})
    seg_dur = bgm_cfg.get("segment_sec", 32.8)
    crossfade = bgm_cfg.get("crossfade_sec", 3.0)
    unique_n = bgm_cfg.get("unique_segments", 5)
    fade_out = bgm_cfg.get("fade_out_sec", 4.0)

    effective_seg = seg_dur - crossfade
    needed_segs = max(1, int(duration_sec / effective_seg) + 1)
    actual_unique = min(unique_n, needed_segs)

    base_seed = random.randint(1, 999999)
    log("BGM", f"Vertex: generating {actual_unique} segments (seed={base_seed}, "
        f"need {needed_segs} to cover {duration_sec:.0f}s)...")

    segment_paths = []
    for i in range(actual_unique):
        dest = str(bgm_dir / f"seg_{i:02d}.wav")
        result = _generate_vertex_segment(prompt, dest, config, seed=base_seed)
        if result:
            segment_paths.append(result)

    if not segment_paths:
        log("BGM", "All Vertex segments failed", "ERROR")
        return None

    log("BGM", f"Generated {len(segment_paths)}/{actual_unique} segments")

    # Build looping sequence
    sequence = [segment_paths[i % len(segment_paths)]
                for i in range(needed_segs)]

    return _crossfade_concat(sequence, final_path, crossfade,
                             duration_sec, fade_out, config)


def _crossfade_concat(segments, dest, crossfade, target_dur, fade_out, config):
    """Crossfade-concatenate multiple audio segments, trim to target duration.

    Used by the Vertex backend for multi-segment Lyria output.
    """
    ffmpeg = get_ffmpeg(config)

    if len(segments) == 1:
        cmd = [
            ffmpeg, "-y", "-i", segments[0],
            "-af", f"afade=t=out:st={max(0, target_dur - fade_out)}:d={fade_out}",
            "-t", str(target_dur),
            "-ar", "48000", "-ac", "2",
            dest
        ]
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode != 0:
            log("BGM", "Single segment processing failed", "ERROR")
            return None
        log("BGM", f"BGM track (single segment): {Path(dest).name}", "OK")
        return dest

    # Pairwise crossfade chain
    tmp_dir = tempfile.mkdtemp(prefix="bgm_concat_")
    try:
        current = segments[0]
        for i in range(1, len(segments)):
            tmp_out = os.path.join(tmp_dir, f"step_{i:03d}.wav")
            cmd = [
                ffmpeg, "-y",
                "-i", current,
                "-i", segments[i],
                "-filter_complex",
                f"[0:a][1:a]acrossfade=d={crossfade}:c1=tri:c2=tri[out]",
                "-map", "[out]",
                "-ar", "48000", "-ac", "2",
                tmp_out
            ]
            r = subprocess.run(cmd, capture_output=True)
            if r.returncode != 0:
                # Fallback: plain concatenation
                err = r.stderr.decode("utf-8", errors="replace")[-200:]
                log("BGM", f"Crossfade step {i} failed: {err}", "WARN")
                tmp_out2 = os.path.join(tmp_dir, f"step_{i:03d}_cat.wav")
                concat_list = os.path.join(tmp_dir, f"list_{i}.txt")
                with open(concat_list, "w") as f:
                    f.write(f"file '{current}'\nfile '{segments[i]}'\n")
                cmd2 = [ffmpeg, "-y", "-f", "concat", "-safe", "0",
                        "-i", concat_list, "-ar", "48000", "-ac", "2",
                        tmp_out2]
                subprocess.run(cmd2, capture_output=True)
                current = tmp_out2 if os.path.exists(tmp_out2) else current
                continue
            current = tmp_out

        # Final trim + fade out
        cmd = [
            ffmpeg, "-y", "-i", current,
            "-af", f"afade=t=out:st={max(0, target_dur - fade_out)}:d={fade_out}",
            "-t", str(target_dur),
            "-ar", "48000", "-ac", "2",
            dest
        ]
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode != 0:
            log("BGM", "Final trim failed", "ERROR")
            return None

        size_mb = os.path.getsize(dest) / (1024 * 1024)
        log("BGM", f"BGM track complete: {Path(dest).name} "
            f"({size_mb:.1f}MB, {target_dur:.0f}s)", "OK")
        return dest

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
