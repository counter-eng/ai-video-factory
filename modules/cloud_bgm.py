"""BGM generation adapters for AI Video Factory International."""

from __future__ import annotations

import random
import subprocess
from pathlib import Path

from modules.utils import get_ffmpeg, log


class BuiltinBGM:
    """Pick from bundled background music assets and fit them to duration."""

    def generate(self, prompt: str, duration: float, output_path: str, config: dict) -> str:
        asset_dir = Path(__file__).resolve().parent.parent / "assets" / "bgm"
        candidates = sorted(asset_dir.glob("*.wav"))
        if not candidates:
            raise RuntimeError(f"No built-in BGM files found in {asset_dir}")
        prompt_lower = prompt.lower()
        ranked = [path for path in candidates if any(token in path.stem.lower() for token in prompt_lower.split())]
        source = ranked[0] if ranked else random.choice(candidates)
        return _loop_audio(str(source), duration, output_path, config)


class ACEStepBGM:
    """Fallback adapter for local ACE-Step workflows."""

    def generate(self, prompt: str, duration: float, output_path: str, config: dict) -> str:
        log("CloudBGM", "ACE-Step integration not configured, falling back to built-in pack", "WARN")
        return BuiltinBGM().generate(prompt, duration, output_path, config)


class CustomBGM:
    """Use a user-provided local audio file."""

    def generate(self, input_path: str, duration: float, output_path: str, config: dict) -> str:
        if not input_path or not Path(input_path).exists():
            raise RuntimeError("Custom BGM path does not exist.")
        return _loop_audio(input_path, duration, output_path, config)


def _loop_audio(input_path: str, duration: float, output_path: str, config: dict) -> str:
    ffmpeg = get_ffmpeg(config)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-stream_loop",
        "-1",
        "-i",
        input_path,
        "-t",
        f"{max(duration, 1):.2f}",
        "-ar",
        "48000",
        "-ac",
        "2",
        output_path,
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return output_path


def generate_bgm(prompt: str, duration: float, output_path: str, config: dict) -> str:
    bgm_cfg = config.get("bgm", {})
    engine = bgm_cfg.get("engine", "builtin").lower()
    log("CloudBGM", f"Generating BGM via {engine} -> {Path(output_path).name}")
    if engine == "builtin":
        return BuiltinBGM().generate(prompt, duration, output_path, config)
    if engine == "ace-step":
        return ACEStepBGM().generate(prompt, duration, output_path, config)
    if engine == "custom":
        return CustomBGM().generate(bgm_cfg.get("custom_bgm_path", ""), duration, output_path, config)
    raise RuntimeError(f"Unsupported international BGM engine: {engine}")
