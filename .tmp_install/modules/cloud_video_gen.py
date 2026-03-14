"""Cloud video generation adapters for AI Video Factory International."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import requests

from modules.utils import get_ffmpeg, log


def _download_to_path(url: str, output_path: str) -> str:
    response = requests.get(url, timeout=300)
    response.raise_for_status()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)
    return str(path)


class KenBurnsVideoGen:
    """Local Ken Burns fallback using ffmpeg zoompan."""

    def generate(self, image_path: str, duration: float, output_path: str, config: dict) -> str:
        ffmpeg = get_ffmpeg(config)
        fps = int(config.get("video", {}).get("fps", 24))
        frames = max(int(duration * fps), fps * 3)
        cmd = [
            ffmpeg,
            "-y",
            "-loop",
            "1",
            "-i",
            image_path,
            "-vf",
            f"zoompan=z='min(zoom+0.0008,1.15)':d={frames}:s=1920x1080",
            "-t",
            f"{duration:.2f}",
            "-r",
            str(fps),
            "-pix_fmt",
            "yuv420p",
            output_path,
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        return output_path


class FALVideoGen:
    """Generic fal.ai adapter using custom endpoints."""

    def generate(self, image_path: str, motion_hint: str, duration: float, output_path: str, config: dict) -> str:
        video_cfg = config.get("video", {})
        endpoint = video_cfg.get("cloud_video_endpoint")
        api_key = video_cfg.get("cloud_video_api_key", "")
        if not endpoint:
            raise RuntimeError("Set video.cloud_video_endpoint for FAL.ai generation.")
        with open(image_path, "rb") as handle:
            response = requests.post(
                endpoint,
                headers={"Authorization": f"Key {api_key}"},
                files={"image": handle},
                data={"prompt": motion_hint, "duration": duration},
                timeout=300,
            )
        response.raise_for_status()
        payload = response.json()
        download_url = payload.get("video", {}).get("url") or payload.get("url")
        if not download_url:
            raise RuntimeError(f"FAL.ai response missing download URL: {json.dumps(payload)[:300]}")
        return _download_to_path(download_url, output_path)


class ReplicateVideoGen:
    """Replicate video adapter."""

    def __init__(self, api_key: str, model: str = "kwaivgi/kling-v1.6-standard") -> None:
        try:
            import replicate
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("replicate is required. Install with: pip install replicate") from exc
        self.replicate = replicate
        self.api_key = api_key
        self.model = model

    def generate(self, image_path: str, motion_hint: str, duration: float, output_path: str) -> str:
        with open(image_path, "rb") as handle:
            output = self.replicate.run(
                self.model,
                input={"image": handle, "prompt": motion_hint, "duration": int(duration)},
                api_token=self.api_key,
            )
        if isinstance(output, list) and output:
            return _download_to_path(str(output[0]), output_path)
        raise RuntimeError("Replicate did not return a video URL.")


class RunwayVideoGen:
    """RunwayML async polling adapter."""

    def generate(self, image_path: str, motion_hint: str, duration: float, output_path: str, config: dict) -> str:
        video_cfg = config.get("video", {})
        endpoint = video_cfg.get("cloud_video_endpoint")
        api_key = video_cfg.get("cloud_video_api_key", "")
        if not endpoint:
            raise RuntimeError("Set video.cloud_video_endpoint for Runway generation.")
        with open(image_path, "rb") as handle:
            response = requests.post(
                endpoint,
                headers={"Authorization": f"Bearer {api_key}"},
                files={"image": handle},
                data={"prompt": motion_hint, "duration": duration},
                timeout=120,
            )
        response.raise_for_status()
        payload = response.json()
        status_url = payload.get("status_url") or payload.get("id")
        if not status_url:
            raise RuntimeError("Runway response missing status URL.")
        if not str(status_url).startswith("http"):
            status_url = endpoint.rstrip("/") + "/" + str(status_url)
        for _ in range(60):
            status = requests.get(status_url, headers={"Authorization": f"Bearer {api_key}"}, timeout=60)
            status.raise_for_status()
            data = status.json()
            if data.get("status") in {"succeeded", "completed"}:
                download_url = data.get("output", {}).get("url") or data.get("url")
                if not download_url:
                    raise RuntimeError("Runway completed without a video URL.")
                return _download_to_path(download_url, output_path)
            if data.get("status") in {"failed", "error"}:
                raise RuntimeError(f"Runway failed: {json.dumps(data)[:300]}")
            time.sleep(10)
        raise RuntimeError("Runway timed out while polling video status.")


def generate_video(image_path: str, motion_hint: str, duration: float, output_path: str, provider: str | None = None, config: dict | None = None) -> str:
    config = config or {}
    provider_name = (provider or config.get("video", {}).get("img2vid_backend", "ken_burns")).lower()
    log("CloudVideo", f"Generating video via {provider_name} -> {Path(output_path).name}")
    if provider_name == "ken_burns":
        adapter = KenBurnsVideoGen()
        return adapter.generate(image_path, duration, output_path, config)
    if provider_name == "fal":
        return FALVideoGen().generate(image_path, motion_hint, duration, output_path, config)
    if provider_name == "replicate":
        adapter = ReplicateVideoGen(
            api_key=config.get("video", {}).get("cloud_video_api_key", ""),
            model=config.get("video", {}).get("cloud_video_model") or "kwaivgi/kling-v1.6-standard",
        )
        return adapter.generate(image_path, motion_hint, duration, output_path)
    if provider_name == "runway":
        return RunwayVideoGen().generate(image_path, motion_hint, duration, output_path, config)
    raise RuntimeError(f"Unsupported international video provider: {provider_name}")
