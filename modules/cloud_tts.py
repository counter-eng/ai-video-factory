"""Cloud and local TTS adapters for AI Video Factory International."""

from __future__ import annotations

import asyncio
from pathlib import Path

import requests

from modules.utils import log


class EdgeTTSEngine:
    """Edge-TTS adapter."""

    async def generate(self, text: str, voice: str, output_path: str) -> str:
        try:
            import edge_tts
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("edge-tts is required. Install with: pip install edge-tts") from exc
        communicator = edge_tts.Communicate(text=text, voice=voice)
        await communicator.save(output_path)
        return output_path


class CosyVoiceEngine:
    """Local CosyVoice adapter via gradio_client."""

    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint

    def generate(self, text: str, output_path: str) -> str:
        try:
            from gradio_client import Client
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("gradio_client is required. Install with: pip install gradio_client") from exc
        client = Client(self.endpoint)
        result = client.predict(text, api_name="/predict")
        Path(output_path).write_bytes(Path(result).read_bytes())
        return output_path


class CustomTTSEngine:
    """Custom REST TTS adapter."""

    def __init__(self, endpoint: str, api_key: str = "") -> None:
        self.endpoint = endpoint
        self.api_key = api_key

    def generate(self, text: str, voice: str, output_path: str) -> str:
        response = requests.post(
            self.endpoint,
            headers={"Authorization": f"Bearer {self.api_key}"} if self.api_key else {},
            json={"text": text, "voice": voice},
            timeout=120,
        )
        response.raise_for_status()
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
        return str(path)


def generate_speech(text: str, scene: dict, output_path: str, config: dict, engine: str | None = None) -> str:
    tts_cfg = config.get("tts", {})
    engine_name = (engine or tts_cfg.get("engine", "edge-tts")).lower()
    voice = scene.get("voice_name") or tts_cfg.get("narrator_voice") or tts_cfg.get("narrator_voice_en") or "en-US-GuyNeural"
    log("CloudTTS", f"Generating speech via {engine_name} -> {Path(output_path).name}")
    if engine_name == "edge-tts":
        return asyncio.run(EdgeTTSEngine().generate(text, voice, output_path))
    if engine_name == "cosyvoice":
        endpoint = config.get("api", {}).get("cosyvoice_url") or tts_cfg.get("cosyvoice_url", "http://127.0.0.1:8000/")
        return CosyVoiceEngine(endpoint).generate(text, output_path)
    if engine_name == "custom":
        endpoint = tts_cfg.get("custom_tts_endpoint")
        if not endpoint:
            raise RuntimeError("Set tts.custom_tts_endpoint for the custom TTS engine.")
        return CustomTTSEngine(endpoint, api_key=tts_cfg.get("cloud_tts_api_key", "")).generate(text, voice, output_path)
    raise RuntimeError(f"Unsupported international TTS engine: {engine_name}")
