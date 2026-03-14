"""Cloud image generation adapters for AI Video Factory International."""

from __future__ import annotations

import base64
from pathlib import Path

import requests

from modules.utils import log

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None


def _save_bytes(output_path: str, content: bytes) -> str:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return str(path)


def _download_to_path(url: str, output_path: str) -> str:
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    return _save_bytes(output_path, response.content)


class OpenAICompatImageGen:
    """OpenAI-compatible image generation for OpenAI, Together, Fireworks, and custom URLs."""

    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        if OpenAI is None:
            raise RuntimeError("openai is required. Install with: pip install openai")
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model

    def generate(self, prompt: str, output_path: str, size: str = "1024x1024") -> str:
        response = self.client.images.generate(model=self.model, prompt=prompt, size=size)
        item = response.data[0]
        if getattr(item, "b64_json", None):
            return _save_bytes(output_path, base64.b64decode(item.b64_json))
        if getattr(item, "url", None):
            return _download_to_path(item.url, output_path)
        raise RuntimeError("Image response did not include b64_json or url.")


class GeminiImageGen:
    """Gemini image adapter via google-generativeai."""

    def __init__(self, api_key: str, model: str = "gemini-2.0-flash-preview-image-generation") -> None:
        try:
            import google.generativeai as genai
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("google-generativeai is required. Install with: pip install google-generativeai") from exc
        genai.configure(api_key=api_key)
        self.genai = genai
        self.model = model

    def generate(self, prompt: str, output_path: str, size: str = "1024x1024") -> str:
        model = self.genai.GenerativeModel(self.model)
        response = model.generate_content(prompt)
        for candidate in getattr(response, "candidates", []):
            for part in getattr(candidate.content, "parts", []):
                data = getattr(part, "inline_data", None)
                if data and getattr(data, "data", None):
                    return _save_bytes(output_path, data.data)
        raise RuntimeError("Gemini did not return inline image data.")


class ReplicateImageGen:
    """Replicate image adapter."""

    def __init__(self, api_key: str, model: str = "black-forest-labs/flux-schnell") -> None:
        try:
            import replicate
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("replicate is required. Install with: pip install replicate") from exc
        self.replicate = replicate
        self.api_key = api_key
        self.model = model

    def generate(self, prompt: str, output_path: str, size: str = "1024x1024") -> str:
        output = self.replicate.run(
            self.model,
            input={"prompt": prompt, "aspect_ratio": "16:9"},
            api_token=self.api_key,
        )
        if isinstance(output, list) and output:
            return _download_to_path(str(output[0]), output_path)
        raise RuntimeError("Replicate did not return an image URL.")


def generate_image(prompt: str, output_path: str, provider: str | None = None, config: dict | None = None, **kwargs) -> str:
    config = config or {}
    image_cfg = config.get("image", {})
    provider_name = (provider or image_cfg.get("cloud_provider") or image_cfg.get("backend", "")).lower()
    size = kwargs.get("size", "1024x1024")

    if provider_name in {"openai", "together", "fireworks", "custom"}:
        base_url = image_cfg.get("cloud_base_url") or {
            "openai": "https://api.openai.com/v1",
            "together": "https://api.together.xyz/v1",
            "fireworks": "https://api.fireworks.ai/inference/v1",
        }.get(provider_name, image_cfg.get("cloud_base_url"))
        model = image_cfg.get("cloud_model") or "gpt-image-1"
        adapter = OpenAICompatImageGen(base_url=base_url, api_key=image_cfg.get("cloud_api_key", ""), model=model)
    elif provider_name == "gemini":
        adapter = GeminiImageGen(api_key=image_cfg.get("cloud_api_key", ""), model=image_cfg.get("cloud_model") or "gemini-2.0-flash-preview-image-generation")
    elif provider_name == "replicate":
        adapter = ReplicateImageGen(api_key=image_cfg.get("cloud_api_key", ""), model=image_cfg.get("cloud_model") or "black-forest-labs/flux-schnell")
    else:
        raise RuntimeError(f"Unsupported international image provider: {provider_name}")

    log("CloudImage", f"Generating image via {provider_name} -> {Path(output_path).name}")
    return adapter.generate(prompt, output_path, size=size)
