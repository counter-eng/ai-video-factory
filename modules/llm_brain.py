"""
llm_brain.py — Lightweight LLM interface for ai-video-factory.

Supports any OpenAI-compatible API: Ollama, LM Studio, vLLM, OpenAI, etc.
Default endpoint is Ollama at http://localhost:11434/v1.

Replaces the monolithic gemini_brain.py with a slim, local-first design.
"""

import json
import logging
import os
import re
import time

import requests

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Core LLM call
# ---------------------------------------------------------------------------

def _call_llm(prompt: str, config: dict, task: str = "general") -> str:
    """
    Send a prompt to an OpenAI-compatible chat completions endpoint.

    Args:
        prompt:  The user message to send.
        config:  Full project config dict (reads config["llm"]).
        task:    Label for logging purposes (e.g. "script", "bgm").

    Returns:
        The assistant's text response.

    Raises:
        RuntimeError: After all retry attempts are exhausted.
    """
    llm_cfg = config.get("llm", {})

    # Environment variables override config file
    base_url = os.getenv("OPENAI_BASE_URL",
                         llm_cfg.get("base_url", "http://localhost:11434/v1"))
    api_key = os.getenv("OPENAI_API_KEY",
                        llm_cfg.get("api_key", ""))
    model = llm_cfg.get("model", "llama3")
    max_tokens = llm_cfg.get("max_tokens", 4096)
    temperature = llm_cfg.get("temperature", 0.7)

    url = f"{base_url.rstrip('/')}/chat/completions"

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    max_retries = 3
    for attempt in range(1, max_retries + 1):
        try:
            logger.info("[%s] LLM call attempt %d/%d  model=%s",
                        task, attempt, max_retries, model)
            resp = requests.post(url, headers=headers, json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"]
            logger.info("[%s] LLM response received (%d chars)", task, len(text))
            return text

        except (requests.RequestException, KeyError, IndexError) as exc:
            logger.warning("[%s] Attempt %d failed: %s", task, attempt, exc)
            if attempt == max_retries:
                raise RuntimeError(
                    f"LLM call failed after {max_retries} attempts: {exc}"
                ) from exc
            # Exponential backoff: 2s, 4s
            time.sleep(2 ** attempt)

    # Should never reach here, but satisfy type checkers
    raise RuntimeError("LLM call failed unexpectedly")


# ---------------------------------------------------------------------------
# Audio pacing evaluation (simplified for local-first usage)
# ---------------------------------------------------------------------------

def evaluate_audio_pacing(audio_path: str, language: str = "en") -> float:
    """
    Evaluate whether generated audio needs speed adjustment.

    Returns a speed multiplier (1.0 = no change).

    NOTE: This is a stub that always returns 1.0. A cloud deployment could
    send the audio file to a multimodal LLM (e.g. GPT-4o, Gemini) for
    real pacing analysis. For local-only setups, TTS engines typically
    produce acceptable pacing out of the box.
    """
    logger.debug("evaluate_audio_pacing called for %s (lang=%s) — returning 1.0",
                 audio_path, language)
    return 1.0


# ---------------------------------------------------------------------------
# BGM prompt generation (pure heuristic, no LLM call)
# ---------------------------------------------------------------------------

# Keyword banks for emotion detection
_EMOTION_KEYWORDS = {
    "tense":    ["danger", "threat", "war", "crisis", "attack", "conflict",
                 "destroy", "collapse", "fear", "urgent", "alert", "risk"],
    "epic":     ["massive", "revolution", "transform", "power", "dominate",
                 "breakthrough", "monumental", "incredible", "unstoppable"],
    "calm":     ["peace", "gentle", "serene", "quiet", "slow", "drift",
                 "float", "rest", "soft", "still", "tranquil"],
    "dark":     ["shadow", "hidden", "secret", "corrupt", "sinister",
                 "eerie", "mysterious", "unknown", "haunting"],
    "hopeful":  ["hope", "future", "dream", "build", "grow", "light",
                 "sunrise", "new", "emerge", "possibility", "progress"],
    "curious":  ["question", "wonder", "puzzle", "strange", "odd",
                 "discover", "explore", "how", "why", "mystery"],
}

_MOOD_TO_MUSIC = {
    "tense":    "tense orchestral underscore, driving percussion, suspenseful atmosphere",
    "epic":     "epic cinematic orchestra, powerful brass, soaring strings",
    "calm":     "gentle ambient piano, soft pads, peaceful atmosphere",
    "dark":     "dark ambient drone, minor key, eerie textures",
    "hopeful":  "uplifting ambient, warm synth pads, optimistic melody",
    "curious":  "quirky electronic, playful plucks, light percussion",
}

_DEFAULT_MUSIC = "ambient electronic, cinematic underscore, neutral mood"


def generate_bgm_prompt(scenes: list, config: dict) -> str:
    """
    Generate a BGM description string from scene data using keyword heuristics.

    Args:
        scenes: List of scene dicts. Each may contain keys like
                'narration', 'description', 'emotion', 'text', etc.
        config: Project config (unused for now, reserved for future options).

    Returns:
        A short music description string suitable for a music generation API.
    """
    if not scenes:
        return _DEFAULT_MUSIC

    # Collect all text from scenes
    blob = ""
    for scene in scenes:
        for key in ("narration", "description", "emotion", "text", "voiceover"):
            val = scene.get(key, "")
            if isinstance(val, str):
                blob += " " + val

    blob_lower = blob.lower()

    # Score each mood
    scores: dict[str, int] = {}
    for mood, keywords in _EMOTION_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in blob_lower)
        if score > 0:
            scores[mood] = score

    if not scores:
        return _DEFAULT_MUSIC

    # Pick top mood, blend with runner-up if close
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    primary = ranked[0][0]
    result = _MOOD_TO_MUSIC[primary]

    if len(ranked) >= 2 and ranked[1][1] >= ranked[0][1] * 0.6:
        secondary = ranked[1][0]
        # Append a hint of the secondary mood
        result += f", hints of {secondary} undertones"

    logger.info("BGM heuristic: scores=%s → %s", scores, result)
    return result


# ---------------------------------------------------------------------------
# JSON parsing helper
# ---------------------------------------------------------------------------

def _safe_json_loads(raw: str) -> dict | list | None:
    """
    Best-effort JSON extraction from LLM output.

    Handles common issues:
    - Markdown code fences (```json ... ```)
    - Leading/trailing garbage text around JSON
    - Single trailing commas before closing braces/brackets

    Returns:
        Parsed JSON (dict or list), or None if parsing fails entirely.
    """
    if not raw or not raw.strip():
        return None

    text = raw.strip()

    # Strip markdown code fences
    text = re.sub(r"^```(?:json)?\s*\n?", "", text)
    text = re.sub(r"\n?```\s*$", "", text)
    text = text.strip()

    # Attempt direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try to extract the first JSON object or array
    for start_char, end_char in [("{", "}"), ("[", "]")]:
        start = text.find(start_char)
        if start == -1:
            continue
        # Find matching close by scanning from the end
        end = text.rfind(end_char)
        if end <= start:
            continue
        candidate = text[start : end + 1]

        # Remove trailing commas before } or ]
        candidate = re.sub(r",\s*([}\]])", r"\1", candidate)

        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue

    logger.warning("_safe_json_loads: failed to parse response (%d chars)", len(raw))
    return None
