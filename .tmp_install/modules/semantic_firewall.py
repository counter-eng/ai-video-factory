# -*- coding: utf-8 -*-
"""
modules/semantic_firewall.py - Semantic Firewall
Content safety filtering + global sensitive keyword blocking
"""

import re
from modules.utils import load_config, log

# ============================================================
# Global safety filter (shared across all workflows)
# ============================================================

BANNED_VISUAL = [
    r"naked", r"nude", r"sex", r"porn", r"nsfw",
    r"breast", r"nipple", r"vagina", r"penis", r"lingerie",
    r"blood", r"gore", r"kill", r"mutilated", r"corpse",
]

def scrub_prompt(text):
    """Scrub sensitive words from image generation prompts"""
    for p in BANNED_VISUAL:
        text = re.sub(p, "complex structural details", text, flags=re.IGNORECASE)
    return text


# ============================================================
# Phantom protocol (cyber-sanitization)
# ============================================================

def phantom_sanitize(text):
    """Replace real person/company names with cyber aliases"""
    config = load_config()
    mapping = config.get("phantom_names", {})
    for real, phantom in mapping.items():
        text = re.sub(re.escape(real), phantom, text, flags=re.IGNORECASE)
    return text


# ============================================================
# Semantic firewall: hard block detection
# ============================================================

def firewall_check(text):
    """
    Check if text triggers the semantic firewall。

    Returns:
        (passed: bool, reason: str)
        passed=True -> safe, can proceed
        passed=False -> blocked, reason explains why
    """
    config = load_config()
    fw = config.get("semantic_firewall", {})

    abort_keywords = fw.get("abort_keywords", [])
    text_lower = text.lower()

    for kw in abort_keywords:
        if kw.lower() in text_lower:
            return False, f"Triggered block keyword: '{kw}'"

    return True, "CLEAR"


def firewall_scan_scenes(scenes):
    """
    Scan entire scene list, check scene by scene。
    Returns (passed, failed_scenes) -- failed_scenes is a list of blocked scenes.
    """
    failed = []
    for s in scenes:
        vo = s.get("vo", "")
        prompt = s.get("flux_prompt", "")
        combined = f"{vo} {prompt}"

        passed, reason = firewall_check(combined)
        if not passed:
            failed.append({
                "scene_id": s.get("scene_id"),
                "reason": reason,
                "content_preview": combined[:80]
            })

    if failed:
        for f in failed:
            log("Firewall", f"Scene {f['scene_id']} blocked: {f['reason']}", "ABORT")
        return False, failed

    log("Firewall", f"All {len(scenes)} scenes passed safety check", "OK")
    return True, []


def firewall_check_topic(topic):
    """
    Perform firewall check at topic input stage。
    Intercept earlier than scene-level checks, saving API calls.
    """
    passed, reason = firewall_check(topic)
    if not passed:
        log("Firewall", f"Topic blocked: {reason}", "ABORT")
        print(f"\n  🛑 Semantic Firewall blocked: {reason}")
        print("  This topic may trigger platform policy restrictions, aborted。")
        print("  Suggest using safe topics (supply chains, chip physics, quantum computing, etc.)")
        return False
    return True
