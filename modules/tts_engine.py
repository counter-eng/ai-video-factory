# -*- coding: utf-8 -*-
"""modules/tts_engine.py - Edge-TTS + CosyVoice dual-engine TTS"""
import os, re, asyncio, subprocess, tempfile, time as _time
from pathlib import Path
from modules.utils import load_config, log

FACTORY_ROOT = str(Path(__file__).resolve().parent.parent)

# ── Defensive cleanup: strip character name prefix from VO ──
_SPEAKER_RE = re.compile(
    r'^[\u4e00-\u9fff\w·]+\s*[：:]\s*',   # "Character:" / "Jack:" etc.
)

def _strip_speaker_label(text: str) -> str:
    """Strip 'CharacterName:' prefix to prevent TTS from reading character names"""
    return _SPEAKER_RE.sub('', text.strip())

_vb_cache = None
_cosyvoice_dead = False   # Circuit breaker: skip all CosyVoice calls after CUDA crash
_cosyvoice_restart_count = 0  # Session restart count (prevent infinite restarts)
_COSYVOICE_MAX_RESTARTS = 2  # Max 2 automatic restarts

def _restart_cosyvoice():
    """Auto-restart CosyVoice after CUDA crash, reset circuit breaker。

    Flow: Kill old process -> start new process -> wait for HTTP ready -> reset breaker
    Returns: True=restart succeeded, False=gave up
    """
    global _cosyvoice_dead, _cosyvoice_restart_count
    if _cosyvoice_restart_count >= _COSYVOICE_MAX_RESTARTS:
        log("TTS", f"CosyVoice restarted {_cosyvoice_restart_count} times, no more attempts", "ERROR")
        return False

    log("TTS", "Trying to auto-restart CosyVoice...", "WARN")

    # 1. Kill old process occupying port 8000
    try:
        # Found PID
        result = subprocess.run(
            ["netstat", "-ano"], capture_output=True, text=True, timeout=10
        )
        target_pids = set()
        for line in result.stdout.splitlines():
            if ":8000" in line and "LISTENING" in line:
                parts = line.strip().split()
                if parts:
                    target_pids.add(parts[-1])
        for pid in target_pids:
            try:
                subprocess.run(["taskkill", "/F", "/PID", pid],
                             capture_output=True, timeout=10)
                log("TTS", f"Killed old CosyVoice process PID={pid}", "OK")
            except Exception:
                pass
    except Exception as e:
        log("TTS", f"Failed to kill old process: {e}", "WARN")

    # Wait for process to release port
    _time.sleep(5)

    # 2. Start new process (background, non-blocking)
    bat_path = str(Path(FACTORY_ROOT).parent / "CosyVoice" / "start_cosyvoice.bat")
    if not os.path.exists(bat_path):
        log("TTS", f"CosyVoice start script not found: {bat_path}", "ERROR")
        return False

    try:
        subprocess.Popen(
            ["cmd", "/c", "start", "/min", "", bat_path],
            cwd=str(Path(FACTORY_ROOT).parent / "CosyVoice"),
            creationflags=subprocess.CREATE_NEW_CONSOLE
        )
        log("TTS", "CosyVoice start command issued, waiting for service ready...", "OK")
    except Exception as e:
        log("TTS", f"Failed to start CosyVoice: {e}", "ERROR")
        return False

    # 3. Wait for HTTP ready (up to 120 seconds)
    import requests
    config = load_config()
    url = config["api"]["cosyvoice_url"]
    for i in range(24):  # 24 x 5s = 120s
        _time.sleep(5)
        try:
            resp = requests.get(url, timeout=3,
                              proxies={"http": None, "https": None})
            if resp.status_code == 200:
                log("TTS", f"CosyVoice restarted successfully (waited {(i+1)*5}s)", "OK")
                _cosyvoice_dead = False
                _cosyvoice_restart_count += 1
                return True
        except Exception:
            pass
        if i % 4 == 3:
            log("TTS", f"CosyVoice not ready yet, continuing wait... ({(i+1)*5}s)", "WARN")

    log("TTS", "CosyVoice 120s not ready within timeout, giving up", "ERROR")
    _cosyvoice_restart_count += 1
    return False

# ============================================================
# CosyVoice lifecycle management (single-GPU shared mode)
# ============================================================

def ensure_cosyvoice_ready():
    """Call before TTS phase: free ComfyUI VRAM -> start CosyVoice -> wait for ready。

    Flow:
    1. Check if CosyVoice is already online, return if so
    2. POST ComfyUI /free to release GPU VRAM
    3. Start CosyVoice BAT (GPU0 shared mode)
    4. Poll HTTP up to 120s

    Returns: True=ready, False=failed (caller should fallback to Edge-TTS)
    """
    import requests
    config = load_config()
    cosy_url = config["api"]["cosyvoice_url"]
    comfy_url = config["api"]["comfyui_url"]

    # 1. Already online? Return directly
    try:
        resp = requests.get(cosy_url, timeout=3,
                           proxies={"http": None, "https": None})
        if resp.status_code == 200:
            log("TTS", "CosyVoice already online, skip startup", "OK")
            return True
    except Exception:
        pass

    # 2. Ask ComfyUI to free VRAM (keep process alive, only unload models)
    try:
        r = requests.post(
            comfy_url + "/free",
            json={"unload_models": True, "free_memory": True},
            timeout=10, proxies={"http": None, "https": None}
        )
        if r.status_code == 200:
            log("TTS", "ComfyUI VRAM freed", "OK")
        else:
            log("TTS", f"ComfyUI /free returned {r.status_code}，continuing startup", "WARN")
    except Exception as e:
        log("TTS", f"ComfyUI /free failed: {e}（ComfyUI may not be running), continuing startup", "WARN")

    _time.sleep(2)  # Wait for VRAM to actually free

    # 3. Start CosyVoice
    bat_path = str(Path(FACTORY_ROOT).parent / "CosyVoice" / "start_cosyvoice.bat")
    if not os.path.exists(bat_path):
        log("TTS", f"CosyVoice start script not found: {bat_path}", "ERROR")
        return False

    try:
        subprocess.Popen(
            ["cmd", "/c", "start", "/min", "", bat_path],
            cwd=str(Path(FACTORY_ROOT).parent / "CosyVoice"),
            creationflags=subprocess.CREATE_NEW_CONSOLE
        )
        log("TTS", "CosyVoice start command issued, waiting for service ready...", "OK")
    except Exception as e:
        log("TTS", f"Failed to start CosyVoice: {e}", "ERROR")
        return False

    # 4. Wait for HTTP ready (up to 120s)
    for i in range(24):  # 24 x 5s = 120s
        _time.sleep(5)
        try:
            resp = requests.get(cosy_url, timeout=3,
                               proxies={"http": None, "https": None})
            if resp.status_code == 200:
                log("TTS", f"CosyVoice started successfully (waited {(i+1)*5}s)", "OK")
                return True
        except Exception:
            pass
        if i % 4 == 3:
            log("TTS", f"CosyVoice not ready yet, continuing wait... ({(i+1)*5}s)", "WARN")

    log("TTS", "CosyVoice 120s not ready within timeout, TTS will fall back to Edge-TTS", "ERROR")
    return False


def shutdown_cosyvoice():
    """Call after TTS phase: kill CosyVoice to free GPU VRAM for ComfyUI。

    Flow: netstat find PID on port 8000 -> taskkill -> wait for release -> reset circuit breaker
    """
    global _cosyvoice_dead, _cosyvoice_restart_count

    # Find LISTENING processes on port 8000
    killed = False
    try:
        result = subprocess.run(
            ["netstat", "-ano"], capture_output=True, text=True, timeout=10
        )
        target_pids = set()
        for line in result.stdout.splitlines():
            if ":8000" in line and "LISTENING" in line:
                parts = line.strip().split()
                if parts:
                    target_pids.add(parts[-1])
        for pid in target_pids:
            try:
                subprocess.run(["taskkill", "/F", "/PID", pid],
                             capture_output=True, timeout=10)
                log("TTS", f"CosyVoice process killed PID={pid}", "OK")
                killed = True
            except Exception:
                pass
    except Exception as e:
        log("TTS", f"Failed to close CosyVoice: {e}", "WARN")

    if killed:
        _time.sleep(5)  # Wait for VRAM to actually free
        log("TTS", "CosyVoice closed, GPU VRAM returned", "OK")
    else:
        log("TTS", "No CosyVoice process found (may have exited)", "WARN")

    # Reset circuit breaker for clean startup on next ensure call
    _cosyvoice_dead = False
    _cosyvoice_restart_count = 0


# ── Traditional -> Simplified Chinese conversion：CosyVoice trained primarily on Simplified Chinese, Traditional characters cause pronunciation issues ──
_t2s_converter = None
# High-frequency Traditional->Simplified mapping (hardcoded fallback when opencc unavailable)
_T2S_FALLBACK = str.maketrans(
    "這說對會個時從點來學與進還過機數讓開關電場認識體無導計選問題點種層製動術後請經應該實於頭結構設備開發環運質輸網標準備線際節調連認單報號強練總區戰軍觀車廠農廣聯衛書達視處義護資當價證響飛歡藝養議燈燒營額積鍵穩織職壓濟範輛險織證圖鑄鎮鑰類頻顯難預騎驗驅體龍參雲與勝專場測遠選車輕點領預額飽齊數變幾訊負電雜隻雲離頭隨雞類顯騎驗體頻這還義數對設場問過認選軍積開報電質準點進動環務國書導號標強練結調離標計說際選讓際節點開時連單區經應實從發給問關體認識導設響價",
    "这说对会个时从点来学与进还过机数让开关电场认识体无导计选问题点种层制动术后请经应该实于head结构设备开发环运质输网标准备线际节调连认单报号强练总区战军观车厂农广联卫书达视处义护资当价证响飞欢艺养议灯烧营额积键稳织职压济范辆险织证图铸镇钥类频显难预骑验驱体龙参云与胜专场测远选车轻点领预额饱齐数变几讯负电杂只云离head随鸡类显骑验体频这还义数对设场问过认选军积开报电质准点进动环务国书导号标强练结调离标计说际选让际节点开时连单区经应实从发给问关体认识导设响价"
)
def _to_simplified(text: str) -> str:
    """Traditional -> Simplified Chinese (CosyVoice compat). Prefer opencc, fallback to frequency mapping table."""
    global _t2s_converter
    try:
        if _t2s_converter is None:
            import opencc
            _t2s_converter = opencc.OpenCC('t2s')
        result = _t2s_converter.convert(text)
        return result
    except Exception as e:
        log("TTS", f"opencc T2S failed({e})，using fallback mapping table", "WARN")
        return text.translate(_T2S_FALLBACK)


# ============================================================
# Edge-TTS Voice Palette (dynamic discovery + known voice descriptions)
# ============================================================
# Dynamically fetch available voices via edge_tts.list_voices()
# Known voices have human-annotated traits, unknown voices get auto-generated descriptions

VOICE_TRAITS = {
    # ── zh-CN ──
    "zh-CN-YunjianNeural":  "Mature authoritative, deep baritone, suits general/strict father/leader/middle-aged male",
    "zh-CN-YunxiNeural":    "Young bright, warm tenor, suits male lead/scholar/youth/warm guy",
    "zh-CN-YunxiaNeural":   "Boy voice, young and high, suits boy/child/young supporting role",
    "zh-CN-YunyangNeural":  "Standard broadcast tone, steady professional, suits narrator/formal/intellectual",
    "zh-CN-XiaoxiaoNeural": "Warm and friendly, natural and gentle, suits female lead/sister/gentle roles",
    "zh-CN-XiaoyiNeural":   "Lively and crisp, mid-high, suits best friend/reporter/capable woman/female antagonist",
    # ── en-US ──
    "en-US-GuyNeural":      "warm mature mid-range, protagonist/father/professional",
    "en-US-DavisNeural":    "young friendly mid-high, young lead/student/casual",
    "en-US-TonyNeural":     "authoritative deep low, villain/commander/powerful",
    "en-US-JasonNeural":    "calm steady mid, intellectual/advisor/analytical",
    "en-US-BrandonNeural":  "energetic bright, young man/soldier/action",
    "en-US-JennyNeural":    "warm professional mid, female lead/narrator/mature",
    "en-US-AriaNeural":     "expressive lively mid-high, young woman/energetic",
    "en-US-SaraNeural":     "gentle soft high, gentle character/innocent/sweet",
    "en-US-NancyNeural":    "mature authoritative, mother/boss/sophisticated",
    "en-US-RogerNeural":    "deep authoritative, narrator/documentary/commanding",
    "en-US-AndrewNeural":   "warm conversational, storytelling/friendly",
    "en-US-EmmaNeural":     "clear bright, young professional/reporter",
}

_palette_cache = {}  # locale_prefix → {"male": [...], "female": [...]}


async def probe_edge_palette(language="zh"):
    """Dynamically discover available Edge-TTS voices, return gender-separated palette

    1. Call edge_tts.list_voices() to get actually available list
    2. Filter by locale (zh-CN / en-US)
    3. Merge known trait descriptions
    Returns: {"male": [{"voice": "...", "traits": "..."}, ...], "female": [...]}
    """
    locale = "zh-CN" if language.startswith("zh") else "en-US"
    if locale in _palette_cache:
        return _palette_cache[locale]

    import edge_tts
    try:
        all_voices = await edge_tts.list_voices()
    except Exception as e:
        log("TTS", f"list_voices failed: {e}", "ERROR")
        return {"male": [], "female": []}

    result = {"male": [], "female": []}
    for v in all_voices:
        if v.get("Locale") != locale:
            continue
        short = v["ShortName"]
        gender = "female" if v["Gender"] == "Female" else "male"
        # Merge known traits, auto-generate for unknown
        traits = VOICE_TRAITS.get(short, f"{short.split('-')[-1].replace('Neural','')}, {gender} voice")
        result[gender].append({"voice": short, "traits": traits})

    m_count = len(result["male"])
    f_count = len(result["female"])
    names = [e["voice"].split("-")[-1] for g in ("male","female") for e in result[g]]
    log("TTS", f"Edge-TTS palette ({locale}): {m_count}male + {f_count}female [{', '.join(names)}]", "OK")
    _palette_cache[locale] = result
    return result


def get_edge_palette_for_matching(available_palette, narrator_voice=""):
    """Format available palette into description text for Gemini matching, excluding narrator voices to avoid conflicts"""
    lines = []
    for gender in ("male", "female"):
        gender_label = "male" if gender == "male" else "female"
        for entry in available_palette.get(gender, []):
            if entry["voice"] == narrator_voice:
                continue  # Narrator voice excluded from character assignment
            lines.append(f"- {entry['voice']} [{gender_label}]: {entry['traits']}")
    return "\n".join(lines)


# ============================================================
# CosyVoice Voice Bank (WF2 dedicated)
# ============================================================

def _parse_voice_bank(vb_dir):
    global _vb_cache
    if _vb_cache is not None: return _vb_cache
    bank = {}; vb = Path(vb_dir)
    if not vb.exists(): return bank
    # -- Prefer manifest.json (precise transcription with punctuation) --
    import json as _json
    manifest = {}
    mf = vb / "manifest.json"
    if mf.exists():
        try:
            manifest = _json.loads(mf.read_text(encoding="utf-8"))
            log("TTS", f"Voice Bank manifest: {len(manifest)}  entries", "OK")
        except Exception as e:
            log("TTS", f"manifest.json parse failed: {e}", "WARN")
    for f in vb.glob("*.wav"):
        entry = manifest.get(f.name)
        if entry and entry.get("ref_text"):
            role = entry["role"]
            emo = entry["emotion"]
            ref = entry["ref_text"]
        else:
            parts = f.stem.split(" ", 2)
            if len(parts)>=3: role,emo,ref = parts[0].strip(),parts[1].strip(),parts[2].strip()
            elif len(parts)==2: role,emo,ref = parts[0].strip(),parts[1].strip(),f.stem
            else: role,emo,ref = f.stem,"neutral",f.stem
        bank[f"{role}_{emo}"] = {"role":role,"emotion":emo,"ref_text":ref,"wav_path":str(f)}
    _vb_cache = bank; log("TTS",f"Voice Bank: {len(bank)}  voice prints","OK"); return bank

def find_best_voice(voice_role, emotion_hint="neutral"):
    config = load_config(); bank = _parse_voice_bank(config["paths"]["voice_bank"])
    if not bank: return None
    exact = f"{voice_role}_{emotion_hint}"
    if exact in bank: return bank[exact]
    for k, v in bank.items():
        if v["role"] == voice_role and emotion_hint in v["emotion"]: return v
    for k, v in bank.items():
        if (voice_role in v["role"] or v["role"] in voice_role) and emotion_hint in v["emotion"]: return v
    for k, v in bank.items():
        if v["role"] == voice_role: return v
    for k, v in bank.items():
        if voice_role in v["role"] or v["role"] in voice_role: return v
    return None

def get_voice_roles():
    config = load_config()
    bank = _parse_voice_bank(config["paths"]["voice_bank"])
    roles = {}
    for key, entry in bank.items():
        role = entry["role"]
        if role not in roles: roles[role] = []
        roles[role].append(entry["emotion"])
    return roles


# ============================================================
# Audio Generation
# ============================================================

def _enhance_punctuation_pause(text):
    """Enhance pauses after Chinese periods/question/exclamation marks to prevent Edge-TTS run-on speech。
    Insert brief silence hints after sentence-ending punctuation so TTS engine produces noticeable pauses."""
    import re
    # Insert comma+space after period/question/exclamation before Chinese chars to enforce pause
    text = re.sub(r'([。！？])([^\s。！？，,\n])', r'\1，\2', text)
    return text


async def generate_narrator_audio(text, output_path, language="en"):
    if os.path.exists(output_path) and os.path.getsize(output_path)>1024:
        log("TTS",f"Already exists: {Path(output_path).name}","SKIP"); return output_path
    config = load_config(); tc = config["tts"]
    voice = tc["narrator_voice_en"] if language=="en" else tc.get("narrator_voice_zhtw", tc["narrator_voice_zh"]) if language=="zh-tw" else tc["narrator_voice_zh"]
    import edge_tts
    for a in range(3):
        try:
            tts_text = _enhance_punctuation_pause(text) if language not in ("en", "en-US") else text
            await edge_tts.Communicate("... "+tts_text, voice, rate=tc["narrator_rate"]).save(output_path)
            if os.path.exists(output_path) and os.path.getsize(output_path)>1024:
                log("TTS",f"Narration complete: {Path(output_path).name}","OK"); return output_path
        except Exception as e: log("TTS",f"Narration failed({a+1}/3): {e}","WARN"); await asyncio.sleep(2)
    return None


async def generate_edge_character_audio(text, output_path, voice_name, language="zh"):
    """Generate character dialogue with specified Edge-TTS voice"""
    if os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
        log("TTS", f"Already exists: {Path(output_path).name}", "SKIP"); return output_path
    import edge_tts
    for a in range(3):
        try:
            await edge_tts.Communicate("... " + text, voice_name).save(output_path)
            if os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
                log("TTS", f"Character voice: {Path(output_path).name} ({voice_name})", "OK")
                return output_path
        except Exception as e:
            log("TTS", f"Character voice failed({a+1}/3) {voice_name}: {e}", "WARN")
            await asyncio.sleep(2)
    # This voice completely failed, fallback by gender
    log("TTS", f"{voice_name} unavailable, falling back to gendered voice", "WARN")
    return None


def generate_character_audio(text, voice_info, output_path, speed=None):
    """CosyVoice character voice acting (WF2 only)"""
    global _cosyvoice_dead
    if _cosyvoice_dead:
        log("TTS", "CosyVoice Circuit breaker active (CUDA crash), skipping", "WARN")
        return None
    if os.path.exists(output_path) and os.path.getsize(output_path)>1024:
        log("TTS",f"Already exists: {Path(output_path).name}","SKIP"); return output_path
    # CosyVoice trained primarily on Simplified Chinese, Traditional characters cause pronunciation issues → convert to Simplified before synthesis
    text = _to_simplified(text)
    config = load_config()
    if speed is None:
        speed = config["tts"]["cosyvoice_speed"]
    try:
        from gradio_client import Client, handle_file
        # localhost bypasses proxy（needed for connection+upload+predict）
        os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1")
        os.environ.setdefault("no_proxy", "localhost,127.0.0.1")
        client = Client(config["api"]["cosyvoice_url"])
    except Exception as e: log("TTS",f"CosyVoice connection failed: {e}","ERROR"); return None
    parts = _split(text,50); subs=[]
    for pi,part in enumerate(parts):
        sp = output_path.replace(".wav",f"_p{pi}.wav")
        for a in range(2):
            try:
                result = client.predict(tts_text=part, mode_checkbox_group="3s_fast_clone", sft_dropdown="",
                    prompt_text=voice_info["ref_text"], prompt_wav_upload=handle_file(voice_info["wav_path"]),
                    prompt_wav_record=None, instruct_text="", seed=config["tts"]["cosyvoice_seed"],
                    stream=False, speed=speed, api_name="/generate_audio")
                if result and os.path.exists(result):
                    _conv(result,sp,config)
                    if os.path.exists(sp) and os.path.getsize(sp)>512: subs.append(sp); break
            except Exception as e:
                err_str = str(e)
                log("TTS",f"CosyVoice failed({a+1}/2): {e}","WARN")
                if "CUDA" in err_str or "illegal memory" in err_str or "out of memory" in err_str:
                    _cosyvoice_dead = True
                    log("TTS", "CUDA crash detected, Circuit-breaking CosyVoice - WF2 remaining scenes will skip voice acting", "ERROR")
                    return None
    if not subs: return None
    if len(subs)==1: os.replace(subs[0],output_path)
    else: _cat(subs,output_path,config)
    return output_path if os.path.exists(output_path) and os.path.getsize(output_path)>1024 else None


async def _generate_gendered_fallback_audio(text, output_path, language="en", gender="male"):
    """Fallback to gendered Edge-TTS voice based on character gender"""
    if os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
        log("TTS", f"Already exists: {Path(output_path).name}", "SKIP"); return output_path
    config = load_config(); tc = config["tts"]
    if language.startswith("zh"):
        voice = tc["fallback_female_zh"] if gender == "female" else tc["fallback_male_zh"]
    else:
        voice = tc["fallback_female_en"] if gender == "female" else tc["fallback_male_en"]
    import edge_tts
    for a in range(3):
        try:
            await edge_tts.Communicate("... " + text, voice, rate=tc["narrator_rate"]).save(output_path)
            if os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
                log("TTS", f"Gender fallback({gender})Complete: {Path(output_path).name}", "OK"); return output_path
        except Exception as e:
            log("TTS", f"Gender fallbackfailed({a+1}/3): {e}", "WARN"); await asyncio.sleep(2)
    return None


# ============================================================
# Scene Audio Router
# ============================================================

async def synthesize_scene_audio(scene, output_path, language="en"):
    vo = _strip_speaker_label((scene.get("vo") or "").strip())
    if not vo: return None
    # Convert all Chinese audio to Simplified - CosyVoice/Edge-TTS trained primarily on Simplified
    if language not in ("en", "en-US"):
        vo = _to_simplified(vo)
    vr = scene.get("voice_role", "narrator")
    workflow = scene.get("_workflow", "")

    # ── WF2 exclusive route: 100% CosyVoice, no Edge-TTS fallback ──
    if workflow == "abstract" and vr in ("narrator", "narrator_slow", "narrator_intense", "narrator_engine"):
        speed = scene.get("_cosyvoice_speed", 1.0)
        if language in ("en", "en-US"):
            if vr == "narrator_slow":
                vi = find_best_voice("narrator_engine", "hypnotic_english")
            else:
                vi = find_best_voice("narrator_engine", "authoritative_english")
        else:
            if vr == "narrator_slow":
                vi = find_best_voice("narrator_engine", "hypnotic")
            else:
                vi = find_best_voice("narrator_engine", "authoritative")
        if not vi:
            log("TTS", f"WF2 Voice profile not found: {vr} / {language}", "ERROR")
            return None
        # Max 3 retries, auto-restart service on CUDA crash
        for tts_attempt in range(3):
            log("TTS", f"WF2 CosyVoice: {vr}→{vi['role']}_{vi['emotion']} speed={speed} (attempt {tts_attempt+1}/3)", "OK")
            r = generate_character_audio(vo, vi, output_path, speed=speed)
            if r:
                return r
            # CUDA crash -> Trying to auto-restart CosyVoice
            if _cosyvoice_dead:
                log("TTS", f"CosyVoice CUDA crash, attempting auto-restart... (attempt {tts_attempt+1}/3)", "WARN")
                restarted = _restart_cosyvoice()
                if restarted:
                    log("TTS", "CosyVoice restarted, continue retry", "OK")
                    continue  # Restart succeeded, back to for loop to retry
                else:
                    log("TTS", "CosyVoice restart failed, giving up on this scene", "ERROR")
                    break
            log("TTS", f"CosyVoice attempt {tts_attempt+1} attempts failed", "WARN")
            await asyncio.sleep(2)
        else:
            log("TTS", f"WF2 CosyVoice all 3 attempts failed, skipping scene: scene {scene.get('scene_id', '?')}", "ERROR")
        return None

    # ── Narrator: fixed narration voice ──
    if vr == "narrator":
        return await generate_narrator_audio(vo, output_path, language)

    # ── Character-specific Edge-TTS voice (WF3 etc) ──
    vo_type = scene.get("vo_type", "")
    edge_voice = scene.get("_edge_voice")
    if edge_voice:
        r = await generate_edge_character_audio(vo, output_path, edge_voice, language)
        if r:
            # inner_thought: same character voice + reverb echo effect
            if vo_type == "inner_thought":
                r = _apply_reverb(r)
            return r
        # Voice generation failed, fallback by gender

    # -- CosyVoice voice archetype (WF2 characters etc.) --
    archetype = scene.get("voice_archetype", "")
    emotion = scene.get("voice_emotion", "neutral")
    if archetype:
        vi = find_best_voice(archetype, emotion)
        if vi:
            log("TTS", f"'{vr}' → Archetype'{archetype}_{emotion}'", "OK")
            r = generate_character_audio(vo, vi, output_path)
            if r: return r

    vi = find_best_voice(vr)
    if vi:
        r = generate_character_audio(vo, vi, output_path)
        if r: return r

    # ── Final fallback: gendered Edge-TTS ──
    gender = scene.get("voice_gender", "male")
    log("TTS", f"'{vr}' Falling back to Edge-TTS(gender={gender})", "WARN")
    r = await _generate_gendered_fallback_audio(vo, output_path, language, gender)
    # inner_thought fallback path also needs reverb
    if r and vo_type == "inner_thought":
        r = _apply_reverb(r)
    return r


# ============================================================
# Helpers
# ============================================================

def _apply_reverb(audio_path):
    """Add reverb echo effect for inner_thought audio (in-place replacement)

    Using FFmpeg aecho filter:
    - in_gain=0.8: Preserve 80% of original signal
    - out_gain=0.7: Output gain 70%
    - delays=40|60: Two echo layers (40ms + 60ms)
    - decays=0.4|0.3: Decay coefficients
    Effect: Gentle inner monologue echo, not too artificial
    """
    config = load_config()
    ffmpeg = config["paths"].get("ffmpeg_bin", "ffmpeg")
    tmp = audio_path + ".reverb.wav"
    try:
        r = subprocess.run(
            [ffmpeg, "-y", "-i", audio_path,
             "-af", "aecho=0.8:0.7:40|60:0.4|0.3",
             "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", tmp],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        if r.returncode == 0 and os.path.exists(tmp) and os.path.getsize(tmp) > 1024:
            os.replace(tmp, audio_path)
            log("TTS", f"Reverb effect: {Path(audio_path).name}", "OK")
        else:
            log("TTS", f"Reverb failed(rc={r.returncode}), keeping original audio", "WARN")
            if os.path.exists(tmp):
                os.remove(tmp)
    except Exception as e:
        log("TTS", f"Reverb exception: {e}", "WARN")
        if os.path.exists(tmp):
            try: os.remove(tmp)
            except: pass
    return audio_path


def _split(text, ml=50):
    if len(text)<=ml: return [text]
    # Round 1: split by sentence-ending punctuation
    chunks = re.split(r"([。！？；.!?])", text); result=[]; cur=""
    for i in range(0,len(chunks)-1,2):
        t = chunks[i]+(chunks[i+1] if i+1<len(chunks) else "")
        if len(cur)+len(t)>ml:
            if cur: result.append(cur)
            cur=t
        else: cur+=t
    if cur: result.append(cur)
    if not result: result = [text]
    # Round 2: re-split overlong segments by comma
    final = []
    for seg in result:
        if len(seg) <= ml:
            final.append(seg)
        else:
            sub_parts = re.split(r"([，,、])", seg); buf = ""
            for j in range(0, len(sub_parts), 2):
                piece = sub_parts[j] + (sub_parts[j+1] if j+1 < len(sub_parts) else "")
                if buf and len(buf) + len(piece) > ml:
                    final.append(buf)
                    buf = piece
                else:
                    buf += piece
            if buf: final.append(buf)
    return final if final else [text]

def adjust_audio_speed(audio_path, factor, config):
    """Adjust audio speed with FFmpeg atempo (in-place replacement)。

    factor>1.0 speeds up, <1.0 slows down. atempo valid range [0.5, 100].
    """
    if abs(factor - 1.0) < 0.02:
        return audio_path  # Change too small, not worth processing
    ffmpeg = config["paths"].get("ffmpeg_bin", "ffmpeg")
    tmp = audio_path + ".tempo.wav"
    try:
        r = subprocess.run(
            [ffmpeg, "-y", "-i", audio_path,
             "-af", f"atempo={factor:.4f}",
             "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", tmp],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        if r.returncode == 0 and os.path.exists(tmp) and os.path.getsize(tmp) > 512:
            os.replace(tmp, audio_path)
        else:
            log("TTS", f"atempo failed(rc={r.returncode}), keeping original speed", "WARN")
            if os.path.exists(tmp):
                os.remove(tmp)
    except Exception as e:
        log("TTS", f"atempo exception: {e}", "WARN")
        if os.path.exists(tmp):
            try: os.remove(tmp)
            except: pass
    return audio_path


def _conv(i,o,c):
    subprocess.run([c["paths"].get("ffmpeg_bin","ffmpeg"),"-y","-i",i,"-ar","24000","-ac","1","-c:a","pcm_s16le",o],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)

def _cat(fl,o,c):
    lf=o+".list.txt"
    with open(lf,"w",encoding="utf-8") as f:
        for fp in fl:
            # ffmpeg concat single quotes ' need escaping as '\''
            safe = fp.replace(os.sep, '/').replace("'", "'\\''")
            f.write(f"file '{safe}'\n")
    subprocess.run([c["paths"].get("ffmpeg_bin","ffmpeg"),"-y","-f","concat","-safe","0","-i",lf,"-c","copy",o],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try: os.remove(lf)
    except: pass
