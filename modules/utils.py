# -*- coding: utf-8 -*-
"""modules/utils.py - Factory shared utilities"""
import os, sys, json, time, re, gc, subprocess
from pathlib import Path
from datetime import datetime

_config_cache = None
_log_file = None

def _init_log_file():
    """Initialize log file (writes to output/factory.log), opened once per process lifetime"""
    global _log_file
    if _log_file is not None:
        return
    try:
        config = load_config()
        log_path = Path(config["paths"]["output_root"]) / "factory.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        _log_file = open(log_path, "a", encoding="utf-8")
        _log_file.write(f"\n{'='*60}\n")
        _log_file.write(f"Session started: {datetime.now().isoformat()}\n")
        _log_file.write(f"{'='*60}\n")
        _log_file.flush()
    except Exception:
        _log_file = False  # Mark as failed, no retry

def _reset_log_file():
    """Close and reset log file handle (for log rotation)"""
    global _log_file
    if _log_file and _log_file is not False:
        try: _log_file.close()
        except: pass
    _log_file = None

def _load_env():
    """Load environment variables from .env file (does not override existing ones)"""
    env_path = Path(__file__).resolve().parent.parent.parent / ".env"
    if env_path.exists():
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())

def load_config(config_path=None):
    global _config_cache
    if _config_cache is not None: return _config_cache
    _load_env()
    if config_path is None: config_path = Path(__file__).resolve().parent.parent / "config.json"
    with open(config_path, "r", encoding="utf-8") as f: _config_cache = json.load(f)
    # Load LLM API key from environment
    llm_cfg = _config_cache.get("llm", {})
    if not llm_cfg.get("api_key"):
        llm_cfg["api_key"] = os.getenv("OPENAI_API_KEY", "")
    if os.getenv("OPENAI_BASE_URL"):
        llm_cfg["base_url"] = os.getenv("OPENAI_BASE_URL")
    _config_cache["llm"] = llm_cfg
    return _config_cache

def reload_config():
    global _config_cache; _config_cache = None; return load_config()

def log(tag, msg, level="INFO"):
    ts = time.strftime("%H:%M:%S")
    icons = {"INFO":"📌","OK":"✅","WARN":"⚠️","ERROR":"❌","START":"🚀","SKIP":"⏭️","ABORT":"🛑"}
    line = f"[{ts}] {icons.get(level,'📌')} ({tag}) {msg}"
    print(line); sys.stdout.flush()
    # Persist to log file
    _init_log_file()
    if _log_file and _log_file is not False:
        try:
            ts_full = time.strftime("%Y-%m-%d %H:%M:%S")
            _log_file.write(f"[{ts_full}] [{level:5s}] ({tag}) {msg}\n")
            _log_file.flush()
        except Exception:
            pass

def ensure_project_dir(config, project_id=None, workflow_tag=""):
    if project_id is None:
        project_id = workflow_tag if workflow_tag else "Project"
    root = Path(config["paths"]["output_root"]) / project_id
    for sub in ("scenes","video","final"): (root / sub).mkdir(parents=True, exist_ok=True)
    return root, project_id

def safe_filename(text, max_len=60):
    text = re.sub(r'[\\/*?\"<>|:\n\r]', '', text).strip()
    text = re.sub(r'\.{2,}', '.', text)  # consecutive dots → single dot
    return text[:max_len]

def gpu_cleanup():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    except ImportError: pass

def get_ffmpeg(config):
    p = config["paths"].get("ffmpeg_bin",""); return p if p and os.path.exists(p) else "ffmpeg"

def get_ffprobe(config):
    p = config["paths"].get("ffprobe_bin",""); return p if p and os.path.exists(p) else "ffprobe"

def get_audio_duration(filepath, config):
    try:
        cmd = [get_ffprobe(config),"-v","error","-show_entries","format=duration","-of","default=noprint_wrappers=1:nokey=1",filepath]
        return float(subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=10).stdout.strip())
    except: return 0.0

def get_video_duration(filepath, config):
    """Get video duration (seconds) via ffprobe, returns 0.0 on failure"""
    try:
        cmd = [get_ffprobe(config),"-v","error","-show_entries","format=duration","-of","default=noprint_wrappers=1:nokey=1",str(filepath)]
        return float(subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=15).stdout.strip())
    except: return 0.0

def clean_llm_text(text):
    """Strip markdown formatting from LLM response text"""
    text = text.replace("**","").replace("*","").replace("#","").replace("`","")
    return "\n".join([l.strip() for l in text.splitlines() if l.strip()]).strip()

BANNED = [r"naked",r"nude",r"sex",r"porn",r"nsfw",r"breast",r"blood",r"gore",r"trump",r"biden",r"terrorist"]

def scrub_prompt(text):
    for p in BANNED: text = re.sub(p, "complex cybernetic details", text, flags=re.IGNORECASE)
    return text

def save_production_plan(plan, project_dir):
    path = Path(project_dir) / "production_plan.json"
    with open(path,"w",encoding="utf-8") as f: json.dump(plan,f,indent=2,ensure_ascii=False)
    return path

def load_production_plan(project_dir):
    path = Path(project_dir) / "production_plan.json"
    if path.exists():
        with open(path,"r",encoding="utf-8") as f: return json.load(f)
    return None


def generate_placeholder_image(text, output_path, width=1280, height=720):
    """Generate black background white text placeholder image, marking footage that needs manual replacement

    For scenes with needs_footage=true, avoids calling ComfyUI,
    user can manually replace this black placeholder clip later.
    """
    try:
        from PIL import Image, ImageDraw, ImageFont
        img = Image.new("RGB", (width, height), (0, 0, 0))
        draw = ImageDraw.Draw(img)

        # Title
        header = "【REPLACE: Real footage needed】"
        # Auto line-wrap handling
        max_chars_per_line = max(10, width // 40)
        lines = [header, ""]
        for i in range(0, len(text), max_chars_per_line):
            lines.append(text[i:i + max_chars_per_line])

        # Try loading CJK font, fallback to default
        font = None
        for fp in [
            "C:/Windows/Fonts/msyh.ttc",    # Microsoft YaHei
            "C:/Windows/Fonts/simhei.ttf",   # SimHei
            "C:/Windows/Fonts/simsun.ttc",   # SimSun
        ]:
            if os.path.exists(fp):
                try:
                    font = ImageFont.truetype(fp, size=max(24, height // 25))
                    break
                except:
                    continue
        if font is None:
            font = ImageFont.load_default()

        y = height // 5
        for line in lines:
            bbox = draw.textbbox((0, 0), line, font=font)
            tw = bbox[2] - bbox[0]
            x = (width - tw) // 2
            color = (255, 80, 80) if line == header else (255, 255, 255)
            draw.text((x, y), line, fill=color, font=font)
            y += bbox[3] - bbox[1] + 10

        img.save(output_path)
        log("Placeholder", f"Placeholder: {Path(output_path).name}", "OK")
        return output_path
    except Exception as e:
        log("Placeholder", f"Placeholder generation failed: {e}", "ERROR")
        return None
