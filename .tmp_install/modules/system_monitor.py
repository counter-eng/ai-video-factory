# -*- coding: utf-8 -*-
"""modules/system_monitor.py - System resource monitoring and cleanup"""
import os, time, re, shutil, subprocess, glob as _glob
from pathlib import Path
from datetime import datetime, timedelta

try:
    import psutil
except ImportError:
    psutil = None

from modules.utils import log, load_config

# ── Default thresholds（config.json system_monitor section can override）──
_DEFAULTS = {
    "enabled": True,
    "thresholds": {
        "min_disk_free_gb": 20,
        "critical_disk_free_gb": 5,
        "min_ram_free_gb": 2,
        "gpu_mem_low_mb": 2048,
        "gpu_mem_skip_img2vid_mb": 4096,
        "gpu_temp_pause_c": 85,
    },
    "cleanup": {
        "comfyui_output_max_age_hours": 24,
        "temp_cleanup_on_start": True,
        "log_max_mb": 50,
    },
    "dashboard_interval_scenes": 10,
}

TAG = "SysMon"


def _cfg(config):
    """Merge system_monitor section from config.json with defaults"""
    base = dict(_DEFAULTS)
    user = config.get("system_monitor", {}) if config else {}
    for k, v in user.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            base[k] = {**base[k], **v}
        else:
            base[k] = v
    return base


# ==============================================================
# GPU snapshot (nvidia-smi)
# ==============================================================
def gpu_snapshot():
    """Call nvidia-smi to get GPU status list. Returns [{index,name,mem_used_mb,mem_total_mb,mem_free_mb,temp_c}]"""
    try:
        result = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=index,name,memory.used,memory.total,memory.free,temperature.gpu",
             "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=5, text=True
        )
        if result.returncode != 0:
            return []
        gpus = []
        for line in result.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                continue
            gpus.append({
                "index": int(parts[0]),
                "name": parts[1],
                "mem_used_mb": int(parts[2]),
                "mem_total_mb": int(parts[3]),
                "mem_free_mb": int(parts[4]),
                "temp_c": int(parts[5]),
            })
        return gpus
    except Exception:
        return []


# ==============================================================
# System snapshot
# ==============================================================
def snapshot(config=None):
    """Collect CPU / RAM / disk / GPU snapshot"""
    info = {"ts": datetime.now().isoformat()}

    # CPU
    if psutil:
        info["cpu_pct"] = psutil.cpu_percent(interval=0.3)
        mem = psutil.virtual_memory()
        info["ram_used_gb"] = round(mem.used / (1024**3), 1)
        info["ram_total_gb"] = round(mem.total / (1024**3), 1)
        info["ram_free_gb"] = round(mem.available / (1024**3), 1)
    else:
        info["cpu_pct"] = -1
        info["ram_used_gb"] = info["ram_total_gb"] = info["ram_free_gb"] = -1

    # Disk (factory drive)
    factory_root = (config or load_config()).get("paths", {}).get("factory_root", ".")
    try:
        if psutil:
            du = psutil.disk_usage(factory_root)
            info["disk_free_gb"] = round(du.free / (1024**3), 1)
            info["disk_total_gb"] = round(du.total / (1024**3), 1)
        else:
            st = shutil.disk_usage(factory_root)
            info["disk_free_gb"] = round(st.free / (1024**3), 1)
            info["disk_total_gb"] = round(st.total / (1024**3), 1)
    except Exception:
        info["disk_free_gb"] = info["disk_total_gb"] = -1

    # C drive (Temp file drive)
    try:
        if psutil:
            du_c = psutil.disk_usage("C:\\")
        else:
            du_c = shutil.disk_usage("C:\\")
        info["c_drive_free_gb"] = round(du_c.free / (1024**3), 1)
    except Exception:
        info["c_drive_free_gb"] = -1

    # GPU
    info["gpus"] = gpu_snapshot()
    return info


# ==============================================================
# Single-line status summary
# ==============================================================
def log_status(tag="checkpoint", config=None):
    """Write single-line summary to factory.log"""
    config = config or load_config()
    s = snapshot(config)
    gpu_parts = []
    for g in s.get("gpus", []):
        gpu_parts.append(f"GPU{g['index']} {g['mem_used_mb']}/{g['mem_total_mb']}M {g['temp_c']}C")
    gpu_str = " │ ".join(gpu_parts) if gpu_parts else "GPU N/A"
    ram_str = f"RAM {s['ram_used_gb']}/{s['ram_total_gb']}G"
    disk_str = f"D:{s['disk_free_gb']}G free"
    c_str = f"C:{s['c_drive_free_gb']}G free"
    line = f"CPU {s['cpu_pct']}% │ {ram_str} │ {disk_str} │ {c_str} │ {gpu_str}"
    log(TAG, f"[{tag}] {line}")


# ==============================================================
# Preflight check (before starting)
# ==============================================================
def preflight_check(config):
    """Pre-production resource check. Returns (ok: bool, warnings: list[str])"""
    sm = _cfg(config)
    th = sm["thresholds"]
    s = snapshot(config)
    warnings = []
    ok = True

    # Disk
    if s["disk_free_gb"] >= 0:
        if s["disk_free_gb"] < th["critical_disk_free_gb"]:
            warnings.append(f"Disk critically low: {s['disk_free_gb']}GB free (need >={th['critical_disk_free_gb']}GB)")
            ok = False
        elif s["disk_free_gb"] < th["min_disk_free_gb"]:
            warnings.append(f"Disk low: {s['disk_free_gb']}GB free (recommend >={th['min_disk_free_gb']}GB)")

    # C drive
    if s["c_drive_free_gb"] >= 0 and s["c_drive_free_gb"] < th["critical_disk_free_gb"]:
        warnings.append(f"C drive critically low: {s['c_drive_free_gb']}GB free")
        ok = False

    # RAM
    if s["ram_free_gb"] >= 0 and s["ram_free_gb"] < th["min_ram_free_gb"]:
        warnings.append(f"Insufficient memory: {s['ram_free_gb']}GB free (need >={th['min_ram_free_gb']}GB)")

    # GPU
    for g in s.get("gpus", []):
        if g["mem_free_mb"] < th["gpu_mem_low_mb"]:
            warnings.append(f"GPU{g['index']} VRAM insufficient: {g['mem_free_mb']}MB free")
        if g["temp_c"] > th["gpu_temp_pause_c"]:
            warnings.append(f"GPU{g['index']} Temperature too high: {g['temp_c']}°C")

    return ok, warnings


# ==============================================================
# Scene checkpoint (during production)
# ==============================================================
def scene_checkpoint(scene_id, config):
    """Inter-scene check. Returns dict:
    {ok, skip_img2vid, force_gc, pause_sec, warnings}
    """
    sm = _cfg(config)
    th = sm["thresholds"]
    interval = sm.get("dashboard_interval_scenes", 10)
    s = snapshot(config)
    result = {"ok": True, "skip_img2vid": False, "force_gc": False,
              "pause_sec": 0, "warnings": []}

    # Print status every N scenes
    if scene_id > 0 and scene_id % interval == 0:
        log_status(f"scene#{scene_id}", config)

    # Disk
    if 0 <= s["disk_free_gb"] < th["critical_disk_free_gb"]:
        result["ok"] = False
        result["warnings"].append(f"Disk <{th['critical_disk_free_gb']}GB -> abort production")
    elif 0 <= s["disk_free_gb"] < 10:
        result["warnings"].append(f"Disk low: {s['disk_free_gb']}GB")

    # GPU0 check (primary GPU)
    gpu0 = next((g for g in s.get("gpus", []) if g["index"] == 0), None)
    if gpu0:
        if gpu0["mem_free_mb"] < th["gpu_mem_low_mb"]:
            result["force_gc"] = True
            result["pause_sec"] = max(result["pause_sec"], 10)
            result["warnings"].append(f"GPU0 VRAM low: {gpu0['mem_free_mb']}MB → force_gc + pause 10s")
        if gpu0["mem_free_mb"] < th["gpu_mem_skip_img2vid_mb"]:
            result["skip_img2vid"] = True
            result["warnings"].append(f"GPU0 VRAM insufficient img2vid: {gpu0['mem_free_mb']}MB → fallback to Ken Burns")
        if gpu0["temp_c"] > th["gpu_temp_pause_c"]:
            result["pause_sec"] = max(result["pause_sec"], 30)
            result["warnings"].append(f"GPU0 temp {gpu0['temp_c']}°C → pause 30s")

    # RAM
    if s["ram_free_gb"] >= 0 and s["ram_free_gb"] < th["min_ram_free_gb"]:
        result["force_gc"] = True
        result["warnings"].append(f"Low memory: {s['ram_free_gb']}GB → force_gc")

    for w in result["warnings"]:
        log(TAG, w, "WARN")

    return result


# ==============================================================
# Cleanup: ComfyUI output
# ==============================================================
def cleanup_comfyui_output(config):
    """Clean up aged FACTORY*.png in ComfyUI output directory"""
    sm = _cfg(config)
    max_age_h = sm["cleanup"]["comfyui_output_max_age_hours"]
    cui_output = config.get("paths", {}).get("comfyui_output", "")
    if not cui_output or not os.path.isdir(cui_output):
        return 0
    cutoff = datetime.now() - timedelta(hours=max_age_h)
    removed = 0
    for f in Path(cui_output).glob("FACTORY*.png"):
        try:
            mtime = datetime.fromtimestamp(f.stat().st_mtime)
            if mtime < cutoff:
                f.unlink()
                removed += 1
        except Exception:
            pass
    if removed:
        log(TAG, f"Cleaned ComfyUI output: {removed}  FACTORY*.png files (>{max_age_h}h)", "OK")
    return removed


# ==============================================================
# Cleanup: temp files
# ==============================================================
def cleanup_temp_files():
    """Clean up factory residual temp files in %TEMP%"""
    temp_dir = os.environ.get("TEMP", os.environ.get("TMP", ""))
    if not temp_dir or not os.path.isdir(temp_dir):
        return 0
    patterns = ["factory_sub*.ass", "factory_4k_*", "bgm_concat_*"]
    removed = 0
    for pat in patterns:
        for f in _glob.glob(os.path.join(temp_dir, pat)):
            try:
                if os.path.isfile(f):
                    os.unlink(f)
                elif os.path.isdir(f):
                    shutil.rmtree(f, ignore_errors=True)
                removed += 1
            except Exception:
                pass
    if removed:
        log(TAG, f"Cleaned temp files: {removed}  files (TEMP)", "OK")
    return removed


# ==============================================================
# Log rotation
# ==============================================================
def rotate_log(config):
    """Rotate factory.log to .log.1 when >50MB"""
    sm = _cfg(config)
    max_mb = sm["cleanup"]["log_max_mb"]
    log_path = Path(config["paths"]["output_root"]) / "factory.log"
    if not log_path.exists():
        return
    size_mb = log_path.stat().st_size / (1024 * 1024)
    if size_mb < max_mb:
        return
    # Close current log file handle
    from modules.utils import _reset_log_file
    _reset_log_file()
    # Rotate
    bak = log_path.with_suffix(".log.1")
    try:
        if bak.exists():
            bak.unlink()
        log_path.rename(bak)
        log(TAG, f"Log rotation: {size_mb:.0f}MB → factory.log.1", "OK")
    except Exception as e:
        log(TAG, f"Log rotation failed: {e}", "WARN")


# ==============================================================
# Old log cleanup (3-day retention)
# ==============================================================
def cleanup_old_logs(config, max_age_days=3):
    """Delete log files older than max_age_days.
    Scan scope:
      - All *.log files under logs/ (by modification time)
      - output/factory.log.1 rotated backup (by modification time)
    """
    cutoff = time.time() - max_age_days * 86400
    removed = 0

    # 1. Date-based logs under logs/ directory
    # output_root = .../factory/output -> two levels up = project root
    hub_root = Path(config["paths"]["output_root"]).parent.parent
    logs_dir = hub_root / "logs"
    if logs_dir.exists():
        for log_file in logs_dir.rglob("*.log"):
            try:
                if log_file.stat().st_mtime < cutoff:
                    log_file.unlink()
                    removed += 1
            except Exception:
                pass

    # 2. output/factory.log.1 rotated backup
    bak = Path(config["paths"]["output_root"]) / "factory.log.1"
    if bak.exists():
        try:
            if bak.stat().st_mtime < cutoff:
                bak.unlink()
                removed += 1
        except Exception:
            pass

    if removed:
        log(TAG, f"Cleaned old logs: {removed}  files (>{max_age_days} days)", "OK")
    return removed


# ==============================================================
# Full cleanup entry point
# ==============================================================
def full_cleanup(config):
    """Aggregate cleanup"""
    cleanup_comfyui_output(config)
    cleanup_temp_files()
    rotate_log(config)
    cleanup_old_logs(config)


# ==============================================================
# Dashboard (for menu)
# ==============================================================
def dashboard(config):
    """Multi-line dashboard string"""
    s = snapshot(config)
    lines = []
    lines.append("  ┌─── System Resources ─────────────────────────────────────────┐")

    # CPU + RAM
    cpu = f"{s['cpu_pct']:.0f}%" if s['cpu_pct'] >= 0 else "N/A"
    ram = f"{s['ram_used_gb']}/{s['ram_total_gb']}G" if s['ram_total_gb'] > 0 else "N/A"
    lines.append(f"  │  CPU {cpu:>5}  │  RAM {ram:>10}  free {s['ram_free_gb']}G{' ':>12}│")

    # Disk
    disk_warn = " ⚠️" if 0 <= s['disk_free_gb'] < 20 else ""
    c_warn = " ⚠️" if 0 <= s['c_drive_free_gb'] < 10 else ""
    lines.append(f"  │  D: {s['disk_free_gb']}G free{disk_warn:>3}  │  C: {s['c_drive_free_gb']}G free{c_warn:>3}{' ':>14}│")

    # GPU
    for g in s.get("gpus", []):
        pct = g['mem_used_mb'] / g['mem_total_mb'] * 100 if g['mem_total_mb'] else 0
        bar_w = 16
        filled = int(bar_w * pct / 100)
        bar = "#" * filled + "-" * (bar_w - filled)
        temp_warn = " ⚠️" if g['temp_c'] > 80 else ""
        lines.append(f"  │  GPU{g['index']} [{bar}] {g['mem_used_mb']:>5}/{g['mem_total_mb']}M  {g['temp_c']}°C{temp_warn:<3}│")

    if not s.get("gpus"):
        lines.append(f"  │  GPU: unavailable (nvidia-smi not found){' ':>17}│")

    lines.append("  └─────────────────────────────────────────────────────┘")
    return "\n".join(lines)
