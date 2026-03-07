# -*- coding: utf-8 -*-
"""modules/comfyui_bridge.py - ComfyUI Flux GGUF + IPAdapter FaceID + polling"""
import json, uuid, time, glob, shutil, random, os, subprocess, threading, requests
from pathlib import Path
from modules.utils import load_config, log
from modules.semantic_firewall import scrub_prompt

FACTORY_ROOT = str(Path(__file__).resolve().parent.parent)

# Bypass local proxy to ensure localhost requests connect directly
_NO_PROXY = {"http": None, "https": None}

# ComfyUI auto-restart support
_COMFYUI_PROC = None      # Background Popen handle
_COMFYUI_READY = None     # threading.Event，set when CUI is fully ready
_RESTART_COUNT = 0         # Consecutive restart count (reset after successful generation)
_MAX_RESTARTS = 3          # Max 3 consecutive restarts to prevent infinite loop


def reset_restart_count():
    """Reset consecutive restart counter (call when switching workflow stages)。"""
    global _RESTART_COUNT
    _RESTART_COUNT = 0


def _is_comfyui_alive(url=None, config=None):
    """Check if ComfyUI is alive。"""
    if config is None:
        config = load_config()
    endpoint = (url or config["api"]["comfyui_url"]) + "/system_stats"
    try:
        r = requests.get(endpoint, timeout=10, proxies=_NO_PROXY)
        return r.status_code == 200
    except Exception:
        return False


def _comfyui_stdout_reader(proc, ready_event):
    """Background thread: read ComfyUI stdout/stderr, forward to factory log。

    Mark as fully ready when 'To see the GUI' or 'Starting server' is detected。
    """
    try:
        for raw_line in iter(proc.stdout.readline, b''):
            try:
                text = raw_line.decode("utf-8", errors="replace").rstrip()
            except Exception:
                text = repr(raw_line)
            if not text:
                continue
            # Forward CUI output to factory log
            log("CUI", text)
            # Detect fully-ready flag
            if "To see the GUI" in text or "Starting server" in text:
                ready_event.set()
    except Exception:
        pass


def _reset_nvidia_driver():
    """Restart NVIDIA display driver service to clear corrupted CUDA state。

    Call Restart-Service NVDisplay.ContainerLocalSystem (requires admin privileges).
    Returns False on insufficient permissions without interrupting flow.
    """
    log("ComfyUI", "Restarting NVIDIA display driver to reset CUDA state...")
    try:
        # Kill all ComfyUI python processes first (prevent GPU hold during driver restart)
        subprocess.run(
            ['powershell', '-Command',
             'Get-Process python -EA SilentlyContinue | '
             'Where-Object { $_.Path -like "*ComfyUI*" } | '
             'Stop-Process -Force -EA SilentlyContinue'],
            capture_output=True, timeout=10
        )
        time.sleep(2)
        # Restart NVIDIA Display Container service (reset CUDA driver state)
        result = subprocess.run(
            ['powershell', '-Command',
             'Restart-Service -Name "NVDisplay.ContainerLocalSystem" -Force -EA Stop'],
            capture_output=True, text=True, timeout=30
        )
        if result.returncode == 0:
            log("ComfyUI", "NVIDIA driver restart successful, waiting 5s to stabilize...", "OK")
            time.sleep(5)
            return True
        else:
            err = (result.stderr or "").strip()
            if "Access" in err or "denied" in err or "permissions" in err:
                log("ComfyUI", "NVIDIA driver restart requires admin, skipping (may need system reboot)", "WARN")
            else:
                log("ComfyUI", f"NVIDIA driver restart failed: {err}", "WARN")
            return False
    except subprocess.TimeoutExpired:
        log("ComfyUI", "NVIDIA driver restart timeout (30s)", "WARN")
        return False
    except Exception as e:
        log("ComfyUI", f"NVIDIA driver restart error: {e}", "WARN")
        return False


def _check_cuda_health():
    """Quick check if CUDA is available（using ComfyUI embedded Python + torch）。

    30s Timeout prevents import torch hang (common when CUDA driver corrupted)。
    Returns: True=CUDA OK, False=CUDA corrupted
    """
    python_exe = str(Path(FACTORY_ROOT).parent / "ComfyUI" / "python_embeded" / "python.exe")
    check_script = str(Path(FACTORY_ROOT).parent / "ComfyUI" / "cuda_health_check.py")

    if not os.path.exists(check_script):
        # No check script found, use inline command instead
        cmd = [python_exe, "-c",
               "import torch; assert torch.cuda.is_available(); print('CUDA OK')"]
    else:
        cmd = [python_exe, check_script]

    try:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "0"
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30, env=env)
        if result.returncode == 0:
            out = (result.stdout or "").strip()
            log("ComfyUI", f"CUDA health check passed: {out}", "OK")
            return True
        else:
            out = (result.stdout or result.stderr or "").strip()
            log("ComfyUI", f"CUDA health check failed: {out}", "ERROR")
            return False
    except subprocess.TimeoutExpired:
        log("ComfyUI", "CUDA health check timeout (30s), import torch hung -> CUDA driver corrupted", "ERROR")
        return False
    except Exception as e:
        log("ComfyUI", f"CUDA health check error: {e}", "ERROR")
        return False


def _restart_comfyui(config=None):
    """Auto-restart main ComfyUI instance（GPU 0, port 8188）。

    Full flow: kill process -> reset NVIDIA driver -> CUDA health check -> start ComfyUI.
    Pipe captures CUI output, showing startup progress in factory log.
    Only considered fully ready after detecting "To see the GUI".
    """
    global _COMFYUI_PROC, _COMFYUI_READY
    if config is None:
        config = load_config()

    global _RESTART_COUNT
    _RESTART_COUNT += 1
    if _RESTART_COUNT > _MAX_RESTARTS:
        log("ComfyUI", f"Consecutive restarts reached {_MAX_RESTARTS}  upper limit, stopping retries (may need system reboot)", "ERROR")
        return False

    log("ComfyUI", f"ComfyUI crash detected, auto-restarting ({_RESTART_COUNT}/{_MAX_RESTARTS})...", "WARN")

    # ── Stage 1: Kill all residual processes ──

    # Kill old process (if any)
    if _COMFYUI_PROC and _COMFYUI_PROC.poll() is None:
        try:
            _COMFYUI_PROC.terminate()
            _COMFYUI_PROC.wait(timeout=10)
        except Exception:
            pass

    # Kill any process on port 8188 (including externally started ComfyUI)
    try:
        _kill_result = subprocess.run(
            ['netstat', '-ano', '-p', 'TCP'],
            capture_output=True, text=True, timeout=5
        )
        for _line in _kill_result.stdout.splitlines():
            if ':8188' in _line and 'LISTENING' in _line:
                _pid = _line.strip().split()[-1]
                if _pid.isdigit():
                    subprocess.run(['taskkill', '/F', '/PID', _pid],
                                   capture_output=True, timeout=5)
                    log("ComfyUI", f"Terminated process on port 8188 (PID={_pid})")
    except Exception:
        pass

    # Cool down 10s: let processes fully exit, release GPU handles
    log("ComfyUI", "Cooling 10s, waiting for process to release GPU resources...")
    time.sleep(10)

    # ── Stage 2: Reset NVIDIA driver + CUDA health check ──
    _reset_nvidia_driver()

    if not _check_cuda_health():
        # CUDA still unavailable, try driver reset again
        log("ComfyUI", "CUDA still unavailable, trying driver reset again...", "WARN")
        _reset_nvidia_driver()
        if not _check_cuda_health():
            log("ComfyUI", "CUDA still unavailable after driver reset, need to reboot", "ERROR")
            return False

    # ── Stage 3: Start ComfyUI ──

    # Start Python directly (bypass bat pause), pipe capture output
    python_exe = str(Path(FACTORY_ROOT).parent / "ComfyUI" / "python_embeded" / "python.exe")
    main_py = str(Path(FACTORY_ROOT).parent / "ComfyUI" / "ComfyUI" / "main.py")
    try:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "0"
        # cuDNN conv3d workspace limit (prevent HunyuanVideo conv3d OOM)
        env["CUDNN_CONV_WSCAP_DBG"] = "12000"
        # Reduce CUDA memory fragmentation (PyTorch 2.9+ via PYTORCH_ALLOC_CONF)
        env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
        _COMFYUI_PROC = subprocess.Popen(
            [python_exe, main_py,
             "--windows-standalone-build",
             "--preview-method", "taesd",
             "--listen", "127.0.0.1",
             "--port", "8188",
             "--cuda-device", "0"],
            cwd=str(Path(FACTORY_ROOT).parent / "ComfyUI"),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
        )
    except Exception as e:
        log("ComfyUI", f"Startup failed: {e}", "ERROR")
        return False

    # Background thread reads CUI output -> forward to log + detect ready
    _COMFYUI_READY = threading.Event()
    reader = threading.Thread(
        target=_comfyui_stdout_reader,
        args=(_COMFYUI_PROC, _COMFYUI_READY),
        daemon=True
    )
    reader.start()

    # Wait for "To see the GUI" flag (up to 180s)
    log("ComfyUI", "Waiting for ComfyUI full startup (live output follows)...")
    if _COMFYUI_READY.wait(timeout=180):
        # After "To see the GUI", CUI still needs to init ComfyRegistry etc.
        # Wait for HTTP endpoint + extra cooldown to avoid premature submission crash
        for _ in range(12):  # Wait up to 60s
            time.sleep(5)
            if _is_comfyui_alive(config=config):
                break
        log("ComfyUI", "Auto-restart complete, ComfyUI ready", "OK")
        _RESTART_COUNT = 0  # Restart succeeded -> reset counter, allow retries for future crashes
        return True

    # Timeout: check if process is still alive
    if _COMFYUI_PROC.poll() is not None:
        log("ComfyUI", f"ComfyUI process exited (code={_COMFYUI_PROC.returncode})", "ERROR")
    else:
        log("ComfyUI", "Auto-restart timeout (180s)，CUI may be stuck", "ERROR")
    return False


def _base_nodes(prompt, config, seed=None, style=None, flux_w=None, flux_h=None):
    """Flux GGUF base nodes (UNET + VAE + CLIP + Sampler)
    flux_w/flux_h: optional size override (for landscape/portrait)
    """
    if seed is None:
        seed = random.randint(1, 10**12)
    m, f = config["models"], config["flux"]
    c = scrub_prompt(prompt)
    if style and style.split(",")[0].strip() not in c:
        c += f", {style}"
    w = flux_w or f["width"]
    h = flux_h or f["height"]
    return {
        "10": {"inputs": {"unet_name": m["flux_unet_gguf"]}, "class_type": "UnetLoaderGGUF"},
        "12": {"inputs": {"vae_name": m["vae"]}, "class_type": "VAELoader"},
        "11": {"inputs": {"clip_name1": m["t5xxl"], "clip_name2": m["clip_l"], "type": "flux"}, "class_type": "DualCLIPLoader"},
        "6":  {"inputs": {"text": c, "clip": ["11", 0]}, "class_type": "CLIPTextEncode"},
        "22": {"inputs": {"guidance": f["guidance"], "conditioning": ["6", 0]}, "class_type": "FluxGuidance"},
        "5":  {"inputs": {"width": w, "height": h, "batch_size": 1}, "class_type": "EmptyLatentImage"},
    }, seed


def _flux_payload(prompt, config, seed=None, style=None, flux_w=None, flux_h=None):
    """Standard Flux image generation (no IP reference)"""
    nodes, seed = _base_nodes(prompt, config, seed, style, flux_w, flux_h)
    nodes["16"] = {"inputs": {
        "seed": seed, "steps": config["flux"]["steps"], "cfg": config["flux"]["cfg"],
        "sampler_name": config["flux"]["sampler"], "scheduler": config["flux"]["scheduler"],
        "denoise": 1.0, "model": ["10", 0], "positive": ["22", 0],
        "negative": ["22", 0], "latent_image": ["5", 0]
    }, "class_type": "KSampler"}
    nodes["8"] = {"inputs": {"samples": ["16", 0], "vae": ["12", 0]}, "class_type": "VAEDecode"}
    nodes["9"] = {"inputs": {"filename_prefix": "FACTORY", "images": ["8", 0]}, "class_type": "SaveImage"}
    return nodes


def _pulid_payload(prompt, ref, config, seed=None, style=None, flux_w=None, flux_h=None):
    """PuLID-Flux face consistency generation (using PuLID node + EVA CLIP auto-load)"""
    nodes, seed = _base_nodes(prompt, config, seed, style, flux_w, flux_h)
    m = config["models"]

    # Reference image
    nodes["30"] = {"inputs": {"image": ref}, "class_type": "LoadImage"}

    # PuLID model
    nodes["31"] = {"inputs": {"pulid_file": m["pulid"]}, "class_type": "PulidFluxModelLoader"}

    # EVA CLIP (PuLID built-in loader, auto-finds EVA02 model)
    nodes["32"] = {"inputs": {}, "class_type": "PulidFluxEvaClipLoader"}

    # InsightFace face detection
    nodes["33"] = {"inputs": {"provider": "CUDA"}, "class_type": "PulidFluxInsightFaceLoader"}

    # ApplyPulidFlux
    nodes["34"] = {"inputs": {
        "model": ["10", 0], "pulid_flux": ["31", 0],
        "eva_clip": ["32", 0], "face_analysis": ["33", 0],
        "image": ["30", 0], "weight": 0.85,
        "start_at": 0.0, "end_at": 1.0,
    }, "class_type": "ApplyPulidFlux"}

    # KSampler uses PuLID-enhanced model
    nodes["16"] = {"inputs": {
        "seed": seed, "steps": config["flux"]["steps"], "cfg": config["flux"]["cfg"],
        "sampler_name": config["flux"]["sampler"], "scheduler": config["flux"]["scheduler"],
        "denoise": 1.0, "model": ["34", 0], "positive": ["22", 0],
        "negative": ["22", 0], "latent_image": ["5", 0]
    }, "class_type": "KSampler"}
    nodes["8"] = {"inputs": {"samples": ["16", 0], "vae": ["12", 0]}, "class_type": "VAEDecode"}
    nodes["9"] = {"inputs": {"filename_prefix": "FACTORY_IP", "images": ["8", 0]}, "class_type": "SaveImage"}
    return nodes


def _copy_to_comfyui_input(src_path, config, filename=None):
    """Copy image to ComfyUI input directory. Returns filename for LoadImage node.
    filename: optional custom filename, default factory_anchor.png
    """
    comfyui_output = Path(config["paths"]["comfyui_output"])
    comfyui_input = comfyui_output.parent / "input"
    comfyui_input.mkdir(exist_ok=True)
    filename = filename or "factory_anchor.png"
    dest = comfyui_input / filename
    shutil.copy2(src_path, str(dest))
    return filename


def _ipadapter_style_payload(prompt, anchor_filename, config, seed=None, style=None,
                              flux_w=None, flux_h=None, style_weight=0.4):
    """Flux + IPAdapter style-anchored generation (anchor image controls tone/composition consistency without locking content)"""
    nodes, seed = _base_nodes(prompt, config, seed, style, flux_w, flux_h)

    # Load anchor reference image (filename relative to ComfyUI input dir)
    nodes["40"] = {"inputs": {"image": anchor_filename}, "class_type": "LoadImage"}

    # IPAdapter unified loader (auto-matches Flux IPAdapter + CLIP Vision)
    nodes["41"] = {"inputs": {
        "model": ["10", 0],
        "preset": "FLUX"
    }, "class_type": "IPAdapterUnifiedLoader"}

    # IPAdapter advanced apply (style transfer mode, reference tone/composition only)
    nodes["42"] = {"inputs": {
        "model": ["41", 0],
        "ipadapter": ["41", 1],
        "image": ["40", 0],
        "weight": style_weight,
        "weight_type": "style transfer",
        "start_at": 0.0,
        "end_at": 1.0,
        "embeds_scaling": "V only",
    }, "class_type": "IPAdapterAdvanced"}

    # KSampler uses IPAdapter-enhanced model
    nodes["16"] = {"inputs": {
        "seed": seed, "steps": config["flux"]["steps"], "cfg": config["flux"]["cfg"],
        "sampler_name": config["flux"]["sampler"], "scheduler": config["flux"]["scheduler"],
        "denoise": 1.0, "model": ["42", 0], "positive": ["22", 0],
        "negative": ["22", 0], "latent_image": ["5", 0]
    }, "class_type": "KSampler"}
    nodes["8"] = {"inputs": {"samples": ["16", 0], "vae": ["12", 0]}, "class_type": "VAEDecode"}
    nodes["9"] = {"inputs": {"filename_prefix": "FACTORY_STYLE", "images": ["8", 0]}, "class_type": "SaveImage"}
    return nodes


def _flush_vram(config):
    """Call ComfyUI /free API to force release cached model VRAM。
    Call before heavy tasks like PuLID/IPAdapter to avoid OOM from stale model occupancy.
    """
    try:
        r = requests.post(
            config["api"]["comfyui_url"] + "/free",
            json={"unload_models": True, "free_memory": True},
            timeout=10, proxies=_NO_PROXY
        )
        if r.status_code == 200:
            log("ComfyUI", "VRAM flushed", "OK")
        else:
            log("ComfyUI", f"VRAM flush anomaly({r.status_code})", "WARN")
    except Exception as e:
        log("ComfyUI", f"VRAM flush failed: {e}", "WARN")


def _submit(wf, config, url=None):
    endpoint = (url or config["api"]["comfyui_url"]) + "/prompt"
    try:
        r = requests.post(
            endpoint,
            json={"prompt": wf, "client_id": str(uuid.uuid4())},
            timeout=10, proxies=_NO_PROXY
        )
        if r.status_code == 200:
            return r.json().get("prompt_id")
        detail = ""
        try:
            detail = r.json().get("error", {}).get("details", "")
        except Exception:
            pass
        log("ComfyUI", f"Submit rejected({r.status_code}): {detail}", "ERROR")
    except Exception as e:
        log("ComfyUI", f"Connection failed: {e}", "ERROR")
    return None


def _poll(pid, config, max_attempts=None):
    """Poll and wait for ComfyUI task completion。
    max_attempts: Override default poll count (heavy tasks like PuLID/IPAdapter need longer waits)
    5 consecutive connection failures treated as ComfyUI crash, triggering auto-restart。
    """
    v = config["validation"]
    attempts = max_attempts or v["comfyui_poll_max_attempts"]
    interval = v["comfyui_poll_interval_sec"]
    consecutive_errors = 0
    for i in range(attempts):
        time.sleep(interval)
        try:
            r = requests.get(config["api"]["comfyui_url"] + f"/history/{pid}", timeout=10, proxies=_NO_PROXY)
            consecutive_errors = 0  # Connection success, reset counter
            if r.status_code == 200:
                d = r.json()
                if pid in d:
                    for _, o in d[pid].get("outputs", {}).items():
                        if "images" in o:
                            return o["images"]
        except Exception:
            consecutive_errors += 1
            if consecutive_errors >= 5:
                log("ComfyUI", f"Consecutive {consecutive_errors}  consecutive connection failures, deemed crashed", "ERROR")
                return "__CRASHED__"
        if (i + 1) % 6 == 0:
            log("ComfyUI", f"Waiting...({(i+1)*interval}s)")
    log("ComfyUI", f"Poll timeout ({attempts * interval}s)", "ERROR")
    return None


def _retrieve(imgs, dest, config):
    co = Path(config["paths"]["comfyui_output"])
    if isinstance(imgs, list) and imgs:
        src = co / imgs[0].get("subfolder", "") / imgs[0].get("filename", "")
        if src.exists():
            shutil.copy2(str(src), str(dest))
            return str(dest)
    fs = sorted(glob.glob(str(co / "FACTORY*.png")), key=os.path.getmtime, reverse=True)
    if fs:
        shutil.copy2(fs[0], str(dest))
        return str(dest)
    return None


def generate_anchor_image(flux_prompt, project_dir, brand_color=None):
    """Generate 1024x1024 anchor image from scene_1 flux_prompt as visual style reference for the entire video.

    The anchor image is injected via IPAdapter style transfer during subsequent image generation,
    unifying tone and composition style to prevent visual jumps between scenes.

    Returns: anchor.png path, or None on failure
    """
    dest = str(Path(project_dir) / "anchor.png")
    if os.path.exists(dest) and os.path.getsize(dest) > 5000:
        log("ComfyUI", "Anchor image already exists", "SKIP")
        return dest

    config = load_config()

    if brand_color and brand_color.split(",")[0].strip() not in flux_prompt:
        flux_prompt += f", {brand_color}"

    log("ComfyUI", "Generating visual anchor image (1024x1024)...")
    wf = _flux_payload(flux_prompt, config, flux_w=1024, flux_h=1024)

    tag = "anchor"
    for nid, nd in wf.items():
        if nd.get("class_type") == "SaveImage":
            nd["inputs"]["filename_prefix"] = f"FACTORY_{tag}"

    pid = _submit(wf, config)
    if not pid:
        return None

    imgs = _poll(pid, config)
    if not imgs:
        return None

    result = _retrieve(imgs, dest, config)
    if result:
        log("ComfyUI", f"Anchor image complete: {Path(result).name}", "OK")
    return result


def generate_image(prompt, dest, reference_image=None, style_suffix=None,
                   brand_color=None, flux_w=None, flux_h=None, anchor_image=None):
    if os.path.exists(dest) and os.path.getsize(dest) > 5000:
        log("ComfyUI", f"Already exists: {Path(dest).name}", "SKIP")
        return dest

    config = load_config()

    # WF2 brand color injection
    if brand_color and brand_color.split(",")[0].strip() not in prompt:
        prompt += f", {brand_color}"

    use_ip = reference_image and os.path.exists(reference_image)
    # IPAdapter style anchoring: Flux GGUF (~12GB) + IPAdapter (~5GB) + CLIPVision (~0.8GB)
    # Total ~18GB, exceeds 16GB GPU limit, disabled to avoid OOM crash.
    # Visual consistency maintained through prompt visual_dna + brand_color。
    use_anchor = False  # 16GB VRAM insufficient to load Flux + IPAdapter simultaneously

    tag = Path(dest).stem

    # Heavy tasks (PuLID) need: flush VRAM + extended timeout
    is_heavy = use_ip
    if is_heavy:
        _flush_vram(config)

    if use_ip:
        ref_fn = _copy_to_comfyui_input(reference_image, config,
                                         filename=f"factory_ref_{Path(reference_image).stem}.png")
        wf = _pulid_payload(prompt, ref_fn, config, style=style_suffix,
                            flux_w=flux_w, flux_h=flux_h)
        log("ComfyUI", f"Submit (PuLID): {Path(dest).stem}")
    elif use_anchor:
        anchor_fn = _copy_to_comfyui_input(anchor_image, config)
        wf = _ipadapter_style_payload(prompt, anchor_fn, config, style=style_suffix,
                                       flux_w=flux_w, flux_h=flux_h)
        log("ComfyUI", f"Submit (IPAdapter anchor): {Path(dest).stem}")
    else:
        wf = _flux_payload(prompt, config, style=style_suffix,
                           flux_w=flux_w, flux_h=flux_h)
        log("ComfyUI", f"Submit: {Path(dest).stem}")

    # Set unified filename prefix
    for nid, nd in wf.items():
        if nd.get("class_type") == "SaveImage":
            nd["inputs"]["filename_prefix"] = f"FACTORY_{tag}"

    # Heavy task polling time x2 (PuLID/IPAdapter model load + inference is slower)
    heavy_attempts = config["validation"]["comfyui_poll_max_attempts"] * 2 if is_heavy else None

    pid = _submit(wf, config)
    if not pid and is_heavy:
        fallback_reason = "PuLID" if use_ip else "IPAdapter"
        log("ComfyUI", f"{fallback_reason}Submit failed, falling back to plain Flux", "WARN")
        wf = _flux_payload(prompt, config, style=style_suffix,
                           flux_w=flux_w, flux_h=flux_h)
        for nid, nd in wf.items():
            if nd.get("class_type") == "SaveImage":
                nd["inputs"]["filename_prefix"] = f"FACTORY_{tag}"
        pid = _submit(wf, config)
        heavy_attempts = None  # Use normal timeout after fallback

    # Submit failed -> ComfyUI may have crashed, try restart and resubmit
    if not pid:
        if _restart_comfyui(config):
            wf = _flux_payload(prompt, config, style=style_suffix,
                               flux_w=flux_w, flux_h=flux_h)
            for nid, nd in wf.items():
                if nd.get("class_type") == "SaveImage":
                    nd["inputs"]["filename_prefix"] = f"FACTORY_{tag}"
            pid = _submit(wf, config)
            heavy_attempts = None
        if not pid:
            return None

    imgs = _poll(pid, config, max_attempts=heavy_attempts)

    # ComfyUI crash -> auto-restart -> resubmit
    if imgs == "__CRASHED__":
        if _restart_comfyui(config):
            wf = _flux_payload(prompt, config, style=style_suffix,
                               flux_w=flux_w, flux_h=flux_h)
            for nid, nd in wf.items():
                if nd.get("class_type") == "SaveImage":
                    nd["inputs"]["filename_prefix"] = f"FACTORY_{tag}"
            pid = _submit(wf, config)
            if pid:
                imgs = _poll(pid, config)
            else:
                imgs = None
        else:
            imgs = None

    # PuLID/IPAdapter execution failed (submit succeeded but image gen failed), fallback to plain Flux
    if not imgs and is_heavy:
        fallback_reason = "PuLID" if use_ip else "IPAdapter"
        log("ComfyUI", f"{fallback_reason}Execution failed, falling back to plain Flux", "WARN")
        wf = _flux_payload(prompt, config, style=style_suffix,
                           flux_w=flux_w, flux_h=flux_h)
        for nid, nd in wf.items():
            if nd.get("class_type") == "SaveImage":
                nd["inputs"]["filename_prefix"] = f"FACTORY_{tag}"
        pid = _submit(wf, config)
        if pid:
            imgs = _poll(pid, config)

    if not imgs or imgs == "__CRASHED__":
        return None

    r = _retrieve(imgs, dest, config)
    if r:
        global _RESTART_COUNT
        _RESTART_COUNT = 0  # Successful generation, reset restart counter
        log("ComfyUI", f"Complete: {Path(dest).name}", "OK")
    return r


def generate_multi_images(scene, scenes_dir, brand_color=None, flux_w=None, flux_h=None,
                          anchor_image=None):
    """Generate multiple sub-images for scenes with sub_prompts, return path list"""
    sid = scene["scene_id"]
    sub_prompts = scene.get("sub_prompts", [scene.get("flux_prompt", "")])
    ref_image = scene.get("ref_image")
    image_paths = []
    for j, sp in enumerate(sub_prompts):
        path = str(Path(scenes_dir) / f"scene_{sid:02d}_img_{j:02d}.png")
        result = generate_image(sp, path, reference_image=ref_image,
                                brand_color=brand_color, flux_w=flux_w, flux_h=flux_h,
                                anchor_image=anchor_image)
        if result:
            image_paths.append(result)
    return image_paths


# ============================================================
# img2vid: Static image -> short video clip (SVD / configurable model)
# ============================================================

def _img2vid_svd_payload(image_filename, config, seed=None, width=None, height=None):
    """SVD img2vid ComfyUI workflow

    Node chain: ImageOnlyCheckpointLoader -> SVD_img2vid_Conditioning
            → VideoLinearCFGGuidance → KSampler → VAEDecode → VHS_VideoCombine
    """
    if seed is None:
        seed = random.randint(1, 10**12)

    svd = config.get("img2vid", {}).get("svd", {})
    model_name = svd.get("model", "svd_xt.safetensors")
    frames = svd.get("frames", 25)
    fps_out = svd.get("fps", 8)
    steps = svd.get("steps", 20)
    cfg = svd.get("cfg", 2.5)
    motion = svd.get("motion_bucket_id", 60)
    width = width or svd.get("width", 576)
    height = height or svd.get("height", 1024)
    aug_level = svd.get("augmentation_level", 0.0)

    nodes = {
        "1": {"class_type": "ImageOnlyCheckpointLoader",
              "inputs": {"ckpt_name": model_name}},
        "2": {"class_type": "LoadImage",
              "inputs": {"image": image_filename}},
        "3": {"class_type": "SVD_img2vid_Conditioning",
              "inputs": {
                  "clip_vision": ["1", 1],
                  "init_image": ["2", 0],
                  "vae": ["1", 2],
                  "width": width, "height": height,
                  "video_frames": frames,
                  "motion_bucket_id": motion,
                  "fps": fps_out,
                  "augmentation_level": aug_level
              }},
        "4": {"class_type": "VideoLinearCFGGuidance",
              "inputs": {"model": ["1", 0], "min_cfg": 1.0}},
        "5": {"class_type": "KSampler",
              "inputs": {
                  "seed": seed, "steps": steps, "cfg": cfg,
                  "sampler_name": "euler", "scheduler": "karras",
                  "denoise": 1.0, "model": ["4", 0],
                  "positive": ["3", 0], "negative": ["3", 1],
                  "latent_image": ["3", 2]
              }},
        "6": {"class_type": "VAEDecode",
              "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "VHS_VideoCombine",
              "inputs": {
                  "images": ["6", 0],
                  "frame_rate": fps_out,
                  "loop_count": 0,
                  "filename_prefix": "FACTORY_I2V",
                  "format": "video/h264-mp4",
                  "pingpong": False,
                  "save_output": True
              }}
    }
    return nodes


def _img2vid_hunyuan_payload(image_filename, config, width=544, height=960, seed=None, motion_hint=None):
    """HunyuanVideo 1.5 Image-to-Video ComfyUI workflow

    Node chain: UNETLoader -> DualCLIPLoader -> CLIPVisionLoader -> LoadImage
            → CLIPVisionEncode → TextEncodeHunyuanVideo_ImageToVideo (pos)
            → CLIPTextEncode (neg) → VAELoader
            → HunyuanVideo15ImageToVideo → ModelSamplingSD3
            → KSampler → VAEDecodeTiled → VHS_VideoCombine
    """
    if seed is None:
        seed = random.randint(1, 10**12)

    hy = config.get("img2vid", {}).get("hunyuan", {})
    model = hy.get("model", "hunyuanvideo1.5_720p_i2v_cfg_distilled_fp8_scaled.safetensors")
    te1 = hy.get("text_encoder_1", "qwen_2.5_vl_7b_fp8_scaled.safetensors")
    te2 = hy.get("text_encoder_2", "byt5_small_glyphxl_fp16.safetensors")
    clip_v = hy.get("clip_vision", "sigclip_vision_patch14_384.safetensors")
    vae_name = hy.get("vae", "hunyuanvideo15_vae_fp16.safetensors")
    frames = hy.get("frames", 49)
    fps_out = hy.get("fps", 24)
    steps = hy.get("steps", 25)
    cfg = hy.get("cfg", 1.0)
    shift = hy.get("shift", 7.0)
    tile_size = hy.get("vae_tile_size", 256)
    temporal_size = hy.get("vae_temporal_size", 49)
    # weight_dtype valid values: default, fp8_e4m3fn, fp8_e4m3fn_fast, fp8_e5m2
    weight_dtype = hy.get("weight_dtype", "fp8_e4m3fn")

    nodes = {
        "1": {"class_type": "UNETLoader",
              "inputs": {"unet_name": model, "weight_dtype": weight_dtype}},
        "2": {"class_type": "DualCLIPLoader",
              "inputs": {"clip_name1": te1, "clip_name2": te2,
                         "type": "hunyuan_video_15"}},
        "3": {"class_type": "CLIPVisionLoader",
              "inputs": {"clip_name": clip_v}},
        "4": {"class_type": "LoadImage",
              "inputs": {"image": image_filename}},
        "5": {"class_type": "CLIPVisionEncode",
              "inputs": {"clip_vision": ["3", 0], "image": ["4", 0],
                         "crop": "center"}},
        "6": {"class_type": "TextEncodeHunyuanVideo_ImageToVideo",
              "inputs": {"clip": ["2", 0], "clip_vision_output": ["5", 0],
                         "prompt": motion_hint if motion_hint and motion_hint != "static" else "cinematic smooth motion high quality",
                         "image_interleave": 2}},
        "7": {"class_type": "CLIPTextEncode",
              "inputs": {"text": "", "clip": ["2", 0]}},
        "8": {"class_type": "VAELoader",
              "inputs": {"vae_name": vae_name}},
        "9": {"class_type": "HunyuanVideo15ImageToVideo",
              "inputs": {"positive": ["6", 0], "negative": ["7", 0],
                         "vae": ["8", 0],
                         "width": width, "height": height,
                         "length": frames, "batch_size": 1,
                         "start_image": ["4", 0],
                         "clip_vision_output": ["5", 0]}},
        "10": {"class_type": "ModelSamplingSD3",
               "inputs": {"model": ["1", 0], "shift": shift}},
        "11": {"class_type": "KSampler",
               "inputs": {"model": ["10", 0],
                          "positive": ["9", 0], "negative": ["9", 1],
                          "latent_image": ["9", 2],
                          "seed": seed, "steps": steps, "cfg": cfg,
                          "sampler_name": "euler", "scheduler": "simple",
                          "denoise": 1.0}},
        "12": {"class_type": "VAEDecodeTiled",
               "inputs": {"samples": ["11", 0], "vae": ["8", 0],
                          "tile_size": tile_size, "overlap": 64,
                          "temporal_size": temporal_size, "temporal_overlap": 8}},
        "13": {"class_type": "VHS_VideoCombine",
               "inputs": {"images": ["12", 0], "frame_rate": fps_out,
                          "loop_count": 0,
                          "filename_prefix": "FACTORY_I2V",
                          "format": "video/h264-mp4",
                          "pingpong": False, "save_output": True}}
    }
    return nodes


def _poll_video(pid, config, max_attempts=None, url=None):
    """Poll and wait for ComfyUI img2vid task to complete.
    VHS_VideoCombine output is in 'gifs' key (legacy naming).
    url: Specify ComfyUI instance URL, defaults to config value.
    """
    v = config["validation"]
    i2v_url = url or config.get("img2vid", {}).get("comfyui_url", config["api"]["comfyui_url"])
    # img2vid is much slower than image gen, default timeout x3
    attempts = max_attempts or v["comfyui_poll_max_attempts"] * 3
    interval = v["comfyui_poll_interval_sec"]

    consecutive_errors = 0
    for i in range(attempts):
        time.sleep(interval)
        try:
            r = requests.get(i2v_url + f"/history/{pid}", timeout=10, proxies=_NO_PROXY)
            consecutive_errors = 0
            if r.status_code == 200:
                d = r.json()
                if pid in d:
                    for _, o in d[pid].get("outputs", {}).items():
                        # VHS_VideoCombine → gifs key
                        if "gifs" in o:
                            return ("video", o["gifs"])
                        # Fallback: regular image output (frame sequence)
                        if "images" in o:
                            return ("frames", o["images"])
        except Exception:
            consecutive_errors += 1
            if consecutive_errors >= 5:
                log("ComfyUI", f"img2vid Consecutive {consecutive_errors}  consecutive connection failures, deemed crashed", "ERROR")
                return "__CRASHED__"
        if (i + 1) % 6 == 0:
            log("ComfyUI", f"img2vid Waiting...({(i+1)*interval}s)")
    log("ComfyUI", f"img2vid Poll timeout ({attempts * interval}s)", "ERROR")
    return None


def _retrieve_video(poll_result, dest, config):
    """Retrieve video file from ComfyUI output directory"""
    co = Path(config["paths"]["comfyui_output"])

    if not poll_result:
        return None

    output_type, items = poll_result

    if output_type == "video" and items:
        # VHS_VideoCombine directly outputs video file
        item = items[0]
        src = co / item.get("subfolder", "") / item.get("filename", "")
        if src.exists():
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            shutil.copy2(str(src), str(dest))
            return str(dest)

    if output_type == "frames" and items:
        # Frame sequence -> FFmpeg video synthesis
        frame_dir = Path(dest).parent / f"_frames_{Path(dest).stem}"
        frame_dir.mkdir(exist_ok=True, parents=True)
        fps = config.get("img2vid", {}).get("fps", 8)
        for idx, item in enumerate(items):
            src = co / item.get("subfolder", "") / item.get("filename", "")
            if src.exists():
                shutil.copy2(str(src), str(frame_dir / f"frame_{idx:04d}.png"))
        # FFmpeg synthesis
        ffmpeg = config["paths"].get("ffmpeg_bin", "ffmpeg")
        pattern = str(frame_dir / "frame_%04d.png")
        cmd = [ffmpeg, "-y", "-framerate", str(fps), "-i", pattern,
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", dest]
        r = __import__("subprocess").run(cmd, stdout=__import__("subprocess").PIPE,
                                          stderr=__import__("subprocess").PIPE)
        # Clean up frame directory
        shutil.rmtree(str(frame_dir), ignore_errors=True)
        if r.returncode == 0 and os.path.exists(dest):
            return str(dest)

    # Fallback: search for latest output
    for pattern_str in ("FACTORY_I2V*.mp4", "FACTORY_I2V*.webm"):
        fs = sorted(glob.glob(str(co / pattern_str)), key=os.path.getmtime, reverse=True)
        if fs:
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            shutil.copy2(fs[0], str(dest))
            return str(dest)
    return None


def _i2v_submit(wf, config, url=None):
    """Submit workflow to ComfyUI instance. url: Specify instance URL, defaults to config value."""
    i2v_url = url or config.get("img2vid", {}).get("comfyui_url", config["api"]["comfyui_url"])
    try:
        r = requests.post(
            i2v_url + "/prompt",
            json={"prompt": wf, "client_id": str(uuid.uuid4())},
            timeout=10, proxies=_NO_PROXY
        )
        if r.status_code == 200:
            return r.json().get("prompt_id")
        detail = ""
        try:
            detail = r.json().get("error", {}).get("details", "")
        except Exception:
            pass
        log("ComfyUI", f"img2vid Submit rejected({r.status_code}): {detail}", "ERROR")
    except Exception as e:
        log("ComfyUI", f"img2vid Connection failed ({i2v_url}): {e}", "ERROR")
    return None


def _i2v_flush(config, url=None):
    """Free ComfyUI instance VRAM. url: Specify instance URL, defaults to config value."""
    i2v_url = url or config.get("img2vid", {}).get("comfyui_url", config["api"]["comfyui_url"])
    try:
        requests.post(i2v_url + "/free",
                      json={"unload_models": True, "free_memory": True}, timeout=5,
                      proxies=_NO_PROXY)
    except Exception:
        pass


def generate_video_clip(image_path, dest, config=None, orientation="vertical", motion_hint=None):
    """Convert static image to short video clip via ComfyUI img2vid.
    Supports HunyuanVideo 1.5 (GPU0) and SVD-XT (GPU1) backends.

    Args:
        image_path: Input image path
        dest: Output video path (.mp4)
        config: Config (optional, auto-loaded)
        orientation: vertical/horizontal/square -> auto-adjusts output dimensions
    Returns:
        str: Video path on success, None on failure
    """
    if os.path.exists(dest) and os.path.getsize(dest) > 10000:
        from modules.utils import get_video_duration
        cached_dur = get_video_duration(dest, config or load_config())
        if cached_dur >= 1.5:
            log("ComfyUI", f"Video clip already exists: {Path(dest).name} ({cached_dur:.1f}s)", "SKIP")
            return dest
        else:
            log("ComfyUI", f"Cached video too short ({cached_dur:.1f}s < 1.5s)，deleting to regenerate: {Path(dest).name}", "WARN")
            os.remove(dest)

    if config is None:
        config = load_config()

    i2v_config = config.get("img2vid", {})
    if not i2v_config.get("enabled", False):
        return None

    if not os.path.exists(image_path):
        log("ComfyUI", f"img2vid Source image not found: {image_path}", "ERROR")
        return None

    backend = i2v_config.get("backend", "svd")

    if backend == "hunyuan":
        # HunyuanVideo uses primary ComfyUI instance (GPU 0, 16GB)
        i2v_url = i2v_config.get("comfyui_url", config["api"]["comfyui_url"])
        # HunyuanVideo dimensions must be divisible by 16
        hy_ori_dims = {
            "vertical":   {"width": 544,  "height": 960},
            "horizontal": {"width": 960,  "height": 544},
            "square":     {"width": 720,  "height": 720},
        }
        dims = hy_ori_dims.get(orientation, hy_ori_dims["vertical"])
    else:
        # SVD backend uses separate instance (GPU 1)
        i2v_url = i2v_config.get("svd", {}).get("comfyui_url",
                   i2v_config.get("comfyui_url", config["api"]["comfyui_url"]))
        svd_ori_dims = {
            "vertical":   {"width": 576,  "height": 1024},
            "horizontal": {"width": 1024, "height": 576},
            "square":     {"width": 768,  "height": 768},
        }
        dims = svd_ori_dims.get(orientation, svd_ori_dims["vertical"])

    # Check if ComfyUI instance is online, auto-restart if crashed
    if not _is_comfyui_alive(i2v_url, config):
        log("ComfyUI", f"img2vid ({backend}) Instance offline ({i2v_url})，Attempting auto-restart...", "WARN")
        if not _restart_comfyui(config):
            log("ComfyUI", f"img2vid ({backend}) Auto-restart failed", "ERROR")
            return None

    # Copy source image to ComfyUI input directory
    img_fn = _copy_to_comfyui_input(
        image_path, config,
        filename=f"factory_i2v_{Path(image_path).stem}.png"
    )

    # Free VRAM (img2vid model differs from Flux, must unload old model)
    _i2v_flush(config, url=i2v_url)

    # Build workflow
    if backend == "hunyuan":
        wf = _img2vid_hunyuan_payload(img_fn, config, dims["width"], dims["height"], motion_hint=motion_hint)
    else:
        wf = _img2vid_svd_payload(img_fn, config, width=dims["width"], height=dims["height"])

    pid = _i2v_submit(wf, config, url=i2v_url)
    if not pid:
        # Submit failure may be residual state, try restart once more
        if _restart_comfyui(config):
            _i2v_flush(config, url=i2v_url)
            pid = _i2v_submit(wf, config, url=i2v_url)
        if not pid:
            log("ComfyUI", f"img2vid ({backend}) Submitfailed", "ERROR")
            return None

    log("ComfyUI", f"img2vid ({backend}) Submit: {Path(image_path).stem} → {Path(dest).name}")

    # Poll and wait (HunyuanVideo ~50s/step, 25 steps ~20min, first run also loads model)
    hy_attempts = config["validation"]["comfyui_poll_max_attempts"] * 8 if backend == "hunyuan" else None
    poll_result = _poll_video(pid, config, max_attempts=hy_attempts, url=i2v_url)

    # ComfyUI crash -> auto-restart -> resubmit (retry once only)
    if poll_result == "__CRASHED__":
        log("ComfyUI", f"img2vid ({backend}) ComfyUI crashed during execution, trying restart and retry...", "WARN")
        if _restart_comfyui(config):
            _i2v_flush(config, url=i2v_url)
            pid = _i2v_submit(wf, config, url=i2v_url)
            if pid:
                log("ComfyUI", f"img2vid ({backend}) retry: {Path(image_path).stem}")
                poll_result = _poll_video(pid, config, max_attempts=hy_attempts, url=i2v_url)
            else:
                poll_result = None

    if not poll_result or poll_result == "__CRASHED__":
        return None

    # Retrieve result
    video_path = _retrieve_video(poll_result, dest, config)
    if video_path:
        from modules.utils import get_video_duration

        # Trim head/tail still frames (HunyuanVideo output has startup/ending phases)
        be_cfg = i2v_config.get(backend, {})
        trim_head = be_cfg.get("trim_head_sec", 0)
        trim_tail = be_cfg.get("trim_tail_sec", 0)
        if trim_head > 0 or trim_tail > 0:
            raw_dur = get_video_duration(video_path, config)
            trim_end = max(0, raw_dur - trim_tail)
            if trim_end > trim_head + 0.5:  # at least 0.5s remaining after trim
                trimmed = video_path + ".trimmed.mp4"
                ffmpeg_bin = config.get("paths", {}).get("ffmpeg_bin", "ffmpeg")
                tr = subprocess.run(
                    [ffmpeg_bin, "-y", "-i", video_path,
                     "-ss", f"{trim_head:.3f}", "-to", f"{trim_end:.3f}",
                     "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                     "-an", trimmed],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE
                )
                if tr.returncode == 0 and os.path.exists(trimmed) and os.path.getsize(trimmed) > 5000:
                    os.replace(trimmed, video_path)
                    log("ComfyUI", f"Trimmed head/tail still frames: -{trim_head}shead -{trim_tail}stail "
                        f"({raw_dur:.1f}s → {trim_end - trim_head:.1f}s)")
                else:
                    # Trim failed, keep original
                    if os.path.exists(trimmed):
                        os.remove(trimmed)

        # Validate generated video duration >= 1.5s，discard if too short
        vid_dur = get_video_duration(video_path, config)
        if vid_dur < 1.5:
            log("ComfyUI", f"img2vid ({backend}) output too short ({vid_dur:.1f}s < 1.5s)，discarded: {Path(dest).name}", "WARN")
            os.remove(video_path)
            return None
        global _RESTART_COUNT
        _RESTART_COUNT = 0  # Successful generation, reset restart counter
        size_kb = os.path.getsize(video_path) // 1024
        log("ComfyUI", f"img2vid ({backend}) Complete: {Path(dest).name} ({size_kb}KB, {vid_dur:.1f}s)", "OK")
    return video_path
