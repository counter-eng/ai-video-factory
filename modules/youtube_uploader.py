# -*- coding: utf-8 -*-
"""modules/youtube_uploader.py -- YouTube Data API v3 upload + scheduled publishing

Multi-channel support, OAuth token auto-renewal.
First use requires browser auth, refresh_token persisted afterwards.

Scheduling strategy:
- Long videos: EN -> UTC 15:00, localized -> UTC 10:00
- Shorts: 08:00, 12:00, 16:00, 20:00 UTC rotation
- Minimum 2-hour buffer, uploaded as private + publishAt for scheduled release

Note: uses requests instead of httplib2 (httplib2 may have proxy issues)
"""
import os, json, time, subprocess, requests
from pathlib import Path
from datetime import datetime, timedelta, timezone
from modules.utils import load_config, log

FACTORY_ROOT = str(Path(__file__).resolve().parent.parent)

# ── OAuth constants ──
_SCOPES = ["https://www.googleapis.com/auth/youtube.upload",
           "https://www.googleapis.com/auth/youtube",
           "https://www.googleapis.com/auth/youtube.force-ssl"]
_CLIENT_SECRETS = Path(Path(FACTORY_ROOT) / "credentials" / "client_secret.json")
_TOKEN_DIR = Path(Path(FACTORY_ROOT) / "credentials" / "youtube")

# Channel mapping: language -> token file
# Map language to OAuth token file
# Select the appropriate channel during authorization
_CHANNEL_MAP = {
    "en":    _TOKEN_DIR / "token_en.json",      # Your Channel Name EN
    "zh-tw": _TOKEN_DIR / "token_tw.json",      # Your Channel Name
    "zh-cn": _TOKEN_DIR / "token_tw.json",      # Secondary language channel
}

# YouTube API base URLs
_API_BASE = "https://www.googleapis.com"
_UPLOAD_BASE = "https://www.googleapis.com/upload/youtube/v3"
_API_V3 = "https://www.googleapis.com/youtube/v3"

# Upload config
_CHUNK_SIZE = 5 * 1024 * 1024  # 5MB chunks
_REQUEST_TIMEOUT = 300          # Single request timeout 300s
_MAX_RETRIES = 15               # Max retry count


# ============================================================
# Scheduling logic
# ============================================================

def _next_schedule_time(channel="en", is_short=False):
    """Calculate next available publish time slot

    Long video: EN -> UTC 15:00 (US West 8am/East 10am), TW -> UTC 10:00 (Beijing 18:00)
    Shorts: rotate through 08:00, 12:00, 16:00, 20:00 UTC
    Minimum 2-hour buffer for YouTube processing.
    """
    now = datetime.now(timezone.utc)
    ready_time = now + timedelta(hours=2)

    if is_short:
        target_hours = [8, 12, 16, 20]
    else:
        target_hours = [15] if channel == "en" else [10]

    base_date = now.replace(hour=0, minute=0, second=0, microsecond=0)
    for d in range(3):
        current_date = base_date + timedelta(days=d)
        for h in target_hours:
            slot = current_date + timedelta(hours=h)
            if slot > ready_time:
                return slot.isoformat().replace("+00:00", "Z")
    return None


def _is_short(video_path):
    """Detect if video is a Short (<=180s) via ffprobe"""
    config = load_config()
    ffprobe = config["paths"].get("ffprobe_bin", "ffprobe")
    try:
        r = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10)
        dur = float(r.stdout.strip())
        return dur <= 180
    except Exception:
        return False


# ============================================================
# OAuth
# ============================================================

def _get_credentials(language="en"):
    """Get OAuth credentials, first run opens browser for auth"""
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from google.auth.transport.requests import Request

    token_path = _CHANNEL_MAP.get(language, _CHANNEL_MAP["en"])
    creds = None

    if token_path.exists():
        try:
            creds = Credentials.from_authorized_user_file(str(token_path), _SCOPES)
        except Exception:
            creds = None

    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            token_path.write_text(creds.to_json(), encoding="utf-8")
        except Exception as e:
            log("YouTube", f"Token refresh failed: {e}，re-authorizing", "WARN")
            creds = None

    if not creds or not creds.valid:
        log("YouTube", f"First-time auth ({language})，please complete login in browser...")
        # Ensure localhost/127.0.0.1 bypasses proxy
        no_proxy = os.environ.get("NO_PROXY", "")
        if "localhost" not in no_proxy:
            os.environ["NO_PROXY"] = "localhost,127.0.0.1," + no_proxy
        flow = InstalledAppFlow.from_client_secrets_file(
            str(_CLIENT_SECRETS), _SCOPES)
        creds = flow.run_local_server(
            host="127.0.0.1", port=18976, open_browser=True,
            timeout_seconds=180,
        )
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text(creds.to_json(), encoding="utf-8")
        log("YouTube", f"Auth successful, token saved: {token_path.name}", "OK")

    return creds


def _get_auth_headers(creds):
    """Get request headers with access_token, auto-refresh if needed"""
    from google.auth.transport.requests import Request
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
    return {"Authorization": f"Bearer {creds.token}"}


# ============================================================
# YouTube API operations via requests
# ============================================================

def _api_request(method, url, creds, session=None, **kwargs):
    """API request with auth and retry"""
    s = session or requests.Session()
    kwargs.setdefault("timeout", _REQUEST_TIMEOUT)

    for attempt in range(3):
        auth_headers = _get_auth_headers(creds)
        # Merge auth headers into request headers (without mutating original kwargs)
        req_headers = dict(kwargs.get("headers", {}))
        req_headers.update(auth_headers)
        kwargs["headers"] = req_headers

        try:
            resp = s.request(method, url, **kwargs)
            if resp.status_code == 401:
                # Token expired, force refresh
                from google.auth.transport.requests import Request
                creds.refresh(Request())
                continue
            if resp.status_code >= 400:
                log("YouTube", f"API response {resp.status_code}: {resp.text[:300]}", "WARN")
            return resp
        except Exception as e:
            if attempt < 2:
                wait = 2 ** (attempt + 1)
                log("YouTube", f"API request error (retry {attempt+1}/3, wait {wait}s): {e}", "WARN")
                time.sleep(wait)
            else:
                log("YouTube", f"API request final failure: {e}", "ERROR")
                raise
    return None


def _resumable_upload(video_path, body, creds, session):
    """YouTube Resumable upload (pure requests implementation)

    Flow:
    1. POST to upload endpoint, get resumable upload URI
    2. PUT chunked upload video data
    3. Last chunk returns video info
    """
    video_path = Path(video_path)
    file_size = video_path.stat().st_size

    # Step 1: Initialize resumable upload
    init_url = f"{_UPLOAD_BASE}/videos?uploadType=resumable&part=snippet,status"
    headers = _get_auth_headers(creds)
    headers.update({
        "Content-Type": "application/json; charset=UTF-8",
        "X-Upload-Content-Length": str(file_size),
        "X-Upload-Content-Type": "video/mp4",
    })

    for attempt in range(3):
        try:
            resp = session.post(init_url, json=body, headers=headers,
                                timeout=_REQUEST_TIMEOUT)
            if resp.status_code == 200:
                upload_url = resp.headers["Location"]
                break
            else:
                log("YouTube", f"Upload init failed ({resp.status_code}): {resp.text[:200]}", "ERROR")
                if attempt < 2:
                    time.sleep(5)
                else:
                    return None
        except Exception as e:
            log("YouTube", f"Upload init error: {e}", "WARN")
            if attempt < 2:
                time.sleep(5)
            else:
                return None

    log("YouTube", f"Upload session created, starting chunked upload ({file_size / 1048576:.0f}MB)...")

    # Step 2: Chunked upload
    with open(video_path, "rb") as f:
        offset = 0
        retries = 0
        last_progress = -1

        while offset < file_size:
            chunk_end = min(offset + _CHUNK_SIZE, file_size)
            chunk_data = f.read(chunk_end - offset)
            content_range = f"bytes {offset}-{chunk_end - 1}/{file_size}"

            chunk_headers = {
                "Content-Type": "video/mp4",
                "Content-Length": str(len(chunk_data)),
                "Content-Range": content_range,
            }

            try:
                resp = session.put(
                    upload_url, data=chunk_data, headers=chunk_headers,
                    timeout=_REQUEST_TIMEOUT)

                if resp.status_code in (200, 201):
                    # Upload complete
                    return resp.json()
                elif resp.status_code == 308:
                    # Chunk received, continue
                    # Get uploaded bytes from Range header
                    range_header = resp.headers.get("Range", "")
                    if range_header:
                        uploaded = int(range_header.split("-")[1]) + 1
                        offset = uploaded
                        f.seek(offset)
                    else:
                        offset = chunk_end

                    retries = 0
                    pct = int(offset / file_size * 100)
                    if pct >= last_progress + 5:
                        log("YouTube", f"Upload progress: {pct}% ({offset / 1048576:.0f}/{file_size / 1048576:.0f}MB)")
                        last_progress = pct
                else:
                    log("YouTube", f"Chunk upload error response ({resp.status_code}): {resp.text[:200]}", "WARN")
                    retries += 1
                    if retries > _MAX_RETRIES:
                        log("YouTube", f"Upload failed after retrying {_MAX_RETRIES} retries", "ERROR")
                        return None
                    wait = min(2 ** retries, 60)
                    log("YouTube", f"Waiting {wait}s before retry ({retries}/{_MAX_RETRIES})...")
                    time.sleep(wait)

                    # Query upload progress
                    resume_resp = session.put(
                        upload_url,
                        headers={"Content-Range": f"bytes */{file_size}"},
                        timeout=_REQUEST_TIMEOUT)
                    if resume_resp.status_code == 308:
                        range_h = resume_resp.headers.get("Range", "")
                        if range_h:
                            offset = int(range_h.split("-")[1]) + 1
                            f.seek(offset)

            except Exception as e:
                retries += 1
                if retries > _MAX_RETRIES:
                    log("YouTube", f"Upload failed after retrying {_MAX_RETRIES} retries: {e}", "ERROR")
                    return None
                wait = min(2 ** retries, 60)
                log("YouTube", f"Chunk upload error (retry {retries}/{_MAX_RETRIES}, wait {wait}s): {e}", "WARN")
                time.sleep(wait)

                # Query upload progress for resume
                try:
                    resume_resp = session.put(
                        upload_url,
                        headers={"Content-Range": f"bytes */{file_size}"},
                        timeout=_REQUEST_TIMEOUT)
                    if resume_resp.status_code == 308:
                        range_h = resume_resp.headers.get("Range", "")
                        if range_h:
                            offset = int(range_h.split("-")[1]) + 1
                            f.seek(offset)
                            log("YouTube", f"Resuming upload from {offset / 1048576:.0f}MB")
                except Exception:
                    pass  # Query failed, retry with current offset

    return None


# ============================================================
# Upload
# ============================================================

def upload_video(video_path, title, description, tags=None,
                 language="en", schedule=True,
                 thumbnail_path=None, srt_path=None,
                 category_id="28", publish_at=None,
                 playlist_id=None, pinned_comment=None):
    """Upload video to YouTube with scheduled publishing

    Args:
        video_path:      Path to mp4 file
        title:           Video title
        description:     Video description
        tags:            Tag list
        language:        "en" / "zh-tw" / "zh-cn" -> determines target channel
        schedule:        True=scheduled publish, False=private
        thumbnail_path:  Thumbnail path (optional)
        srt_path:        Subtitle file path (optional)
        category_id:     YouTube category (28=Science & Technology)
        publish_at:      External publish time ISO 8601 (overrides internal scheduling)
        playlist_id:     Playlist ID (optional, auto-add after upload)
        pinned_comment:  Pinned comment text (optional)
    Returns:
        {"video_id": str, "publish_at": str, "url": str} or None
    """
    video_path = Path(video_path)
    if not video_path.exists():
        log("YouTube", f"Video file not found: {video_path}", "ERROR")
        return None

    creds = _get_credentials(language)
    session = requests.Session()

    # Detect short video
    short = _is_short(video_path)
    channel = "en" if language == "en" else "cn"

    # Schedule: prefer external time, otherwise compute internally
    if not publish_at and schedule:
        publish_at = _next_schedule_time(channel, is_short=short)

    # Add #Shorts to Shorts title
    if short:
        if "#Shorts" not in title and "#shorts" not in title:
            title = f"{title} #Shorts"

    # Language tag
    default_lang = "en" if language == "en" else "zh-Hant" if language == "zh-tw" else "zh-Hans"

    body = {
        "snippet": {
            "title": title[:100],
            "description": description[:5000],
            "tags": (tags or [])[:500],
            "categoryId": category_id,
            "defaultLanguage": default_lang,
            "defaultAudioLanguage": default_lang,
        },
        "status": {
            "privacyStatus": "private",
            "selfDeclaredMadeForKids": False,
        }
    }
    if publish_at:
        body["status"]["publishAt"] = publish_at

    size_mb = video_path.stat().st_size / 1048576
    sched_info = f" → scheduled {publish_at}" if publish_at else ""
    log("YouTube", f"Uploading: {title[:50]}... ({size_mb:.0f}MB){sched_info}")

    # Resumable upload via requests
    response = _resumable_upload(video_path, body, creds, session)

    if not response or "id" not in response:
        log("YouTube", "Upload failed: no video_id returned", "ERROR")
        return None

    video_id = response["id"]
    url = f"https://youtu.be/{video_id}"
    log("YouTube", f"Upload complete: {url}", "OK")

    # Set thumbnail
    if thumbnail_path and Path(thumbnail_path).exists():
        try:
            mime = "image/jpeg" if str(thumbnail_path).lower().endswith(".jpg") else "image/png"
            thumb_url = f"{_UPLOAD_BASE}/thumbnails/set?videoId={video_id}"
            with open(thumbnail_path, "rb") as f:
                resp = _api_request("POST", thumb_url, creds, session,
                                    data=f.read(),
                                    headers={"Content-Type": mime})
            if resp and resp.status_code == 200:
                log("YouTube", "Thumbnail set", "OK")
            else:
                log("YouTube", f"Thumbnail set failed: {resp.status_code if resp else 'no response'}", "WARN")
        except Exception as e:
            log("YouTube", f"Thumbnail set failed: {e}", "WARN")

    # Upload captions
    if srt_path and Path(srt_path).exists():
        try:
            caption_lang = "en" if language == "en" else "zh-Hant" if language == "zh-tw" else "zh-Hans"
            caption_url = (f"{_UPLOAD_BASE}/captions?uploadType=multipart&part=snippet")
            caption_meta = json.dumps({
                "snippet": {"videoId": video_id, "language": caption_lang, "name": ""}
            })
            # Multipart upload
            from requests_toolbelt import MultipartEncoder
            m = MultipartEncoder(fields={
                "": (None, caption_meta, "application/json"),
                "media": (Path(srt_path).name, open(srt_path, "rb"), "application/x-subrip"),
            })
            resp = _api_request("POST", caption_url, creds, session,
                                data=m, headers={"Content-Type": m.content_type})
            if resp and resp.status_code == 200:
                log("YouTube", "Captions uploaded", "OK")
            else:
                log("YouTube", f"Caption upload failed: {resp.status_code if resp else 'no response'}", "WARN")
        except ImportError:
            # No requests_toolbelt, skip captions
            log("YouTube", "Caption upload skipped (requires pip install requests-toolbelt)", "WARN")
        except Exception as e:
            log("YouTube", f"Caption upload failed: {e}", "WARN")

    # Add to playlist
    if playlist_id:
        try:
            pl_url = f"{_API_V3}/playlistItems?part=snippet"
            pl_body = {
                "snippet": {
                    "playlistId": playlist_id,
                    "resourceId": {"kind": "youtube#video", "videoId": video_id}
                }
            }
            resp = _api_request("POST", pl_url, creds, session, json=pl_body)
            if resp and resp.status_code == 200:
                log("YouTube", f"Added to playlist: {playlist_id}", "OK")
            else:
                log("YouTube", f"Playlist add failed: {resp.status_code if resp else 'no response'}", "WARN")
        except Exception as e:
            log("YouTube", f"Playlist add failed: {e}", "WARN")

    # Pinned comment
    if pinned_comment:
        try:
            comment_url = f"{_API_V3}/commentThreads?part=snippet"
            comment_body = {
                "snippet": {
                    "videoId": video_id,
                    "topLevelComment": {
                        "snippet": {"textOriginal": pinned_comment}
                    }
                }
            }
            resp = _api_request("POST", comment_url, creds, session, json=comment_body)
            if resp and resp.status_code == 200:
                log("YouTube", "Pinned comment posted", "OK")
            else:
                log("YouTube", f"Pinned comment failed: {resp.status_code if resp else 'no response'}", "WARN")
        except Exception as e:
            log("YouTube", f"Pinned comment failed: {e}", "WARN")

    return {"video_id": video_id, "publish_at": publish_at, "url": url}


def upload_from_seo(video_path, seo_path, language="en",
                    schedule=True, thumbnail_path=None, srt_path=None):
    """Read title/description/tags from SEO json file and upload directly

    Convenience interface for automated upload integration.
    """
    seo_path = Path(seo_path)
    if not seo_path.exists():
        log("YouTube", f"SEO file not found: {seo_path}", "ERROR")
        return None

    seo = json.loads(seo_path.read_text(encoding="utf-8"))
    title = seo.get("title", "Untitled")
    desc = seo.get("description", "")
    tags = seo.get("tags", seo.get("hashtags", []))
    tags = [t.lstrip("#") for t in tags]

    return upload_video(
        video_path=video_path, title=title, description=desc,
        tags=tags, language=language, schedule=schedule,
        thumbnail_path=thumbnail_path, srt_path=srt_path,
    )


def authorize_channel(language="en"):
    """Manually trigger channel auth (for initial setup or re-auth)"""
    creds = _get_credentials(language)
    resp = _api_request("GET", f"{_API_V3}/channels?part=snippet&mine=true",
                        creds)
    if resp and resp.status_code == 200:
        items = resp.json().get("items", [])
        if items:
            ch = items[0]["snippet"]
            log("YouTube", f"Authorized channel: {ch['title']}", "OK")
            return ch["title"]
    return None
