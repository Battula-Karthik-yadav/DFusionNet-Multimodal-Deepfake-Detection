# #utils/detect_type.py
# import mimetypes
# import subprocess
# from pathlib import Path
#
# def detect_input_type(file_path: str) -> str:
#     """
#     Detects whether the uploaded file is image, audio, video, or multimedia (video+audio).
#     Logs warnings if ffprobe or file detection fails.
#     """
#     path = Path(file_path)
#     ext = path.suffix.lower()
#
#     image_exts = [".jpg", ".jpeg", ".png"]
#     audio_exts = [".wav", ".flac", ".mp3"]
#     video_exts = [".mp4", ".avi", ".mov", ".mkv"]
#
#     if ext in image_exts:
#         return "image"
#
#     elif ext in audio_exts:
#         return "audio"
#
#     elif ext in video_exts:
#         try:
#             cmd = [
#                 "ffprobe", "-v", "error",
#                 "-select_streams", "a",
#                 "-show_entries", "stream=codec_type",
#                 "-of", "default=nokey=1:noprint_wrappers=1",
#                 str(path)
#             ]
#             result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
#             has_audio = "audio" in result.stdout
#
#             print(f"🔍 [ffprobe] File: {path.name}, has_audio={has_audio}, stdout={result.stdout.strip()}")
#
#             return "multimedia" if has_audio else "video"
#
#         except FileNotFoundError:
#             print("⚠️ ffprobe not found. Install ffmpeg for better video detection.")
#             return "video"
#
#         except Exception as e:
#             print(f"⚠️ ffprobe failed for {path.name}: {e}")
#             return "video"
#
#     # Fallback to MIME detection
#     mime_type, _ = mimetypes.guess_type(file_path)
#     if mime_type:
#         if mime_type.startswith("image/"):
#             return "image"
#         elif mime_type.startswith("audio/"):
#             return "audio"
#         elif mime_type.startswith("video/"):
#             return "video"
#
#     print(f"⚠️ Unknown file type: {path}")
#     return "unknown"
# utils/detect_type.py
# Robust file type detection using extension, mimetype and ffprobe when available.

import mimetypes
import subprocess
from pathlib import Path
import logging

logger = logging.getLogger("uvicorn.error")


def detect_input_type(file_path: str) -> str:
    """
    Returns: "image", "audio", "video", "multimedia", or "unknown".
    Uses extension first, then ffprobe to detect audio inside container formats.
    """
    path = Path(file_path)
    ext = path.suffix.lower()

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    audio_exts = {".wav", ".flac", ".mp3", ".m4a", ".aac"}
    video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

    try:
        if ext in image_exts:
            return "image"
        if ext in audio_exts:
            return "audio"
        if ext in video_exts:
            # try ffprobe to check for audio stream
            try:
                cmd = [
                    "ffprobe", "-v", "error",
                    "-select_streams", "a",
                    "-show_entries", "stream=codec_type",
                    "-of", "default=nokey=1:noprint_wrappers=1",
                    str(path)
                ]
                result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                has_audio = "audio" in (result.stdout or "")
                logger.debug("[ffprobe] %s has_audio=%s stdout=%s", path.name, has_audio, result.stdout.strip())
                return "multimedia" if has_audio else "video"
            except FileNotFoundError:
                logger.warning("ffprobe not found. Skipping audio probe.")
                return "video"
            except Exception as e:
                logger.warning("ffprobe failed for %s: %s", path.name, e)
                return "video"

        # fallback to mimetype
        mime_type, _ = mimetypes.guess_type(file_path)
        if mime_type:
            if mime_type.startswith("image/"):
                return "image"
            if mime_type.startswith("audio/"):
                return "audio"
            if mime_type.startswith("video/"):
                return "video"

        logger.warning("Unknown file type for %s", path)
        return "unknown"
    except Exception as e:
        logger.exception("Error detecting type for %s: %s", file_path, e)
        return "unknown"
