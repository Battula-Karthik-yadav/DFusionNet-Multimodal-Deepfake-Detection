# #app/routes/video_route.py
# from fastapi import APIRouter, Request, File, UploadFile
# from fastapi.responses import HTMLResponse, JSONResponse
# from fastapi.templating import Jinja2Templates
# from pathlib import Path
# from utils.detect_type import detect_input_type
# import shutil, asyncio
#
# templates = Jinja2Templates(directory="app/templates")
# router = APIRouter(prefix="/video", tags=["Video"])
#
# UPLOAD_DIR = Path("uploads/video")
# UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
#
# MODEL_CACHE = {}
#
# def get_model(model_key: str):
#     """Return model from cache or import dynamically."""
#     if model_key in MODEL_CACHE:
#         return MODEL_CACHE[model_key]
#
#     if model_key == "video":
#         from pipelines.video_pipeline import infer_video
#         MODEL_CACHE[model_key] = infer_video
#         return infer_video
#
#     elif model_key == "multimedia":
#         from pipelines.multimedia_pipeline import infer_multimedia
#         MODEL_CACHE[model_key] = infer_multimedia
#         return infer_multimedia
#
#     else:
#         raise ValueError(f"Unknown model key: {model_key}")
#
#
# @router.get("/", response_class=HTMLResponse)
# async def video_page(request: Request):
#     """Serve the video.html page."""
#     return templates.TemplateResponse("video.html", {"request": request})
#
#
# @router.post("/predict")
# async def predict_video(file: UploadFile = File(...)):
#     """Handle video upload and prediction."""
#     out_path = UPLOAD_DIR / file.filename
#
#     # Validate file extension
#     if not file.filename.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
#         return JSONResponse({"error": "Invalid file type. Please upload a video."}, status_code=400)
#
#     # Delete if already exists
#     if out_path.exists():
#         out_path.unlink()
#
#     # Save uploaded file
#     try:
#         with open(out_path, "wb") as f:
#             shutil.copyfileobj(file.file, f)
#     except Exception as e:
#         return JSONResponse({"error": f"Failed to save file: {str(e)}"}, status_code=500)
#     finally:
#         file.file.close()
#
#     # Detect type (video or multimedia) and run inference
#     try:
#         input_type = detect_input_type(str(out_path))
#         infer_func = get_model(input_type)
#         result = await asyncio.to_thread(infer_func, str(out_path))
#     except Exception as e:
#         return JSONResponse({"error": f"Inference failed: {str(e)}"}, status_code=500)
#     finally:
#         # Clean up uploaded file
#         if out_path.exists():
#             out_path.unlink()
#
#     # Ensure output format is clean
#     if not isinstance(result, dict):
#         result = {"label": "Unknown", "confidence": 0}
#
#     return JSONResponse(result)
# app/routes/video_route.py
from fastapi import APIRouter, Request, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pathlib import Path
from utils.detect_type import detect_input_type
import shutil
import asyncio
import logging
import os

router = APIRouter(prefix="/video", tags=["Video"])

# --- Paths ---
BASE_DIR = Path(os.path.dirname(os.path.dirname(__file__)))
TEMPLATE_DIR = BASE_DIR / "templates"
UPLOAD_DIR = BASE_DIR / "uploads" / "video"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

templates = Jinja2Templates(directory=str(TEMPLATE_DIR))

# --- Logger ---
logger = logging.getLogger("uvicorn.error")

# --- Model cache ---
MODEL_CACHE = {}

def get_model(model_key: str):
    """Return model function from cache or import dynamically."""
    if model_key in MODEL_CACHE:
        return MODEL_CACHE[model_key]

    try:
        if model_key == "video":
            from pipelines.video_pipeline import infer_video
            MODEL_CACHE[model_key] = infer_video
            return infer_video

        elif model_key == "multimedia":
            from pipelines.multimedia_pipeline import infer_multimedia
            MODEL_CACHE[model_key] = infer_multimedia
            return infer_multimedia

        else:
            raise ValueError(f"Unknown model key: {model_key}")
    except Exception as e:
        logger.exception("Failed to load model for key '%s': %s", model_key, e)
        raise


# --- Routes ---
@router.get("/", response_class=HTMLResponse)
async def video_page(request: Request):
    """Serve the video.html page."""
    logger.info("Video upload page accessed from %s", request.client.host)
    return templates.TemplateResponse("video.html", {"request": request})


@router.post("/predict")
async def predict_video(file: UploadFile = File(...)):
    """Handle video upload and prediction."""
    filename = Path(file.filename).name  # sanitize filename
    out_path = UPLOAD_DIR / filename

    # Validate file extension
    if not filename.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
        logger.warning("Invalid file type uploaded: %s", filename)
        return JSONResponse({"error": "Invalid file type. Please upload a video."}, status_code=400)

    # Delete existing file if exists
    if out_path.exists():
        logger.warning("Existing file %s removed", filename)
        out_path.unlink()

    # Save uploaded file safely
    try:
        with out_path.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        logger.info("Video file %s saved to %s", filename, out_path)
    except Exception as e:
        logger.exception("Failed to save uploaded video: %s", e)
        return JSONResponse({"error": f"Failed to save file: {str(e)}"}, status_code=500)
    finally:
        file.file.close()

    # Detect type and run inference
    try:
        input_type = detect_input_type(str(out_path))
        logger.info("Detected input type for %s: %s", filename, input_type)

        infer_func = get_model(input_type)
        result = await asyncio.to_thread(infer_func, str(out_path))
        logger.info("Inference completed for %s", filename)
    except Exception as e:
        logger.exception("Inference failed for %s: %s", filename, e)
        return JSONResponse({"error": f"Inference failed: {str(e)}"}, status_code=500)
    finally:
        # Cleanup
        if out_path.exists():
            out_path.unlink()
            logger.info("File %s deleted after inference", filename)

    # Ensure output format
    if not isinstance(result, dict):
        logger.warning("Inference result for %s not in dict format", filename)
        result = {"label": "Unknown", "confidence": 0}

    return JSONResponse(result)
