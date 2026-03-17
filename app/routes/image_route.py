# #app/routes/image_route.py
#
# from fastapi import APIRouter, Request, File, UploadFile
# from fastapi.responses import HTMLResponse, JSONResponse
# from fastapi.templating import Jinja2Templates
# from pathlib import Path
# import shutil
# from pipelines.image_pipeline import infer_image_from_path
#
# templates = Jinja2Templates(directory="app/templates")
# router = APIRouter(prefix="/image", tags=["Image"])
#
# UPLOAD_DIR = Path("uploads/image")
# UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
#
# @router.get("/", response_class=HTMLResponse)
# async def image_page(request: Request):
#     return templates.TemplateResponse("image.html", {"request": request})
#
# @router.post("/predict")
# async def predict_image(file: UploadFile = File(...)):
#     out_path = UPLOAD_DIR / file.filename
#
#     # Delete existing file if it exists
#     if out_path.exists():
#         out_path.unlink()  # remove the file
#
#     # Save uploaded file safely
#     try:
#         with open(out_path, "wb") as f:
#             shutil.copyfileobj(file.file, f)
#     except Exception as e:
#         return JSONResponse({"error": f"Failed to save file: {str(e)}"}, status_code=500)
#     finally:
#         file.file.close()  # make sure the uploaded file is closed
#
#     # Run inference
#     try:
#         result = infer_image_from_path(str(out_path))
#     except Exception as e:
#         return JSONResponse({"error": f"Inference failed: {str(e)}"}, status_code=500)
#     finally:
#         # Optional: delete file after inference to save space
#         if out_path.exists():
#             out_path.unlink()
#
#     return JSONResponse(result)
# app/routes/image_route.py
from fastapi import APIRouter, Request, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pathlib import Path
import shutil
import logging
import os

from pipelines.image_pipeline import infer_image_from_path

router = APIRouter(prefix="/image", tags=["Image"])

# --- Paths ---
BASE_DIR = Path(os.path.dirname(os.path.dirname(__file__)))
TEMPLATE_DIR = BASE_DIR / "templates"
UPLOAD_DIR = BASE_DIR / "uploads" / "image"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

templates = Jinja2Templates(directory=str(TEMPLATE_DIR))

# --- Logger ---
logger = logging.getLogger("uvicorn.error")

# --- Routes ---
@router.get("/", response_class=HTMLResponse)
async def image_page(request: Request):
    logger.info("Image upload page accessed from %s", request.client.host)
    return templates.TemplateResponse("image.html", {"request": request})


@router.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    filename = Path(file.filename).name  # sanitize filename
    out_path = UPLOAD_DIR / filename

    # Remove old file if exists
    if out_path.exists():
        logger.warning("Existing file %s removed", filename)
        out_path.unlink()

    # Save uploaded file safely
    try:
        with out_path.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        logger.info("File %s saved to %s", filename, out_path)
    except Exception as e:
        logger.exception("Failed to save uploaded image: %s", e)
        return JSONResponse({"error": f"Failed to save file: {str(e)}"}, status_code=500)
    finally:
        file.file.close()

    # Run inference
    try:
        result = infer_image_from_path(str(out_path))
        logger.info("Inference completed for %s", filename)
    except Exception as e:
        logger.exception("Inference failed for %s: %s", filename, e)
        return JSONResponse({"error": f"Inference failed: {str(e)}"}, status_code=500)
    finally:
        # Optional cleanup
        if out_path.exists():
            out_path.unlink()
            logger.info("File %s deleted after inference", filename)

    return JSONResponse(result)
