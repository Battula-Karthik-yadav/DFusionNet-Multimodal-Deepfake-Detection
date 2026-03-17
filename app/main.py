# app/main.py
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import os
import logging

from app.routes import home, image_route, audio_route, video_route

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

app = FastAPI(title="Deepfake Detection Portal")

# --- Logging setup ---
logger = logging.getLogger("uvicorn.error")

# --- Mount static files safely ---
BASE_DIR = os.path.dirname(__file__)
static_path = os.path.join(BASE_DIR, "static")
app.mount("/static", StaticFiles(directory=static_path), name="static")

# --- CORS Middleware ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # replace with actual domain list in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Routers ---
app.include_router(home.router)
app.include_router(image_route.router)
app.include_router(audio_route.router)
app.include_router(video_route.router)

# --- Global exception handler ---
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception: %s", exc)
    return JSONResponse(
        {"detail": "Internal server error"},
        status_code=500
    )

# --- Health check route ---
@app.get("/health")
async def health():
    return {"status": "ok"}
