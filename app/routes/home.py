# #app/routes/home.py
# from fastapi import APIRouter, Request
# from fastapi.responses import HTMLResponse
# from fastapi.templating import Jinja2Templates
#
# templates = Jinja2Templates(directory="app/templates")
# router = APIRouter()
#
# @router.get("/", response_class=HTMLResponse)
# async def home(request: Request):
#     return templates.TemplateResponse("index.html", {"request": request})
# app/routes/home.py
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from jinja2 import TemplateNotFound
import logging
import os

router = APIRouter()

# --- Templates setup ---
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

# --- Logger ---
logger = logging.getLogger("uvicorn.error")

@router.get("/", response_class=HTMLResponse)
async def home(request: Request):
    try:
        logger.info("Home route accessed from %s", request.client.host)
        return templates.TemplateResponse("index.html", {"request": request})
    except TemplateNotFound:
        logger.error("Template 'index.html' not found in templates directory")
        return JSONResponse(
            {"detail": "Template not found"},
            status_code=404
        )
