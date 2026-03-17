#app.py
# #=============================================================================
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from pathlib import Path
import shutil, os, asyncio, logging
from utils.detect_type import detect_input_type

# ---------------- Logging ----------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("deepfake_app")

# ---------------- App Setup ----------------
app = FastAPI(title="Deepfake Detection API", version="1.0.0")
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

# ---------------- Model Cache ----------------
MODEL_CACHE = {}

log.info("🚀 FastAPI app initialized. Models will load lazily & be cached.")

# ---------------- UI Page ----------------
@app.get("/", response_class=HTMLResponse)
def home():
    log.info("📄 UI requested.")
    return """
    <html>
    <head>
        <title>Deepfake Detection</title>
        <style>
            body { font-family: Arial; margin: 40px; }
            #drop-area {
                border: 3px dashed #ccc; border-radius: 10px;
                padding: 50px; text-align: center; color: #555;
            }
            #drop-area.hover { border-color: #333; }
            #spinner { display: none; margin-top: 20px; }
            .loader {
                border: 6px solid #f3f3f3;
                border-top: 6px solid #3498db;
                border-radius: 50%;
                width: 40px; height: 40px;
                animation: spin 1s linear infinite;
                margin: auto;
            }
            @keyframes spin { 100% { transform: rotate(360deg); } }
        </style>
    </head>
    <body>
        <h2>Upload any media (image, audio, or video) for detection</h2>
        <div id="drop-area">
            <p>Drag & drop a file here</p>
            <input type="file" id="fileElem" accept="*" style="display:none;">
            <button onclick="document.getElementById('fileElem').click()">Select File</button>
        </div>
        <div id="spinner">
            <div class="loader"></div>
            <p>Processing, please wait...</p>
        </div>
        <div id="result"></div>
        <script>
            const dropArea = document.getElementById('drop-area');
            const fileInput = document.getElementById('fileElem');
            const resultDiv = document.getElementById('result');
            const spinner = document.getElementById('spinner');

            dropArea.addEventListener('dragover', e => { e.preventDefault(); dropArea.classList.add('hover'); });
            dropArea.addEventListener('dragleave', () => dropArea.classList.remove('hover'));
            dropArea.addEventListener('drop', e => {
                e.preventDefault(); dropArea.classList.remove('hover');
                if (e.dataTransfer.files.length > 0) uploadFile(e.dataTransfer.files[0]);
            });
            fileInput.addEventListener('change', e => {
                if (fileInput.files.length > 0) uploadFile(fileInput.files[0]);
            });

            function uploadFile(file) {
                const formData = new FormData();
                formData.append('file', file);
                resultDiv.innerHTML = "";
                spinner.style.display = "block";

                fetch('/predict_ui/', { method: 'POST', body: formData })
                    .then(resp => resp.text())
                    .then(html => {
                        spinner.style.display = "none";
                        resultDiv.innerHTML = html;
                    })
                    .catch(err => {
                        spinner.style.display = "none";
                        resultDiv.innerHTML = "<p>Error: " + err + "</p>";
                    });
            }
        </script>
    </body>
    </html>
    """

# ---------------- Helper: Cached Model Loader ----------------
def get_model(model_key: str):
    """Return model from cache or import and store it."""
    if model_key in MODEL_CACHE:
        log.info(f"♻️ Using cached model: {model_key}")
        return MODEL_CACHE[model_key]

    log.info(f"🆕 Loading model: {model_key} ...")
    if model_key == "image":
        from pipelines.image_pipeline import infer_image_from_path
        MODEL_CACHE[model_key] = infer_image_from_path
    elif model_key == "audio":
        from pipelines.audio_pipeline import infer_audio_from_path
        MODEL_CACHE[model_key] = infer_audio_from_path
    elif model_key == "video":
        from pipelines.video_pipeline import infer_video
        MODEL_CACHE[model_key] = infer_video
    elif model_key == "multimedia":
        from pipelines.multimedia_pipeline import infer_multimedia
        MODEL_CACHE[model_key] = infer_multimedia
    else:
        raise ValueError("Unknown model key")

    log.info(f"✅ Model cached: {model_key}")
    return MODEL_CACHE[model_key]

# ---------------- Inference Endpoint ----------------
@app.post("/predict_ui/", response_class=HTMLResponse)
async def predict_ui(file: UploadFile = File(...)):
    temp_path = UPLOAD_DIR / file.filename
    try:
        # Save upload
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        log.info(f"📦 Uploaded: {file.filename}")

        # Detect input type
        input_type = detect_input_type(str(temp_path))
        log.info(f"🧠 File type: {input_type}")

        # Get model function from cache
        infer_func = get_model(input_type)

        # Run inference
        result = await asyncio.to_thread(infer_func, str(temp_path))

        label = result.get("label", "N/A")
        conf = result.get("confidence", 0.0)
        log.info(f"✅ Result: {label} ({conf:.4f})")

        return f"""
        <h3>Detection Result</h3>
        <p><b>Label:</b> {label}</p>
        <p><b>Confidence:</b> {conf}</p>
        <a href="/">Upload another file</a>
        """

    except Exception as e:
        log.exception("🔥 Error during inference")
        return HTMLResponse(f"<p>Error: {str(e)}</p><a href='/'>Go back</a>", status_code=500)
    finally:
        try:
            os.remove(temp_path)
        except Exception:
            pass

