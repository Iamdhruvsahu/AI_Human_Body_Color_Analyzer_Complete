from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from app.api.routes.analysis import router as analysis_router
from app.api.routes.health import router as health_router
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.services.pipeline_service import AnalysisPipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging()
    app.state.settings = settings
    app.state.pipeline = AnalysisPipeline(settings)
    yield
    app.state.pipeline.pose_service.close()


app = FastAPI(
    title="AI Human Body-Part and Color Analyzer",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(health_router)
app.include_router(analysis_router)


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Human Body Color Analyzer</title>
  <style>
    * { box-sizing: border-box; }
    body { font-family: Arial, sans-serif; margin: 0; background: #f4f6f8; color: #1f2937; }
    .wrap { max-width: 1100px; margin: 35px auto; padding: 20px; }
    .card { background: white; border-radius: 14px; padding: 24px; box-shadow: 0 8px 30px rgba(0,0,0,.08); margin-bottom: 20px; }
    h1 { margin-top: 0; }
    input[type=file] { display:block; margin: 14px 0; }
    button { padding: 11px 18px; border: 0; border-radius: 8px; cursor: pointer; font-weight: 700; }
    button.primary { background:#111827; color:white; }
    button:disabled { opacity:.55; cursor:not-allowed; }
    .row { display:grid; grid-template-columns:1fr 1fr; gap:20px; }
    img { width:100%; max-height:650px; object-fit:contain; background:#eef2f7; border-radius:10px; }
    pre { white-space:pre-wrap; word-break:break-word; max-height:500px; overflow:auto; background:#111827; color:#e5e7eb; padding:16px; border-radius:10px; }
    .explanation { line-height:1.65; }
    .notice { background:#fff7ed; border-left:4px solid #f97316; padding:12px; margin:14px 0; }
    label { margin-right:16px; }
    @media(max-width:800px){ .row{grid-template-columns:1fr;} }
  </style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <h1>AI Human Body-Part and Color Analyzer</h1>
    <p>Upload an image to run the direct training-free computer-vision pipeline.</p>
    <div class="notice">For best results, use a sharp, well-lit, full-body image. Uncertain regions are marked unknown instead of guessed.</div>
    <input id="file" type="file" accept=".jpg,.jpeg,.png,.webp">
    <label><input id="mistral" type="checkbox"> Use optional Mistral explanation</label>
    <label><input id="landmarks" type="checkbox" checked> Draw landmarks</label>
    <button id="analyze" class="primary">Analyze Image</button>
    <p id="status"></p>
  </div>

  <div id="result" class="card" style="display:none">
    <div class="row">
      <div>
        <h2>Annotated Result</h2>
        <img id="annotated" alt="Annotated result">
      </div>
      <div>
        <h2>Text Explanation</h2>
        <p id="explanation" class="explanation"></p>
        <p><strong>Explanation source:</strong> <span id="source"></span></p>
        <a id="downloadJson" target="_blank">Download JSON</a>
      </div>
    </div>
    <h2>Structured Output</h2>
    <pre id="json"></pre>
  </div>
</div>
<script>
const button = document.getElementById('analyze');
button.addEventListener('click', async () => {
  const file = document.getElementById('file').files[0];
  if (!file) { alert('Select an image first.'); return; }

  const form = new FormData();
  form.append('file', file);
  form.append('use_mistral', document.getElementById('mistral').checked);
  form.append('draw_landmarks', document.getElementById('landmarks').checked);

  button.disabled = true;
  document.getElementById('status').textContent = 'Analyzing...';
  try {
    const response = await fetch('/api/v1/analyze/image', { method:'POST', body:form });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Analysis failed');

    document.getElementById('result').style.display = 'block';
    document.getElementById('annotated').src = data.annotated_image_url + '?t=' + Date.now();
    document.getElementById('explanation').textContent = data.explanation;
    document.getElementById('source').textContent = data.explanation_source;
    document.getElementById('downloadJson').href = data.json_url;
    document.getElementById('json').textContent = JSON.stringify(data, null, 2);
    document.getElementById('status').textContent = 'Completed.';
  } catch (error) {
    document.getElementById('status').textContent = error.message;
  } finally {
    button.disabled = false;
  }
});
</script>
</body>
</html>
"""


def run() -> None:
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
    )
