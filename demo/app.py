"""Local presentation app. Run from the repository root."""

from pathlib import Path

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from musica.serving.app import get_app

app = get_app()
directory = Path(__file__).resolve().parent
app.mount("/examples", StaticFiles(directory=directory.parent / "examples"), name="examples")
app.mount("/ui", StaticFiles(directory=directory / "ui"), name="ui")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(directory / "ui" / "index.html")
