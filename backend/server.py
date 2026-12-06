"""One server for everything: the analysis API (api.py) + the MammoLume website (folder 'site').
Run:  uvicorn server:app --port 8000   then open http://localhost:8000"""
from pathlib import Path
from fastapi.staticfiles import StaticFiles
from api import app            # /health and /predict are defined in api.py

here = Path(__file__).parent
site = next((p for p in (here / "site", here.parent / "site") if p.exists()), None)
if site:                        # mounted last, so /health and /predict keep priority
    app.mount("/", StaticFiles(directory=site, html=True), name="site")
