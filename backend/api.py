"""MammoLume API  -  POST /predict (one lesion crop) -> malignancy probability + segmentation overlay.
Run locally:  uvicorn api:app --port 8000        (needs the files of outputs/ produced by the lab)
"""
import base64
import io
import json
import os
import threading
from pathlib import Path

import joblib
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from scipy import ndimage as ndi
from skimage import measure
from stable_baselines3 import PPO

import lab

# the ANN was pickled by "python lab.py classify" (module __main__): make its class findable
import __main__
__main__.SeedEnsembleMLP = lab.SeedEnsembleMLP

ART = Path(os.environ.get("ARTIFACTS", "outputs"))
ORIGINS = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",")]   # set to your site URL in production
MAX_BYTES = 8 * 1024 * 1024
torch.set_num_threads(2)

cfg = json.load(open(ART / "deploy_cfg.json"))
bundle = joblib.load(ART / "ann_rl_both.joblib")
ppo = PPO.load(str(ART / "ppo_seg"), device="cpu")
nets = lab.load_nets(cfg, sorted(ART.glob("cnn_rl_fold*.pt")), "cpu")
lock = threading.Lock()      # one prediction at a time (small CPU server)

app = FastAPI(title="MammoLume API")
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"])


def data_url(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def contour_path(mask):
    """Outline of the mask as an SVG path (coordinates in pixels of the analysed image), for the site's animation."""
    cs = measure.find_contours(ndi.gaussian_filter(np.pad(mask.astype(float), 4), 1.8), 0.5)   # smooth outline
    if not cs:
        return ""
    c = max(cs, key=len) - 4
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for y, x in c[::2]) + " Z"


@app.get("/health")
def health():
    return {"status": "ok", "cnn_models": len(nets), "threshold": bundle["thr"]}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    raw = file.file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Image too large (max 8 MB).")
    try:
        gray = np.array(Image.open(io.BytesIO(raw)).convert("L"))
    except Exception:
        raise HTTPException(400, "This file is not a valid image (use JPG or PNG).")
    try:
        with lock:
            out = lab.predict_one(gray, ppo, nets, bundle, cfg, "cpu")
    except ValueError as e:
        raise HTTPException(422, str(e))
    img, mask = out["image"], out["mask"].astype(bool)
    overlay = np.stack([img] * 3, -1).copy()
    overlay[mask & ~ndi.binary_erosion(mask, iterations=2)] = (255, 40, 40)      # red lesion contour
    return {
        "label": "malignant" if out["label"] else "benign",
        "probability_malignant": round(out["probability"], 4),
        "threshold": round(out["threshold"], 4),
        "cnn_score": round(out["cnn_score"], 4),
        "overlay": data_url(overlay),
        "image": data_url(img),                 # analysed image, without the outline
        "contour": contour_path(mask),          # outline of the mass, animated by the site
        "size": int(mask.shape[0]),
        "mask": data_url((mask * 255).astype(np.uint8)),
        "disclaimer": "Research prototype, not a medical device. It must not be used for diagnosis.",
    }
