# MammoLume - one app (site + analysis server)

## 1. Get the model (Kaggle)
Notebook finished -> Output tab -> download deploy_pkg.zip -> unzip.
Copy the 8 files of deploy_pkg/outputs/ into backend/outputs/ (list in PUT_THE_8_MODEL_FILES_HERE.txt).

## 2. Install (once)
Install Python 3.13 (python.org, tick "Add to PATH"), the same version as the Kaggle notebook, then double-click setup.bat (large download, ~1-2 GB).
Clone with git (`git clone ...`), not "Download ZIP": the models are stored with Git LFS and the ZIP only contains 1 KB placeholders.

## 3. Run
Double-click start.bat -> the browser opens http://localhost:8000
Click "Commencer le bilan", drop a lesion crop, click "Voir le resultat".
Check the server: http://localhost:8000/health  ("cnn_models": 5).

## 4. Put it online (Hugging Face Spaces, Docker)
- Copy the folder site/ INSIDE backend/ (the Dockerfile expects backend/site).
- Upload the content of backend/ to a new Docker Space (git + LFS for .pt/.joblib/.zip).
- The site and the API then live at the same address https://USER-SPACE.hf.space (nothing to configure).
- Optional: set ALLOWED_ORIGINS if the site is hosted elsewhere, and put the API address in site/js/config.js.

## Example cases (optional)
Run `exporter_exemples_kaggle.py` as the last cell of the Kaggle notebook, download exemples.zip from the Output tab
and unzip it into site/assets/exemples/ (cas1.png ... cas8.png + liste.json). The analysis page then shows a gallery of test cases.

## Notes
- Research prototype, not a medical device. Image-only accuracy on the test set: ~71% (AUC ~0.78).
- Use anonymised images only.

## Quick open
- Everything (site + analysis): double-click start.bat -> http://localhost:8000
- Site only (preview): in the MammoLume folder run `npx serve` -> http://localhost:3000 (it redirects to the welcome page; the analysis needs start.bat running too).
