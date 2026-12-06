@echo off
cd /d "%~dp0backend"
if not exist outputs\ppo_seg.zip (echo Copiez d'abord les 8 fichiers du modele dans backend\outputs & pause & exit /b 1)
call venv\Scripts\activate
start "" http://localhost:8000
python -m uvicorn server:app --port 8000
pause
