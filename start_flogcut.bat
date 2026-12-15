@echo off
cd /d "%~dp0"
if not exist .venv (
  echo First run: setting up Flogcut...
  python -m venv .venv || py -3 -m venv .venv
  .venv\Scripts\python -m pip install -r requirements.txt
)
if not exist models\birefnet.onnx .venv\Scripts\python download_model.py
wscript "%~dp0flogcut_background.vbs"
timeout /t 4 /nobreak >nul
start "" http://localhost:5000
