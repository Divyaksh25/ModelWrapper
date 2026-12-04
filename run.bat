@echo off
rem Starts the hero booth fully offline, the booth and screen pages open by themselves once it is ready.
cd /d "%~dp0"
if not exist .venv\Scripts\activate.bat (
  echo Run setup.bat first.
  pause
  exit /b 1
)
call .venv\Scripts\activate.bat
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set HF_HUB_DISABLE_TELEMETRY=1
set "HF_HOME=%~dp0models\hf"
python -m server.app
pause
