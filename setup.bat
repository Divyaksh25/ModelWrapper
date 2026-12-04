@echo off
rem One-time setup, needs internet. Creates .venv, installs packages, downloads models.
setlocal
cd /d "%~dp0"

set "PY="
py -3.11 -c "import sys" >nul 2>&1 && set "PY=py -3.11"
if not defined PY python -c "import sys; assert sys.version_info >= (3, 11)" >nul 2>&1 && set "PY=python"
if not defined PY (
  echo Python 3.11 not found. Install it from python.org and tick "Add python.exe to PATH".
  goto fail
)
echo Using %PY%

if not exist .venv\Scripts\python.exe (
  %PY% -m venv .venv
  if errorlevel 1 goto fail
)
set "VPY=%~dp0.venv\Scripts\python.exe"

"%VPY%" -m pip install --upgrade pip
if errorlevel 1 goto fail

echo.
echo Installing PyTorch with CUDA 13.0 (RTX 20 to 50 series). The NVIDIA driver must be 580 or newer.
"%VPY%" -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
if errorlevel 1 goto fail

"%VPY%" -c "import torch; assert torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0))"
if errorlevel 1 (
  echo CUDA is not available. Update the NVIDIA driver from nvidia.com, reboot, run setup.bat again.
  goto fail
)

"%VPY%" -m pip install -r requirements.txt
if errorlevel 1 goto fail

echo.
echo Downloading models. SDXL is reused from demo2 if it is there (see sdxl_dir in config.toml);
echo otherwise about 7 GB. Face models are about 1.3 GB.
set "HF_HOME=%~dp0models\hf"
"%VPY%" -m server.models --download
if errorlevel 1 goto fail

echo.
echo Setup done. You can disconnect from the internet.
pause
exit /b 0

:fail
echo.
echo Setup stopped. Fix the error above and run setup.bat again.
pause
exit /b 1
