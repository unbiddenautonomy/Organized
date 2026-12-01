@echo off
rem Builds runtime\venvs\rv180weeks, the environment service.json names for the
rem rv180weeks worker. Safe to rerun. Does not touch the service's own Python.
rem Run it while VolTr is stopped, from any folder.
setlocal
cd /d "%~dp0.."
set "VENV=runtime\venvs\rv180weeks"
set "PY=%VENV%\Scripts\python.exe"

where uv >nul 2>nul
if errorlevel 1 (
    echo ERROR: uv is not installed or not on PATH.
    exit /b 1
)
if not exist "%PY%" (
    uv venv "%VENV%" --python 3.12
    if errorlevel 1 exit /b 1
)
uv pip install --python "%PY%" -r week1_hgb_180m_inference\requirements.txt PyYAML
if errorlevel 1 exit /b 1

python setup\voltr.py preflight --pipeline rv180weeks
exit /b %ERRORLEVEL%
