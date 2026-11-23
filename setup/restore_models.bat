@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0restore_models.ps1"
exit /b %ERRORLEVEL%
