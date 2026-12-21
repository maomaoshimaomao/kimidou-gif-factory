@echo off
chcp 65001 >nul
setlocal
set "ROOT=%~dp0"
set "PY=%ROOT%work\shared\.venv311\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

powershell -NoProfile -ExecutionPolicy Bypass -Command "if (Test-Path '%ROOT%KIMIDOU_ENV.ps1') { . '%ROOT%KIMIDOU_ENV.ps1' | Out-Null }; & '%PY%' -B '%ROOT%gif_browser.py'"
endlocal
