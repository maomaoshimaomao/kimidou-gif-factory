@echo off
setlocal
chcp 65001 >nul
set PYTHONDONTWRITEBYTECODE=1
set PYTHONUTF8=1
if "%~1"=="" (
  echo Drag a video file onto this BAT to run V23.
  pause
  exit /b 1
)
"%~dp0..\shared\.venv311\Scripts\python.exe" -B "%~dp0auto_clip.py" "%~f1" "%~dp0runs\%~n1_%RANDOM%_%RANDOM%"
pause
