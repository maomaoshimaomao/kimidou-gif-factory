@echo off
setlocal
chcp 65001 >nul
set PYTHONDONTWRITEBYTECODE=1
set PYTHONUTF8=1
if "%~1"=="" (
  echo Drag a video file onto this BAT to prepare the V24 review queue.
  pause
  exit /b 1
)
set "REVIEW_RUN=%~dp0review_runs\%~n1_%RANDOM%_%RANDOM%"
"%~dp0..\shared\.venv311\Scripts\python.exe" -B "%~dp0review_workflow.py" prepare "%~f1" "%REVIEW_RUN%" --skip-sam
if errorlevel 1 (
  echo Preparation failed. No finished GIFs were published.
  pause
  exit /b 1
)
echo Review queue ready: "%REVIEW_RUN%\queue.json"
echo Open this run in Gemini or your local review tool for visual review and final GIF publishing.
pause
