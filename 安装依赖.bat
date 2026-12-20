@echo off
cd /d "%~dp0"
if not exist "work\shared\.venv311\Scripts\python.exe" (
  py -3.11 -m venv "work\shared\.venv311" 2>nul
)
if not exist "work\shared\.venv311\Scripts\python.exe" (
  if exist "%USERPROFILE%\.local\bin\python3.11.exe" (
    "%USERPROFILE%\.local\bin\python3.11.exe" -m venv "work\shared\.venv311"
  )
)
if not exist "work\shared\.venv311\Scripts\python.exe" (
  uv venv "work\shared\.venv311" --python 3.11 --seed
)
if errorlevel 1 goto done
"work\shared\.venv311\Scripts\python.exe" -m pip install -r requirements.txt
:done
pause
