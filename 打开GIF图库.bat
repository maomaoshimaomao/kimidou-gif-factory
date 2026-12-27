@echo off
chcp 65001 >nul
setlocal
set "ROOT=%~dp0"
set "VENV_PY=%ROOT%work\shared\.venv311\Scripts\python.exe"
set "USE_PY="
set "USE_PY_ARGS="

if exist "%VENV_PY%" (
    "%VENV_PY%" -c "import encodings" >nul 2>&1
    if not errorlevel 1 set "USE_PY=%VENV_PY%"
)

if not defined USE_PY (
    py -3 -c "import encodings" >nul 2>&1
    if not errorlevel 1 (
        set "USE_PY=py"
        set "USE_PY_ARGS=-3"
    )
)

if not defined USE_PY (
    python -c "import encodings" >nul 2>&1
    if not errorlevel 1 set "USE_PY=python"
)

if not defined USE_PY (
    echo [错误] 未找到可用的 Python 3 环境，请先安装 Python 3 或运行 安装依赖.bat
    pause
    exit /b 1
)

echo 正在启动基米斗 GIF 选图台...
"%USE_PY%" %USE_PY_ARGS% -B "%ROOT%gif_browser.py" %*
if errorlevel 1 (
    echo.
    echo [错误] GIF 选图台启动失败，请查看上方报错信息。
    pause
)
endlocal
