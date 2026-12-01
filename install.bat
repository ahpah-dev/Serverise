@echo off
setlocal
cd /d "%~dp0"

where uv >nul 2>&1
if %errorlevel%==0 (
    uv venv .venv --python 3.14 || uv venv .venv
    uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu130
    uv pip install --python .venv\Scripts\python.exe -r requirements.txt
) else (
    py -m venv .venv || exit /b 1
    .venv\Scripts\python -m pip install --upgrade pip
    .venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
    .venv\Scripts\python -m pip install -r requirements.txt
)

if exist frontend\package.json (
    pushd frontend
    call npm install
    call npm run build
    popd
)

echo.
echo [Serverise] Installation complete. Launch with run.bat
