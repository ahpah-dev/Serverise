@echo off
setlocal
cd /d "%~dp0"
set TOKENIZERS_PARALLELISM=false
set OMP_NUM_THREADS=2
.venv\Scripts\python.exe -m serverise.desktop --headless %*
