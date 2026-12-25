@echo off
title MNIST Studio Web Server
echo Starting MNIST Studio...
echo Open http://127.0.0.1:8000 in your browser.
echo.
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" server.py
) else (
    python server.py
)
pause
