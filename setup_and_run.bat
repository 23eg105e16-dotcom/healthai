@echo off
title Health AI - Setup and Run
color 0A

echo ============================================
echo        HEALTH AI - SETUP AND RUN
echo ============================================
echo.

:: Check Python is installed
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not in PATH.
    echo Please download Python from https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during installation.
    pause
    exit /b 1
)

echo [1/4] Python found. Installing required packages...
echo.

pip install flask flask-cors SpeechRecognition scikit-learn numpy joblib pydub

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Package installation failed.
    echo Try running this file as Administrator.
    pause
    exit /b 1
)

echo.
echo [2/4] All packages installed successfully.
echo.

:: Train model only if not already trained
if not exist "model\health_model.pkl" (
    echo [3/4] Training AI model for the first time...
    python train_model.py
    if %errorlevel% neq 0 (
        echo [ERROR] Model training failed.
        pause
        exit /b 1
    )
    echo Model training complete.
) else (
    echo [3/4] AI model already trained. Skipping...
)

echo.
echo [4/4] Starting Health AI server...
echo.
echo ============================================
echo   App is running at: http://127.0.0.1:5000
echo   Open your browser and go to that address.
echo   Press CTRL+C in this window to stop.
echo ============================================
echo.

:: Open browser after short delay
timeout /t 2 >nul
start "" "http://127.0.0.1:5000"

:: Start Flask server
python app.py

pause
