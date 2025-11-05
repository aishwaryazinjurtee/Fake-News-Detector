@echo off
echo ===============================================
echo    Fake News Detector - Setup Script
echo ===============================================
echo.

echo [1/6] Creating virtual environment...
python -m venv venv
if %errorlevel% neq 0 (
    echo Error: Failed to create virtual environment. Make sure Python is installed.
    pause
    exit /b 1
)

echo [2/6] Activating virtual environment...
call venv\Scripts\activate.bat

REM Set Python path to current directory
set PYTHONPATH=%CD%;%PYTHONPATH%

echo [3/6] Upgrading pip...
python -m pip install --upgrade pip

echo [4/6] Installing required packages...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo Error: Failed to install requirements.
    pause
    exit /b 1
)

echo [5/6] Creating necessary directories...
if not exist "static\plots" mkdir static\plots
if not exist "models" mkdir models

echo [6/6] Training the machine learning model...
echo This may take several minutes depending on your dataset size...
python train_model.py
if %errorlevel% neq 0 (
    echo Error: Model training failed. Please check your dataset files.
    pause
    exit /b 1
)

echo.
echo ===============================================
echo           Setup completed successfully!
echo ===============================================
echo.
echo You can now run the application using: run_app.bat
echo.
pause