@echo off
echo ===============================================
echo      Fake News Detector - Starting App
echo ===============================================
echo.

echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Set Python path to current directory
set PYTHONPATH=%CD%;%PYTHONPATH%

echo Checking if model exists...
if not exist "models\best_model.pkl" (
    echo Error: No trained model found!
    echo Please run setup.bat first to train the model.
    echo.
    pause
    exit /b 1
)

echo Starting Flask application...
echo.
echo ===============================================
echo  Application will be available at:
echo  http://localhost:5000
echo ===============================================
echo.
echo Press Ctrl+C to stop the application
echo.

python app.py

pause