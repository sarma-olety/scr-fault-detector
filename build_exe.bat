@echo off
REM Build SCRFaultDetector.exe (Windows). Run from the project root after:
REM   pip install -r requirements.txt pyinstaller
REM   python src\pipeline.py train
REM The .exe appears in dist\ and contains the trained models from models\.

if not exist models\scr_models.joblib (
  echo Trained models not found. Run:  python src\pipeline.py train
  exit /b 1
)

pyinstaller --noconfirm --onefile --windowed --name SCRFaultDetector ^
  --paths src ^
  --add-data "models;models" ^
  --collect-submodules sklearn ^
  app\gui.py

echo.
echo Done: dist\SCRFaultDetector.exe
