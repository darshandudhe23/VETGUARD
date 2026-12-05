@echo off
cd /d "%~dp0"
set PY=
for %%V in (3.12 3.11 3.13 3.10) do (
  if not defined PY (
    py -%%V -c "print()" >nul 2>&1 && set PY=py -%%V
  )
)
if not defined PY (
  echo Python 3.10 to 3.13 was not found.
  echo Install Python 3.12 from python.org, tick "Add python.exe to PATH", then run this file again.
  pause
  exit /b 1
)
if not exist .venv\Scripts\python.exe %PY% -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip >nul
pip install Flask Flask-SQLAlchemy joblib numpy scikit-learn pillow onnxruntime segno
if errorlevel 1 (
  echo Install failed. Copy the error text above and send it for help.
  pause
  exit /b 1
)
start "" cmd /c "timeout /t 5 >nul & start http://127.0.0.1:5000"
echo Starting VetGuard AI. Login: admin / vetguard123. Press Ctrl+C to stop.
python app.py
pause
