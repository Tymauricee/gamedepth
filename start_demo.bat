@echo off
rem GameDepth Live-Demo fuer die KI-CON: Doppelklick startet alles.
rem Netze als rhd.pt, mix.pt und gta.pt in diesen Ordner legen (fehlende werden uebersprungen).
cd /d "%~dp0"
if exist "C:\venvs\gamedepth\Scripts\activate.bat" (
  call "C:\venvs\gamedepth\Scripts\activate.bat"
) else if exist ".venv\Scripts\activate.bat" (
  call ".venv\Scripts\activate.bat"
) else (
  echo Python-Umgebung nicht gefunden: weder C:\venvs\gamedepth noch .venv in diesem Ordner.
  echo Siehe README, Abschnitt "Auf dem eigenen Laptop".
  pause
  exit /b 1
)
python live_demo.py --checkpoints rhd.pt mix.pt gta.pt --da2 --offline --fullscreen --backend dshow
if errorlevel 1 pause
