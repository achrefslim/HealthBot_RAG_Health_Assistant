@echo off
REM build_package.bat - builds the HealthBot package for delivery.
REM Double-click it. Result: Desktop\HealthBot_livrable\HealthBot.zip
setlocal
cd /d "%~dp0"
set "SRC=%~dp0"
set "DEST=%USERPROFILE%\Desktop\HealthBot_livrable"
set "OUT=%DEST%\HealthBot"
echo.
echo  ===== Building the HealthBot package =====
echo.

REM --- find the portable Python 3.11 used by the project venv ---
set "PYSRC=%APPDATA%\uv\python\cpython-3.11.15-windows-x86_64-none"
if not exist "%PYSRC%\python.exe" for /d %%D in ("%APPDATA%\uv\python\cpython-3.11*") do if exist "%%D\python.exe" set "PYSRC=%%D"
if not exist "%PYSRC%\python.exe" (
  echo ERROR: Python 3.11 not found in %APPDATA%\uv\python
  pause & exit /b 1
)
if not exist "venv\Lib\site-packages\streamlit" (
  echo ERROR: venv not found. Run this file from the health-chatbot folder.
  pause & exit /b 1
)

if exist "%OUT%" rmdir /s /q "%OUT%"
if exist "%DEST%\HealthBot.zip" del /q "%DEST%\HealthBot.zip"
mkdir "%OUT%\app\.streamlit"

echo [1/6] Copying portable Python...
robocopy "%PYSRC%" "%OUT%\python" /E /XD __pycache__ /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 (echo ERROR copying Python & pause & exit /b 1)

echo [2/6] Copying the libraries (streamlit, chromadb, ollama...)...
robocopy "venv\Lib\site-packages" "%OUT%\python\Lib\site-packages" /E /XD __pycache__ /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 (echo ERROR copying libraries & pause & exit /b 1)

echo [3/6] Copying the chatbot and its knowledge base...
copy /y app.py "%OUT%\app\" >nul
copy /y rag.py "%OUT%\app\" >nul
copy /y ".streamlit\config.toml" "%OUT%\app\.streamlit\" >nul
robocopy chroma_db "%OUT%\app\chroma_db" /E /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 (echo ERROR copying chroma_db & pause & exit /b 1)
copy /y "package\launcher.py" "%OUT%\" >nul
copy /y "package\LISEZ-MOI.txt" "%OUT%\" >nul

echo [4/6] Building HealthBot.exe...
set "CSC=%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if not exist "%CSC%" set "CSC=%WINDIR%\Microsoft.NET\Framework\v4.0.30319\csc.exe"
"%CSC%" /nologo /target:exe /platform:anycpu /win32icon:"package\healthbot.ico" /out:"%OUT%\HealthBot.exe" "package\HealthBot.cs"
if not exist "%OUT%\HealthBot.exe" (echo ERROR building HealthBot.exe & pause & exit /b 1)

echo [5/6] Checking that the portable Python works...
"%OUT%\python\python.exe" -c "import streamlit, chromadb, ollama; print('      OK: streamlit', streamlit.__version__, '/ chromadb', chromadb.__version__)"
if errorlevel 1 (echo ERROR: the portable Python cannot load the libraries & pause & exit /b 1)

echo [6/6] Creating HealthBot.zip (1-2 minutes)...
tar -a -c -f "%DEST%\HealthBot.zip" -C "%DEST%" HealthBot
if errorlevel 1 (echo ERROR creating the zip & pause & exit /b 1)

echo.
echo  ===== DONE =====
echo  Folder : %OUT%
echo  Zip    : %DEST%\HealthBot.zip
echo.
echo  Test it: open the HealthBot folder and double-click HealthBot.exe
echo  (close your other HealthBot window first).
echo.
explorer "%DEST%"
pause
