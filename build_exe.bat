@echo off
setlocal
cd /d "%~dp0"

echo [1/4] Checking PyInstaller...
python -m PyInstaller --version >nul 2>nul
if errorlevel 1 (
    echo PyInstaller not found.
    echo Run: python -m pip install pyinstaller
    pause
    exit /b 1
)

echo [2/4] Cleaning old build output...
if exist build rmdir /s /q build
if exist dist rmdir /s /q dist

echo [3/4] Building executable...
python -m PyInstaller --noconfirm main_1.spec
if errorlevel 1 (
    echo Build failed.
    pause
    exit /b 1
)

echo [4/4] Build complete.
echo Output folder: %cd%\dist\xiaozhi
echo Double-click dist\xiaozhi\xiaozhi.exe to run.
pause
