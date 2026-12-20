@echo off
title Create Start Menu & Desktop Shortcuts - Adaptive Audio Engine
cd /d "%~dp0"

set "STARTMENU_LINK=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Adaptive Audio Engine.lnk"
set "DESKTOP_LINK=%USERPROFILE%\Desktop\Adaptive Audio Engine.lnk"
set "TARGET=%~dp0start_windows.bat"

powershell -NoProfile -Command "$ws = New-Object -ComObject WScript.Shell; foreach ($lnk in @('%STARTMENU_LINK%', '%DESKTOP_LINK%')) { $s = $ws.CreateShortcut($lnk); $s.TargetPath = '%TARGET%'; $s.WorkingDirectory = '%~dp0'; $s.Description = 'Adaptive Audio Engine (48 kHz DSP & AI)'; $s.Save() }"

echo.
echo [OK] Shortcuts created!
echo   - Start Menu: Press Windows key and search "Adaptive Audio Engine"
echo   - Desktop:    Adaptive Audio Engine shortcut added
echo.
pause
