@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title AI Ekip Toplantısı

echo ==============================================
echo    AI Ekip Toplantısı - kurulum ve başlatma
echo ==============================================
echo.

rem --- 1) Python'u bul ---
set "PY="
py -3 --version >nul 2>&1 && set "PY=py -3"
if not defined PY (
    python --version >nul 2>&1 && set "PY=python"
)
if not defined PY (
    echo [HATA] Python bulunamadı.
    echo Python 3.10 veya üstünü https://www.python.org/downloads/ adresinden kurun.
    echo Kurulumda "Add python.exe to PATH" kutusunu işaretlemeyi unutmayın.
    echo.
    pause
    exit /b 1
)
for /f "delims=" %%v in ('%PY% --version 2^>^&1') do echo [1/3] Python bulundu: %%v

rem --- 2) Sanal ortamı oluştur (ilk çalıştırmada) ---
if not exist ".venv\Scripts\python.exe" (
    echo [2/3] Sanal ortam oluşturuluyor ^(.venv^)...
    %PY% -m venv .venv
    if errorlevel 1 (
        echo [HATA] Sanal ortam oluşturulamadı.
        pause
        exit /b 1
    )
) else (
    echo [2/3] Sanal ortam hazır.
)
set "VPY=.venv\Scripts\python.exe"

rem --- 3) Paketleri kur (sadece requirements.txt değiştiyse) ---
fc /b requirements.txt ".venv\kurulu-paketler.txt" >nul 2>&1
if errorlevel 1 (
    echo [3/3] Paketler kuruluyor, bu ilk seferde biraz sürebilir...
    "%VPY%" -m pip install --disable-pip-version-check -q -r requirements.txt
    if errorlevel 1 (
        echo [HATA] Paketler kurulamadı. İnternet bağlantınızı kontrol edin.
        pause
        exit /b 1
    )
    copy /y requirements.txt ".venv\kurulu-paketler.txt" >nul
) else (
    echo [3/3] Paketler güncel.
)

echo.
echo Uygulama penceresi açılıyor...

rem Konsolsuz başlat (pythonw): bu siyah pencere kapanır, uygulama kendi penceresinde açılır.
rem Hatalar data\app.log dosyasına yazılır ve ekranda uyarı olarak gösterilir.
start "" ".venv\Scripts\pythonw.exe" app.py %*
endlocal
exit /b 0
