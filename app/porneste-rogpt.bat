@echo off
rem RoGPT: porneste modelul pe calculatorul tau si deschide chatul in browser.
rem Prima oara descarca llama.cpp (programul care ruleaza modelul) de pe GitHub-ul oficial.
setlocal
title RoGPT
cd /d "%~dp0"

set "MODEL="
for %%F in ("rogpt*.gguf" "gemma-4-E4B-it.Q4_K_M.gguf" "%USERPROFILE%\Downloads\rogpt*.gguf" "%USERPROFILE%\Downloads\gemma-4-E4B-it.Q4_K_M.gguf") do if not defined MODEL if exist "%%~fF" set "MODEL=%%~fF"
if defined MODEL goto server

set "MODEL_URL="
for /f "usebackq delims=" %%U in (`powershell -NoProfile -Command "(Invoke-RestMethod 'https://andrei1000z.github.io/RoGPT/status.json').model_url"`) do set "MODEL_URL=%%U"
if not defined MODEL_URL goto nomodel
echo Descarc modelul (vreo 5 GB, o singura data)...
curl.exe -L --fail -C - -o rogpt-q4.gguf.part "%MODEL_URL%"
if errorlevel 1 goto fail
ren rogpt-q4.gguf.part rogpt-q4.gguf
set "MODEL=%~dp0rogpt-q4.gguf"

:server
call :find
if defined SERVER goto run
echo Descarc llama.cpp (o singura data)...
set "LLAMA_URL="
for /f "usebackq delims=" %%U in (`powershell -NoProfile -Command "(Invoke-RestMethod 'https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15').assets.browser_download_url | Where-Object { $_ -like '*bin-win-vulkan-x64.zip' } | Select-Object -First 1"`) do set "LLAMA_URL=%%U"
if not defined LLAMA_URL goto fail
curl.exe -L --fail -o llama.zip "%LLAMA_URL%"
if errorlevel 1 goto fail
if not exist llama mkdir llama
tar.exe -xf llama.zip -C llama
if errorlevel 1 goto fail
del llama.zip
call :find
if not defined SERVER goto fail

:run
echo.
echo Pornesc RoGPT. Chatul se deschide singur cand e gata.
echo Ca sa opresti, inchide fereastra asta.
echo.
start "" /b powershell -NoProfile -Command "for ($i = 0; $i -lt 600; $i++) { try { Invoke-RestMethod 'http://127.0.0.1:8080/health' | Out-Null; Start-Process 'http://127.0.0.1:8080/chat/'; break } catch { Start-Sleep 1 } }"
"%SERVER%" -m "%MODEL%" --path web --host 127.0.0.1 --port 8080 -c 8192 --jinja
pause
exit /b

:find
set "SERVER="
for /f "delims=" %%F in ('dir /b /s llama\llama-server.exe 2^>nul') do set "SERVER=%%F"
exit /b

:nomodel
echo Nu gasesc modelul si inca nu e public.
echo Pune fisierul .gguf in folderul asta sau in Downloads si porneste din nou.
pause
exit /b 1

:fail
echo Ceva n-a mers la descarcare. Verifica internetul si porneste din nou.
pause
exit /b 1
