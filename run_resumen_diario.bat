@echo off
cd /d "C:\Users\regal\iaApuestas"
"C:\Python314\python.exe" resumen_diario.py >> "C:\Users\regal\iaApuestas\data\resumen_diario.log" 2>&1
set /p RESUMEN_CORTO=<"C:\Users\regal\iaApuestas\data\resumen_diario_ultimo_corto.txt"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\Users\regal\iaApuestas\mostrar_notificacion.ps1" -Titulo "Resumen diario de picks" -Mensaje "%RESUMEN_CORTO%"
