@echo off
REM Mede o tempo do processamento completo dos videos de celular (B, H e I). Leva cerca de 1h30.
REM Deixe o notebook ligado na tomada e nao use o computador enquanto roda.
cd /d "%~dp0"
echo Verificando pacotes...
python -m pip install --quiet opencv-python numpy scipy psutil ultralytics
echo.
python medir_tempo2.py
echo.
echo Terminado. O resultado ficou em tempo2_resultados.json. Pode fechar esta janela.
pause
