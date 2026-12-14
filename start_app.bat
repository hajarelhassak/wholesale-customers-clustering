@echo off
setlocal
cd /d "%~dp0"
title Segmentation des clients

echo.
echo ========================================================
echo   SEGMENTATION DES CLIENTS
echo ========================================================
echo.
echo Ce script prepare l'environnement, installe uniquement les
echo dependances necessaires a l'application et demarre Flask.
echo.

set "PYTHON_CMD="
where py >nul 2>nul
if not errorlevel 1 (
    py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul
    if not errorlevel 1 set "PYTHON_CMD=py -3"
)

if not defined PYTHON_CMD (
    where python >nul 2>nul
    if not errorlevel 1 (
        python -c "import sys; raise SystemExit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul
        if not errorlevel 1 set "PYTHON_CMD=python"
    )
)

if not defined PYTHON_CMD (
    echo [ERREUR] Python 3.10 ou plus recent est introuvable.
    echo Installez Python depuis https://www.python.org/downloads/
    echo Activez "Add Python to PATH", puis relancez ce fichier.
    goto echec
)

echo [1/4] Verification de Python...
%PYTHON_CMD% --version

if not exist ".venv\Scripts\python.exe" (
    echo.
    echo [2/4] Creation de l'environnement du projet...
    %PYTHON_CMD% -m venv .venv
    if errorlevel 1 goto echec
) else (
    echo.
    echo [2/4] Environnement du projet deja present.
)

set "VENV_PY=%~dp0.venv\Scripts\python.exe"

"%VENV_PY%" -c "import flask, numpy, pandas, sklearn, scipy, threadpoolctl" >nul 2>nul
if errorlevel 1 (
    echo.
    echo [3/4] Nettoyage du cache pip pour liberer de l'espace...
    "%VENV_PY%" -m pip cache purge >nul 2>nul

    echo.
    echo [3/4] Installation des dependances strictement necessaires...
    echo Le telechargement se fait sans cache pour limiter l'espace disque.
    set "PIP_NO_CACHE_DIR=1"
    "%VENV_PY%" -m pip install --disable-pip-version-check --no-cache-dir -r requirements.txt
    if errorlevel 1 (
        echo.
        echo [ERREUR] Installation interrompue.
        echo Verifiez l'espace libre du disque contenant ce projet et le dossier TEMP.
        echo Liberez plusieurs Go, puis supprimez le dossier .venv incomplet.
        echo Relancez ensuite start_app.bat : l'environnement sera recree.
        goto echec
    )
) else (
    echo.
    echo [3/4] Les dependances de l'application sont deja installees.
)

echo.
echo [4/4] Verification du jeu de donnees...
if not exist "data\Wholesale customers data.csv" (
    "%VENV_PY%" download_dataset.py
    if errorlevel 1 goto echec
) else (
    echo Jeu de donnees local trouve.
)

echo.
echo Demarrage de l'application. Le navigateur va s'ouvrir automatiquement.
echo Gardez cette fenetre ouverte pendant l'utilisation.
echo Pour arreter l'application, appuyez sur CTRL+C.
echo.
"%VENV_PY%" app.py

echo.
echo L'application est arretee.
pause
exit /b 0

:echec
echo.
echo L'application n'a pas pu demarrer.
echo Consultez les indications ci-dessus avant de relancer start_app.bat.
pause
exit /b 1
