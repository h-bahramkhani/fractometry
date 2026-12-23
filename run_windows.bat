@echo off

REM Starts the application (run "pip install -e .[gui]" once in this folder first).

REM Uses the Windows launcher 'py'; falls back to 'python' if it is not installed.

where py >nul 2>nul

if %errorlevel%==0 (

    py -m fractometry

) else (

    python -m fractometry

)

pause

