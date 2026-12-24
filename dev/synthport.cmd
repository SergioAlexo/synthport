@echo off
rem Dev shim: lets the app run the engine from source (set MTC_SYNTHPORT to this file).
if defined SYNTHPORT_PYTHON (
  "%SYNTHPORT_PYTHON%" -m synthport %*
) else (
  py -3 -m synthport %*
)
