@echo off
chcp 65001 >nul
echo Starting Open Duck Mini V2 - 1:1 Selected Hardware Digital Twin 3D Showcase...
set "TARGET=%~dp0tools\omni_eval\sim_selected_hardware_twin.py"
if not exist "%TARGET%" set "TARGET=E:\duck-lab\tools\omni_eval\sim_selected_hardware_twin.py"
E:\python311\python.exe "%TARGET%" --viewer
pause
