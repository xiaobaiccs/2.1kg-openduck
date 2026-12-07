@echo off
chcp 65001 >nul
echo Starting Open Duck Mini V2 (3D MuJoCo Sim + Phone Web Teleop)...
set "TARGET=%~dp0tools\sim_standup_and_walk.py"
if not exist "%TARGET%" set "TARGET=E:\duck-lab\tools\sim_standup_and_walk.py"
E:\python311\python.exe "%TARGET%" --viewer --web --prone-start
pause
