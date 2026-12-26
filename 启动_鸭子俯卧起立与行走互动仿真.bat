@echo off
chcp 65001 >nul
setlocal
echo ================================================================
echo   Open Duck Mini V2 · 俯卧起立 + 自动行走 3D 互动仿真
echo ================================================================
echo 操作提示：鼠标左键旋转视角，滚轮缩放，Ctrl + 鼠标右键拖动推倒鸭子，
echo           按空格键暂停/继续，关闭 3D 窗口退出。
echo ================================================================
set "DUCK_MODE=sim"
set "DUCK_SCRIPT=tools\sim_standup_and_walk.py"
set "DUCK_ARGS=--viewer --prone-start --vx 0.15"
call "%~dp0tools\_run_sim.bat"
pause
