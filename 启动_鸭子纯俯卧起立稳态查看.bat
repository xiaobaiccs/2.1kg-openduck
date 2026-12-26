@echo off
chcp 65001 >nul
setlocal
echo ================================================================
echo   Open Duck Mini V2 · 纯俯卧起立稳态 3D 查看
echo ================================================================
echo 操作提示：鼠标左键旋转视角，Ctrl + 鼠标右键拖动推倒鸭子测试再爬起。
echo ================================================================
set "DUCK_MODE=sim"
set "DUCK_SCRIPT=tools\sim_standup_and_walk.py"
set "DUCK_ARGS=--viewer --prone-start --standup-only"
call "%~dp0tools\_run_sim.bat"
pause
