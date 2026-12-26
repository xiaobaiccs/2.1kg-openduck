@echo off
chcp 65001 >nul
setlocal
echo ================================================================
echo   Open Duck Mini V2 · 手机/电脑网页遥控 3D 物理仿真
echo ================================================================
echo 操作提示：
echo   - 启动后会弹出 3D 物理窗口，并自动在浏览器打开网页遥控器
echo   - 支持电脑键盘 WASD / 网页摇杆，或同一 Wi-Fi 手机扫码遥控
echo   - 3D 窗口按住 Ctrl + 鼠标右键拖动鸭子可推倒，看它自动翻身爬起
echo ================================================================
set "DUCK_MODE=sim"
set "DUCK_SCRIPT=tools\sim_standup_and_walk.py"
set "DUCK_ARGS=--viewer --web --web-open --prone-start"
call "%~dp0tools\_run_sim.bat"
pause
