@echo off
chcp 65001 >nul
setlocal
echo ================================================================
echo   Open Duck Mini V2 · 手机网页遥控界面独立预览（免 3D 引擎）
echo ================================================================
echo 启动后自动在电脑浏览器打开，按 F12 切手机横屏预览真机手感；
echo 同一局域网手机也可直接访问终端打印的局域网地址。
echo ================================================================
set "DUCK_MODE=web"
set "DUCK_SCRIPT=tools\web_teleop_preview.py"
set "DUCK_ARGS=--open"
call "%~dp0tools\_run_sim.bat"
pause
