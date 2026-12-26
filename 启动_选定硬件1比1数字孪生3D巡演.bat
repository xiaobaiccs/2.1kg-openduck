@echo off
chcp 65001 >nul
setlocal
echo ================================================================
echo   Open Duck Mini V2 · 选定硬件 1:1 数字孪生 3D 自动巡演
echo ================================================================
echo 说明：自动依次演示 俯卧起立 / 仰卧翻身 / 全向高抬腿行走 / 抗推恢复
echo       模拟真实 2S 电池压降、舵机带宽与 IMU 滤波延迟
echo ================================================================
set "DUCK_MODE=sim"
set "DUCK_SCRIPT=tools\omni_eval\sim_selected_hardware_twin.py"
set "DUCK_ARGS=--viewer"
call "%~dp0tools\_run_sim.bat"
pause
