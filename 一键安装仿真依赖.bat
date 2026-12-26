@echo off
chcp 65001 >nul
setlocal
echo ================================================================
echo   Open Duck Mini V2 · 一键安装 3D 仿真依赖
echo ================================================================
echo 将安装 3 个纯 CPU 轻量包：mujoco / onnxruntime / numpy
echo （无需 CUDA、无需独立显卡、无需 PyTorch）
echo ================================================================
set "DUCK_MODE=install"
call "%~dp0tools\_run_sim.bat"
pause
