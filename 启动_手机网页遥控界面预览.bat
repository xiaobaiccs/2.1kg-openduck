@echo off
chcp 65001 >nul
echo 正在启动 Open Duck Mini V2 手机网页遥控界面预览服务...
echo 启动后将自动在电脑浏览器打开，同时终端会打印手机同局域网访问地址。
set "TARGET=%~dp0tools\web_teleop_preview.py"
if not exist "%TARGET%" set "TARGET=%~dp0web_teleop_preview.py"
if not exist "%TARGET%" set "TARGET=E:\duck-lab\tools\web_teleop_preview.py"
E:\python311\python.exe "%TARGET%" --open
pause
