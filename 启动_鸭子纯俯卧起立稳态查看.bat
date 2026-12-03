@echo off
chcp 65001 >nul
echo 正在启动 Open Duck Mini V2（纯俯卧起立 v12d + 站稳保持）Windows 原生 3D 交互仿真...
echo 操作提示：鼠标左键旋转视角，Ctrl + 鼠标右键拖动可推倒鸭子测试抗摔再爬起，关闭窗口即可退出。
E:\python311\python.exe "%~dp0tools\sim_standup_and_walk.py" --viewer --prone-start --standup-only
pause
