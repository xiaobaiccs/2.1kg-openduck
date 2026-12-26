@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion

for %%I in ("%~dp0..") do set "ROOT=%%~fI"
set "PY="
set "PY_FALLBACK="

rem 1. Prefer bundled portable Python or local .venv inside this folder
if exist "%ROOT%\python\python.exe" (
    set "PY=%ROOT%\python\python.exe"
) else if exist "%ROOT%\.venv\Scripts\python.exe" (
    set "PY=%ROOT%\.venv\Scripts\python.exe"
)

rem 2. Search system PATH (skip Microsoft Store WindowsApps stub) and prefer one with mujoco
if not defined PY (
    for /f "delims=" %%P in ('where python 2^>nul') do (
        echo(%%P| findstr /i "WindowsApps" >nul
        if errorlevel 1 (
            "%%P" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>&1
            if not errorlevel 1 (
                if not defined PY_FALLBACK set "PY_FALLBACK=%%P"
                if not defined PY (
                    "%%P" -c "import mujoco, onnxruntime, numpy" >nul 2>&1
                    if not errorlevel 1 set "PY=%%P"
                )
            )
        )
    )
)

rem 3. Fallback to Windows Python Launcher (py -3) even if python was not added to PATH
if not defined PY (
    for /f "delims=" %%P in ('py -3 -c "import sys; print(sys.executable)" 2^>nul') do (
        if exist "%%P" (
            "%%P" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>&1
            if not errorlevel 1 (
                if not defined PY_FALLBACK set "PY_FALLBACK=%%P"
                "%%P" -c "import mujoco, onnxruntime, numpy" >nul 2>&1
                if not errorlevel 1 set "PY=%%P"
            )
        )
    )
)

if not defined PY set "PY=!PY_FALLBACK!"

if not defined PY (
    echo.
    echo [错误] 未在本机检测到 Python 3.9+ 环境！
    echo 请先前往官网安装 Python 3.10 ~ 3.12（64 位）：
    echo   https://www.python.org/downloads/windows/
    echo 安装时务必勾选底部的 [Add python.exe to PATH]，装完重新双击本脚本即可。
    echo.
    exit /b 1
)

echo [环境] 使用 Python: "!PY!"

if /i "%DUCK_MODE%"=="install" (
    goto :do_install
)

if /i "%DUCK_MODE%"=="web" (
    set "CHECK_EXPR=import numpy"
    set "DEPS_LIST=numpy"
) else (
    set "CHECK_EXPR=import mujoco, onnxruntime, numpy"
    set "DEPS_LIST=mujoco onnxruntime numpy"
)

"!PY!" -c "%CHECK_EXPR%" >nul 2>&1
if errorlevel 1 (
    echo.
    echo [提示] 检测到缺少仿真运行库：%DEPS_LIST%
    set "ANS=Y"
    set /p "ANS=是否现在自动 pip 安装？[Y/n]（直接按回车默认安装）: "
    if /i "!ANS!"=="N" (
        echo 已取消安装。你也可以稍后手动执行：pip install %DEPS_LIST%
        exit /b 1
    )
    call :install_pkgs "%DEPS_LIST%"
    if errorlevel 1 exit /b 1
)

echo [启动] 正在运行 %DUCK_SCRIPT% ...
echo.
"!PY!" "%ROOT%\%DUCK_SCRIPT%" %DUCK_ARGS%
exit /b %ERRORLEVEL%

:do_install
call :install_pkgs "mujoco onnxruntime numpy"
if errorlevel 1 exit /b 1
echo.
echo [验证] 正在校验已安装依赖版本...
"!PY!" -c "import mujoco, onnxruntime, numpy; print('  OK -> mujoco:', mujoco.__version__, '| onnxruntime:', onnxruntime.__version__, '| numpy:', numpy.__version__)"
echo.
echo 安装完成！现在可以双击任意「启动_*.bat」体验 3D 机器鸭仿真了。
exit /b 0

:install_pkgs
set "PKGS=%~1"
echo.
echo [安装] 正在安装 %PKGS%（优先使用清华镜像加速，失败自动切换官方源）...
"!PY!" -m pip install -U %PKGS% -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 (
    echo [安装] 清华镜像未连通，切换 PyPI 官方源重试...
    "!PY!" -m pip install -U %PKGS%
    if errorlevel 1 (
        echo [错误] 依赖安装失败，请检查网络连接或手动执行：
        echo   "!PY!" -m pip install %PKGS%
        exit /b 1
    )
)
exit /b 0
