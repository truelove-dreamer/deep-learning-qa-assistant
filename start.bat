@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [1/2] 正在创建 Python 3.12 虚拟环境...
    py -3.12 -m venv .venv
    if errorlevel 1 (
        echo 创建虚拟环境失败，请确认已安装 Python 3.12 并加入 PATH。
        pause
        exit /b 1
    )
)

echo [2/2] 检查并安装依赖...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo 依赖安装失败，请检查网络或 pip 镜像配置。
    pause
    exit /b 1
)

echo 正在启动深度学习知识问答助手...
".venv\Scripts\python.exe" -m streamlit run app.py
pause
