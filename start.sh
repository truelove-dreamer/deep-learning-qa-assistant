#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
  echo "[1/2] 正在创建虚拟环境..."
  python3 -m venv .venv
fi

echo "[2/2] 检查并安装依赖..."
.venv/bin/python -m pip install -r requirements.txt

echo "正在启动深度学习知识问答助手..."
exec .venv/bin/python -m streamlit run app.py
