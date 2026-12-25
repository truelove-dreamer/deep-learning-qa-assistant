"""统一读取模型/应用配置：系统环境变量 > 项目 .env > Streamlit secrets。"""

import os

from dotenv import load_dotenv

from utils.path_tool import get_abs_path

# 读取项目根目录下的 .env；override=False 表示不覆盖已经存在的系统环境变量
load_dotenv(get_abs_path(".env"), override=False)


def get_setting(name: str, default: str | None = None) -> str | None:
    """按优先级读取单个配置项。

    这样同一份代码既能在本地用 .env，也能在 Streamlit Cloud 用 Secrets，
    还能在 Docker / 服务器里用普通环境变量。
    """
    value = os.getenv(name)
    if value not in (None, ""):
        return value

    try:
        import streamlit as st

        if name in st.secrets:
            value = st.secrets[name]
            if value not in (None, ""):
                return str(value)
    except Exception:
        # 没有 Streamlit 上下文或没有 secrets.toml 时忽略
        pass

    return default
