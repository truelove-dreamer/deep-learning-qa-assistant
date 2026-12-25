"""提示词加载工具。"""

import os
import sys

# 将项目根目录加入 sys.path，避免与 site-packages 中已安装的第三方 utils 包冲突
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config_handler import prompts_conf
from utils.logger_handler import logger
from utils.path_tool import get_abs_path


def _load_prompt(config_key: str, log_prefix: str) -> str:
    try:
        prompt_path = get_abs_path(prompts_conf[config_key])
    except KeyError as e:
        logger.error(f"[{log_prefix}] 在 yaml 配置项中没有 {config_key} 配置项")
        raise e

    try:
        with open(prompt_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        logger.error(f"[{log_prefix}] 解析提示词出错：{e}")
        raise e


def load_system_prompts() -> str:
    return _load_prompt("main_prompt_path", "load_system_prompts")


def load_rag_prompts() -> str:
    return _load_prompt("rag_summarize_prompt_path", "load_rag_prompts")


if __name__ == "__main__":
    print(load_system_prompts())
    print("---")
    print(load_rag_prompts())
