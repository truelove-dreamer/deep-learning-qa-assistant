"""项目 YAML 配置加载。"""

import yaml

from utils.env_tool import get_setting  # noqa: F401  （导入时加载 .env）
from utils.path_tool import get_abs_path


def _load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.load(f, Loader=yaml.FullLoader) or {}


def load_rag_config(config_path: str | None = None, encoding: str = "utf-8") -> dict:
    config_path = config_path or get_abs_path("config/rag.yml")
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader) or {}


def load_chroma_config(config_path: str | None = None, encoding: str = "utf-8") -> dict:
    config_path = config_path or get_abs_path("config/chroma.yml")
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader) or {}


def load_prompts_config(config_path: str | None = None, encoding: str = "utf-8") -> dict:
    config_path = config_path or get_abs_path("config/prompts.yml")
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader) or {}


def load_agent_config(config_path: str | None = None, encoding: str = "utf-8") -> dict:
    config_path = config_path or get_abs_path("config/agent.yml")
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader) or {}


rag_conf = load_rag_config()
chroma_conf = load_chroma_config()
prompts_conf = load_prompts_config()
agent_conf = load_agent_config()


if __name__ == "__main__":
    print(rag_conf)
    print(chroma_conf)
    print(prompts_conf)
