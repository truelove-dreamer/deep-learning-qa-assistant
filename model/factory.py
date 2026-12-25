"""模型工厂。

默认使用阿里云百炼（DashScope）提供的：
  - 对话模型：glm-5.3（2026-12 实测可用，支持 Function Calling）
  - 向量模型：text-embedding-v4（实测可用，1024 维）

也支持任意 OpenAI 兼容接口（DeepSeek、硅基流动、vLLM、Ollama 等），
通过环境变量切换，避免以后某个模型下线时改代码。
"""

from functools import lru_cache

from utils.config_handler import rag_conf
from utils.env_tool import get_setting


class ModelConfigError(RuntimeError):
    """模型/密钥配置错误，给用户可读的提示。"""


def _normalize_provider(value: str | None) -> str:
    v = (value or "").strip().lower().replace("-", "_")
    if v in ("dashscope", "bailian", "aliyun"):
        return "dashscope"
    if v in ("openai", "openai_compatible", "openai_api"):
        return "openai_compatible"
    raise ModelConfigError(
        f"不支持的模型服务商：{value!r}。可选：dashscope、openai_compatible"
    )


LLM_PROVIDER = _normalize_provider(
    get_setting("LLM_PROVIDER") or rag_conf.get("llm_provider") or "dashscope"
)
EMBEDDING_PROVIDER = _normalize_provider(
    get_setting("EMBEDDING_PROVIDER") or rag_conf.get("embedding_provider") or "dashscope"
)
CHAT_MODEL_NAME = (
    get_setting("CHAT_MODEL") or rag_conf.get("chat_model_name") or "glm-5.3"
)
EMBEDDING_MODEL_NAME = (
    get_setting("EMBEDDING_MODEL")
    or rag_conf.get("embedding_model_name")
    or "text-embedding-v4"
)


def _dashscope_key() -> str:
    key = get_setting("DASHSCOPE_API_KEY")
    if not key:
        raise ModelConfigError(
            "未配置 DASHSCOPE_API_KEY。请在项目根目录创建 .env 并写入 "
            "DASHSCOPE_API_KEY=你的Key（或使用 Streamlit Cloud Secrets）。"
        )
    return key


def _openai_compatible_credentials(prefix: str) -> tuple[str, str | None]:
    """prefix 为 LLM 或 EMBEDDING；读取 API Key 与 Base URL。"""
    api_key = (
        get_setting(f"{prefix}_API_KEY")
        or get_setting("LLM_API_KEY")
        or get_setting("OPENAI_API_KEY")
    )
    base_url = get_setting(f"{prefix}_BASE_URL") or get_setting("LLM_BASE_URL")
    if not api_key:
        raise ModelConfigError(
            f"未配置 {prefix}_API_KEY（或 LLM_API_KEY / OPENAI_API_KEY）。"
            "请检查 .env 或部署平台的环境变量。"
        )
    return api_key, base_url


@lru_cache(maxsize=1)
def get_chat_model():
    """创建并缓存对话模型。"""
    if LLM_PROVIDER == "dashscope":
        from langchain_community.chat_models import ChatTongyi

        return ChatTongyi(model=CHAT_MODEL_NAME, dashscope_api_key=_dashscope_key())

    from langchain_openai import ChatOpenAI

    api_key, base_url = _openai_compatible_credentials("LLM")
    temperature = float(get_setting("LLM_TEMPERATURE", "0.2"))
    return ChatOpenAI(
        model=CHAT_MODEL_NAME,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
    )


@lru_cache(maxsize=1)
def get_embedding_model():
    """创建并缓存向量模型。"""
    if EMBEDDING_PROVIDER == "dashscope":
        from langchain_community.embeddings import DashScopeEmbeddings

        return DashScopeEmbeddings(
            model=EMBEDDING_MODEL_NAME, dashscope_api_key=_dashscope_key()
        )

    from langchain_openai import OpenAIEmbeddings

    api_key, base_url = _openai_compatible_credentials("EMBEDDING")
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL_NAME, api_key=api_key, base_url=base_url
    )


def describe_models() -> dict:
    """给界面展示当前生效的模型配置。"""
    return {
        "llm_provider": LLM_PROVIDER,
        "chat_model": CHAT_MODEL_NAME,
        "embedding_provider": EMBEDDING_PROVIDER,
        "embedding_model": EMBEDDING_MODEL_NAME,
    }
