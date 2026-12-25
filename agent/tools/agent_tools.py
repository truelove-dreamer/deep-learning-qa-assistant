"""智能体工具集：知识库检索 + 学习路线查询。"""

import yaml
from langchain_core.tools import tool

from rag.rag_service import RAGSummarizerService
from utils.config_handler import agent_conf
from utils.logger_handler import logger
from utils.path_tool import get_abs_path

rag = RAGSummarizerService()


def _load_learning_paths() -> dict:
    path = get_abs_path(
        agent_conf.get("learning_paths_path", "data/external/learning_paths.yml")
    )
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return data.get("topics", {}) or {}
    except Exception as e:
        logger.error(f"[learning_paths] 读取学习路线失败：{e}")
        return {}


def _normalize(text: str) -> str:
    return str(text).strip().lower().replace(" ", "").replace("_", "")


def _match_topic(topic: str, topics: dict) -> str | None:
    t = _normalize(topic)
    if not t:
        return None
    # 1) 精确匹配主题名或别名
    for name, data in topics.items():
        names = [name] + list((data or {}).get("aliases", []) or [])
        if any(t == _normalize(n) for n in names):
            return name
    # 2) 包含匹配（用户输入可能是“我想学CNN”“Transformer怎么学”）
    for name, data in topics.items():
        names = [name] + list((data or {}).get("aliases", []) or [])
        if any(_normalize(n) in t or t in _normalize(n) for n in names):
            return name
    # 3) 别名命中主题名
    for name in topics:
        if t in _normalize(name) or _normalize(name) in t:
            return name
    return None


@tool(
    description=(
        "从深度学习知识库中检索参考资料并总结回答。"
        "当用户询问深度学习概念、原理、模型结构、训练方法、公式等问题时使用。"
        "参数 query 为简洁准确的检索词或问题，例如“Transformer 自注意力机制”。"
    )
)
def rag_summarize(query: str) -> str:
    return rag.rag_summarize(query)


@tool(
    description=(
        "获取某个深度学习主题的系统学习路线（学习目标、前置知识、阶段安排、资源建议）。"
        "参数 topic 为主题名，例如“深度学习入门”“CNN”“RNN”“Transformer”“生成模型”“RAG与Agent”。"
    )
)
def get_learning_path(topic: str) -> str:
    topics = _load_learning_paths()
    if not topics:
        return "学习路线数据暂未加载，请稍后再试。"

    name = _match_topic(topic, topics)
    if name is None:
        available = "、".join(topics.keys())
        return f"未找到主题「{topic}」的学习路线。当前可用主题：{available}。"

    data = topics[name] or {}
    lines = [f"【{name}学习路线】"]
    if data.get("goal"):
        lines.append(f"学习目标：{data['goal']}")
    if data.get("prerequisites"):
        lines.append(f"前置知识：{data['prerequisites']}")

    stages = data.get("stages", []) or []
    if stages:
        lines.append("学习阶段：")
        for i, stage in enumerate(stages, 1):
            stage_name = stage.get("name", f"阶段{i}")
            content = stage.get("content", "")
            resources = stage.get("resources", "")
            lines.append(f"{i}. {stage_name}")
            if content:
                lines.append(f"   要点：{content}")
            if resources:
                lines.append(f"   资源建议：{resources}")

    if data.get("pitfalls"):
        lines.append(f"常见误区：{data['pitfalls']}")
    if data.get("next_topics"):
        lines.append(f"建议后续学习：{'、'.join(data['next_topics'])}")

    return "\n".join(lines)


@tool(
    description="列出知识库中提供学习路线的全部主题及其简短说明，无参数。"
)
def list_learning_topics() -> str:
    topics = _load_learning_paths()
    if not topics:
        return "学习路线数据暂未加载。"
    lines = []
    for name, data in topics.items():
        goal = (data or {}).get("goal", "")
        aliases = (data or {}).get("aliases", []) or []
        alias_text = f"（别名：{'、'.join(aliases)}）" if aliases else ""
        lines.append(f"- {name}{alias_text}：{goal}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(rag_summarize.invoke({"query": "什么是反向传播"}))
    print("---")
    print(get_learning_path.invoke({"topic": "Transformer"}))
    print("---")
    print(list_learning_topics.invoke({}))
