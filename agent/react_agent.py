"""基于 LangChain / LangGraph 的 ReAct 智能体。"""

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, AIMessageChunk

from agent.tools.agent_tools import (
    get_learning_path,
    list_learning_topics,
    rag_summarize,
)
from agent.tools.middleware import log_before_model, monitor_tool
from model.factory import get_chat_model
from utils.config_handler import agent_conf
from utils.logger_handler import logger
from utils.prompt_loader import load_system_prompts


def _message_text(content) -> str:
    """兼容 str 与 LangChain 内容块（list）两种消息内容格式。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text", "")))
            else:
                text = getattr(block, "text", None)
                if text:
                    parts.append(str(text))
        return "".join(parts)
    return ""


class ReactAgent:
    def __init__(self):
        self.agent = create_agent(
            model=get_chat_model(),
            system_prompt=load_system_prompts(),
            tools=[rag_summarize, get_learning_path, list_learning_topics],
            middleware=[monitor_tool, log_before_model],
        )

    def execute_stream(self, query: str, history: list[dict] | None = None):
        """流式执行一轮对话。

        :param query: 本轮用户问题
        :param history: 之前的多轮对话，格式 [{"role": "user"/"assistant", "content": "..."}]
        """
        max_history = int(agent_conf.get("max_history_messages", 12) or 12)
        messages: list[dict] = []
        if history:
            messages.extend(
                {"role": m["role"], "content": m["content"]}
                for m in history
                if m.get("role") in ("user", "assistant") and m.get("content")
            )
        messages = messages[-max_history:] if max_history > 0 else []
        messages.append({"role": "user", "content": query})

        try:
            for message, _metadata in self.agent.stream(
                {"messages": messages}, stream_mode="messages"
            ):
                # 只把模型生成的正文增量交给界面；工具返回内容不直接展示
                if not isinstance(message, (AIMessage, AIMessageChunk)):
                    continue
                if getattr(message, "tool_calls", None) or getattr(
                    message, "tool_call_chunks", None
                ):
                    continue
                text = _message_text(message.content)
                if text:
                    yield text
        except Exception as e:
            logger.error(f"[react_agent] 执行失败：{e}", exc_info=True)
            raise


if __name__ == "__main__":
    agent = ReactAgent()
    for chunk in agent.execute_stream("请解释 Transformer 的自注意力机制"):
        print(chunk, end="", flush=True)
