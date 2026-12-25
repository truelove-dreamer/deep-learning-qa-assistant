"""智能体中间件：仅做工具调用与模型调用的日志监控。"""

from typing import Callable

from langchain.agents import AgentState
from langchain.agents.middleware import before_model, wrap_tool_call
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from utils.logger_handler import logger


@wrap_tool_call
def monitor_tool(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage | Command],
) -> ToolMessage | Command:
    """记录每次工具调用的名称、参数与结果。"""
    logger.info(f"[tool monitor] 执行工具 {request.tool_call['name']}")
    logger.info(f"[tool monitor] 传入参数 {request.tool_call['args']}")

    try:
        result = handler(request)
        logger.info(f"[tool monitor] 工具 {request.tool_call['name']} 调用成功")
        return result
    except Exception as e:
        logger.error(f"工具 {request.tool_call['name']} 调用失败，原因：{e}")
        raise


@before_model
def log_before_model(state: AgentState, runtime=None):
    """在每次调用模型前记录消息数量与最后一条消息的摘要。"""
    messages = state.get("messages", []) if state else []
    logger.info(f"[log_before_model] 即将调用模型，带有 {len(messages)} 条消息。")

    if messages:
        last = messages[-1]
        content = getattr(last, "content", "")
        if isinstance(content, list):
            content = str(content)
        content = (content or "").strip().replace("\n", " ")
        logger.debug(
            f"[log_before_model] {type(last).__name__} | {content[:200]}"
        )
    return None
