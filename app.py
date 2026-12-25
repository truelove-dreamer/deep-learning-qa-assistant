"""深度学习知识问答助手 - Streamlit 界面。"""

import streamlit as st

from utils.config_handler import chroma_conf
from utils.file_handler import listdir_with_allowed_type
from utils.path_tool import get_abs_path

st.set_page_config(
    page_title="深度学习知识问答助手",
    page_icon="🧠",
    layout="wide",
)

EXAMPLES = [
    "Transformer 的自注意力机制是什么？",
    "BatchNorm 和 LayerNorm 有什么区别？",
    "反向传播算法是怎么工作的？",
    "CNN、RNN、Transformer 各自适合什么任务？",
    "生成模型里 GAN、VAE、扩散模型有什么不同？",
    "我是零基础，深度学习应该怎么入门？",
]


def clear_chat() -> None:
    st.session_state["messages"] = []


@st.cache_resource(show_spinner="正在加载深度学习知识库与模型...")
def get_agent():
    from rag.vector_store import VectorStoreService

    VectorStoreService().load_document()
    from agent.react_agent import ReactAgent

    return ReactAgent()


def friendly_error(exc: Exception) -> str:
    msg = str(exc)
    if "Arrearage" in msg or "overdue" in msg.lower():
        return (
            "模型服务返回：阿里云账号欠费或未开通按量付费（Arrearage）。"
            "请到阿里云费用中心/百炼控制台处理欠费，或在 .env 中切换 "
            "CHAT_MODEL / EMBEDDING_MODEL / LLM_PROVIDER 使用其他可用服务。"
        )
    if "AllocationQuota" in msg or "Free quota exhausted" in msg:
        return (
            "模型服务返回：当前账号的免费额度已用尽。"
            "请到阿里云百炼控制台开通/充值，或在 .env 中通过 CHAT_MODEL、"
            "LLM_PROVIDER 切换其他可用模型/服务商后重试。"
        )
    if "401" in msg or "InvalidApiKey" in msg or "unauthorized" in msg.lower():
        return "模型服务鉴权失败，请检查 .env 中的 API Key 是否正确、是否有该模型权限。"
    if "404" in msg or "Model not exist" in msg or "ModelNotFound" in msg:
        return (
            "当前配置的模型不存在或已下线。请修改 config/rag.yml 或 .env 中的 "
            "CHAT_MODEL / EMBEDDING_MODEL 为可用模型。"
        )
    if "Connection" in msg or "Timeout" in msg or "timeout" in msg:
        return "模型服务连接失败或超时，请检查网络、代理或稍后重试。"
    return f"请求失败：{msg}"


def main() -> None:
    try:
        agent = get_agent()
        from model.factory import describe_models

        model_info = describe_models()
    except Exception as exc:
        st.title("🧠 深度学习知识问答助手")
        st.error(f"初始化失败：{friendly_error(exc)}")
        st.info(
            "请在项目根目录创建 `.env`（可从 `.env.example` 复制），填入 "
            "`DASHSCOPE_API_KEY`；或按 README 配置其他模型服务商。"
        )
        st.stop()

    knowledge_files = listdir_with_allowed_type(
        get_abs_path(chroma_conf["data_path"]),
        tuple(chroma_conf["allowed_knowledge_file_type"]),
    )

    with st.sidebar:
        st.header("🧠 深度学习问答助手")
        st.caption("RAG + ReAct Agent · 课程学习助手")
        st.markdown(
            "回答深度学习核心概念、模型原理、训练方法、学习路线等问题，"
            "并尽量标注知识库来源。"
        )
        st.divider()
        st.subheader("当前配置")
        st.markdown(
            f"- 对话模型：`{model_info['chat_model']}`（{model_info['llm_provider']}）\n"
            f"- 向量模型：`{model_info['embedding_model']}`（{model_info['embedding_provider']}）\n"
            f"- 知识库文档：{len(knowledge_files)} 篇"
        )
        st.divider()
        st.subheader("示例问题")
        for q in EXAMPLES:
            st.markdown(f"- {q}")
        st.divider()
        st.button("🗑️ 清空对话", on_click=clear_chat, use_container_width=True)
        st.caption("回答基于知识库生成，重要结论请以教材、论文和老师讲解为准。")

    st.title("深度学习知识问答助手")
    st.caption(
        "可以问我课程里的概念、模型、公式、训练技巧，也可以让我给出学习路线。"
    )

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("输入你的深度学习问题，例如：什么是注意力机制？")
    if not prompt:
        return

    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 传给模型的历史对话（不包含本轮问题，本轮问题单独传入）
    history = [
        m for m in st.session_state["messages"][:-1] if m["role"] in ("user", "assistant")
    ]

    with st.chat_message("assistant"):
        try:
            chunks: list[str] = []

            def stream():
                for chunk in agent.execute_stream(prompt, history=history):
                    chunks.append(chunk)
                    yield chunk

            st.write_stream(stream())
            response_text = "".join(chunks).strip()
            if not response_text:
                response_text = "抱歉，模型没有返回有效内容，请换个问法再试一次。"
                st.warning(response_text)
        except Exception as exc:
            response_text = friendly_error(exc)
            st.error(response_text)

    st.session_state["messages"].append(
        {"role": "assistant", "content": response_text}
    )
    st.rerun()


if __name__ == "__main__":
    main()
