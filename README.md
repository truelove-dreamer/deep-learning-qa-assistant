# 智扫通机器人智能客服

面向扫地/扫拖一体机器人用户的智能客服系统：基于 LangChain/LangGraph 的 ReAct 智能体 + RAG 知识库问答 + 个性化使用报告生成。

## 技术栈

- LangChain / LangGraph：ReAct 智能体、工具调用、自定义 middleware
- 通义千问 Qwen3-max（对话）、DashScope text-embedding-v4（向量化）
- Chroma：向量库持久化
- Streamlit：对话 Web 界面

## 功能

- RAG 知识库问答：TXT/PDF 文档自动分块、向量化入库，MD5 去重增量更新；回答基于知识库内容并附来源
- Agent 工具调用：知识检索、天气、用户环境信息、用户使用记录查询等
- 个性化使用报告生成：按固定工具编排流程生成用户月度使用报告
- 动态 Prompt 切换：普通问答 / 报告生成场景自动切换系统提示词
- 流式对话界面：Streamlit + session_state 会话历史

## 目录结构

```text
agent/           ReAct 智能体与工具（react_agent / tools / middleware）
model/           模型工厂（对话模型、向量模型）
rag/             RAG 检索与总结服务
utils/           配置、日志、路径、文件处理等工具模块
config/          YAML 配置（模型、知识库、Prompt 路径）
prompts/         系统提示词
data/            知识库文档
```

## 快速开始

```bash
pip install -r requirements.txt  # 依赖按环境自行安装
streamlit run app.py
```

运行前需在环境变量中配置 DashScope API Key，并按需修改 `config/*.yml`。
