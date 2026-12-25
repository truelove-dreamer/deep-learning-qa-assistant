# 深度学习知识问答助手

> GitHub 仓库：<https://github.com/truelove-dreamer/deep-learning-qa-assistant>

基于 **RAG（检索增强生成）+ ReAct Agent** 的《深度学习》课程学习助手：把课程知识整理成可检索的知识库，通过大模型回答深度学习概念、原理、模型结构、公式与学习路线问题，并标注参考来源。

> 课程作业方向：AI Agent 与智能体 —— 知识库问答 / 智能学习助手
> 详细课程项目说明见 [docs/项目说明.md](docs/项目说明.md)，部署步骤见 [docs/部署说明.md](docs/部署说明.md)。

## 功能

- **知识库问答**：对 10 篇深度学习知识文档（约 96 个向量片段）进行向量检索，再由大模型基于检索资料总结回答。
- **学习路线**：内置深度学习入门、CNN、RNN、Transformer、生成模型、强化学习与对齐、RAG 与 Agent、模型评估与部署 8 个主题的学习路线。
- **ReAct 智能体**：模型自主决定调用 `rag_summarize`（知识检索）或 `get_learning_path` / `list_learning_topics`（学习路线），并在工具返回不足时继续检索。
- **多轮流式对话**：Streamlit 聊天界面，保留历史对话，逐段输出回答。
- **可配置、可迁移**：模型名与服务商均可通过配置/环境变量修改，避免模型下线导致代码不可用；支持 DashScope 与任意 OpenAI 兼容接口。
- **可分享部署**：提供 `.env`、Streamlit Cloud Secrets、Dockerfile、start.bat / start.sh，复制后即可在别人电脑或云平台运行。

## 模型说明（2026-12 实测）

原项目使用的 `qwen3-max` 已下线（返回 404 Model not exist），本项目已更新默认模型，并把模型名做成可配置项：

| 用途 | 当前默认 | 说明 |
| --- | --- | --- |
| 对话模型 | `glm-5.3` | 阿里云百炼上可调用，支持 Function Calling，实测可完成 Agent 工具调用 |
| 向量模型 | `text-embedding-v4` | 实测当前账号可调用，向量维度 1024；新版 `qwen3.7-text-embedding` 因账号欠费/未开通额度返回 400 Arrearage |

实测记录（2026-12-25，当前账号/百炼中国大陆节点）：

- `qwen3-max`、`qwen-turbo`、`qwen3-max-2026-01-23`：`404 Model not exist`（已下线/不可用）
- `qwen-plus`、`qwen3.7-plus`、`qwen3.7-flash`、`qwen3.6-plus`、`qwen3.5-flash` 等：模型存在，但当前账号返回 `403 Free quota exhausted`（免费额度用尽）
- `glm-5.3`：调用成功，工具调用成功
- `qwen3.8-flash`、`qwen4-max` 等：在当前节点的 DashScope 接口返回 400（可能需要国际站/其他接入地址，未作为默认）
- `text-embedding-v4` / `text-embedding-v3`：向量化成功（1024 维），作为当前默认向量模型
- `qwen3.7-text-embedding`：调用返回 400 Arrearage（当前账号未开通/欠费），暂不作为默认

> 模型可用性会随账号、地区和平台政策变化。若默认模型不可用，请按下面“模型配置”切换。

## 目录结构

```text
Agent项目/
├── app.py                     # Streamlit 界面入口
├── agent/
│   ├── react_agent.py         # ReAct Agent：流式执行、多轮历史
│   └── tools/
│       ├── agent_tools.py     # 知识检索 / 学习路线 / 主题列表 工具
│       └── middleware.py      # 工具调用与模型调用日志
├── rag/
│   ├── vector_store.py        # Chroma 向量库、MD5 去重增量入库
│   └── rag_service.py         # 检索 + 提示词 + 模型总结
├── model/factory.py           # 模型工厂：DashScope / OpenAI 兼容
├── prompts/
│   ├── main_prompt.txt        # 智能体系统提示词
│   └── rag_summarize.txt      # 资料总结提示词
├── utils/                     # 配置、日志、路径、文件、环境变量工具
├── data/
│   ├── knowledge/             # 深度学习知识库（Markdown）
│   └── external/learning_paths.yml  # 学习路线数据
├── config/
│   ├── rag.yml                # 模型配置
│   ├── chroma.yml             # 向量库、切分、检索参数
│   ├── prompts.yml            # 提示词路径
│   └── agent.yml              # 历史消息数、学习路线路径
├── scripts/
│   ├── build_kb.py            # 构建/重建知识库
│   ├── check_env.py           # 环境自检
│   └── eval_retrieval.py      # 检索评测（Hit@1 / Hit@4）
├── docs/                      # 项目说明、部署说明
├── Dockerfile / start.bat / start.sh
├── requirements.txt
├── .env.example
└── README.md
```

## 快速开始

### 1. 环境要求

- **Python 3.12**（3.10～3.12 一般也可；本项目在 3.12.6 下开发测试）
- 可访问模型服务的网络
- 一个模型 API Key：默认使用阿里云百炼 **DashScope**（`DASHSCOPE_API_KEY`）

### 2. 创建虚拟环境并安装依赖

Windows PowerShell：

```powershell
cd 你的项目目录\Agent项目
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

macOS / Linux：

```bash
cd Agent项目
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

> 也可以用 `start.bat`（Windows）或 `start.sh`（Linux/macOS）自动创建环境、安装依赖并启动。
> 没装 Python 3.12 时，把命令中的 `py -3.12` 换成 `python` / `python3` 即可。

### 3. 配置 API Key

复制 `.env.example` 为 `.env`，填入自己的 Key：

```powershell
Copy-Item .env.example .env
notepad .env
```

`.env` 中至少需要：

```dotenv
DASHSCOPE_API_KEY=sk-你的Key
```

> 也可以不建 `.env`，直接在系统环境变量中设置 `DASHSCOPE_API_KEY`；部署到 Streamlit Cloud 时配置在 Secrets 中。
> `.env` 已被 `.gitignore` 忽略，不会提交到 Git。

### 4. 构建知识库（可跳过）

首次启动应用时会自动把 `data/knowledge/` 下的文档向量化入库；也可以手动构建：

```powershell
.\.venv\Scripts\python.exe scripts\build_kb.py --reset
```

- `--reset`：清空 `chroma/` 与 `md5.text` 后重建（更换向量模型、修改知识库后建议执行）
- 不带参数：增量入库，只处理 MD5 未记录过的新文件

### 5. 启动应用

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

浏览器打开 <http://localhost:8501>。Windows 也可以直接双击 `start.bat`。

### 6. 环境自检（可选）

```powershell
.\.venv\Scripts\python.exe scripts\check_env.py
```

会依次检查：模型配置、向量模型、对话模型、向量库片段数，并给出可读的错误提示。

## 模型配置

### 配置文件

`config/rag.yml`：

```yaml
llm_provider: dashscope
chat_model_name: glm-5.3
embedding_provider: dashscope
embedding_model_name: text-embedding-v4
```

### 环境变量（优先级最高）

| 变量 | 说明 | 示例 |
| --- | --- | --- |
| `DASHSCOPE_API_KEY` | 百炼 API Key（默认方案） | `sk-...` |
| `LLM_PROVIDER` | `dashscope` 或 `openai_compatible` | `dashscope` |
| `CHAT_MODEL` | 覆盖对话模型名 | `glm-5.3` |
| `EMBEDDING_PROVIDER` | `dashscope` 或 `openai_compatible` | `dashscope` |
| `EMBEDDING_MODEL` | 覆盖向量模型名 | `text-embedding-v4` |
| `LLM_API_KEY` / `OPENAI_API_KEY` | OpenAI 兼容服务的 Key | `sk-...` |
| `LLM_BASE_URL` | OpenAI 兼容服务的 Base URL | `https://api.deepseek.com/v1` |
| `LLM_TEMPERATURE` | 采样温度（OpenAI 兼容模式） | `0.2` |
| `EMBEDDING_API_KEY` | 向量服务单独 Key（可选） | `sk-...` |
| `EMBEDDING_BASE_URL` | 向量服务单独 Base URL（可选） | `https://.../v1` |

### 切换到其他服务商

例如使用 DeepSeek 对话模型 + 百炼向量模型：

```dotenv
DASHSCOPE_API_KEY=sk-百炼Key
LLM_PROVIDER=openai_compatible
LLM_API_KEY=sk-DeepSeekKey
LLM_BASE_URL=https://api.deepseek.com/v1
CHAT_MODEL=deepseek-chat
```

再如使用本机 Ollama（需自行安装 Ollama 并拉取模型）：

```dotenv
LLM_PROVIDER=openai_compatible
LLM_API_KEY=ollama
LLM_BASE_URL=http://localhost:11434/v1
CHAT_MODEL=qwen2.5:7b
EMBEDDING_PROVIDER=openai_compatible
EMBEDDING_API_KEY=ollama
EMBEDDING_BASE_URL=http://localhost:11434/v1
EMBEDDING_MODEL=nomic-embed-text
```

> 切换向量模型（尤其是维度变化）后，请运行 `scripts/build_kb.py --reset` 重建向量库。
> 用 OpenAI 兼容向量模型时，`ChatOpenAI`/`OpenAIEmbeddings` 由 `langchain-openai` 提供。

## 知识库更新

- 将新的 `.md` / `.txt` / `.pdf` 文件放入 `data/knowledge/`。
- 重启应用或运行 `scripts/build_kb.py`，系统按文件 MD5 去重并增量入库。
- 切分参数在 `config/chroma.yml`：`chunk_size: 500`、`chunk_overlap: 80`、`k: 4`、`score_threshold: 0.25`。
- 修改了已有文件、更换了向量模型：使用 `--reset` 重建。

## 检索评测

```powershell
.\.venv\Scripts\python.exe scripts\eval_retrieval.py
```

当前实测（k=4，score_threshold=0.25）：

- Hit@1 = 10/11 = 90.9%
- Hit@4 = 11/11 = 100.0%
- 两个无关问题（“如何做红烧肉”“今天天气怎么样”）均被阈值过滤为 0 条结果

详细结果可以在 `docs/项目说明.md` 的“实践探索”一节查看。

## 部署与分享

### 方式一：局域网内分享（最快）

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

同一局域网的其他人在浏览器打开 `http://你的电脑IP:8501`。需要防火墙允许 8501 端口；只建议在可信网络中使用。

### 方式二：部署成公网网站（Streamlit Community Cloud）

1. 将项目推送到 GitHub（不要提交 `.env`、`.venv`、`chroma/`、`logs/` 等，`.gitignore` 已配置）。
2. 打开 <https://share.streamlit.io>，用 GitHub 登录，选择 New app，指定仓库、分支和 `app.py`。
3. 在 Advanced settings 选择 Python 3.12，并在 Secrets 中填写：
   ```toml
   DASHSCOPE_API_KEY = "sk-你的Key"
   ```
4. Deploy。首次启动会自动安装依赖、构建知识库；之后访问分配的 `https://xxx.streamlit.app` 即可。

> 公网应用会消耗应用所有者的 API 额度，请关注账单/额度。Streamlit Cloud 的文件系统在重启后可能被清空，知识库会自动重建（本知识库很小，重建只需数秒）。

### 方式三：Docker 自托管

```powershell
docker build -t dl-qa .
docker run --rm -p 8501:8501 --env-file .env dl-qa
```

如需持久化向量库，可把主机的 `chroma/` 挂载到 `/app/chroma`：

```powershell
docker run --rm -p 8501:8501 --env-file .env -v ${PWD}/chroma:/app/chroma dl-qa
```

### 方式四：Hugging Face Spaces / 其他云平台

- 选择 SDK 为 Streamlit 的 Space，或使用 Dockerfile 模板；
- 把 `DASHSCOPE_API_KEY` 配置到对应的 Secrets / 环境变量中；
- 知识库数据在 `data/knowledge/`，应用启动时自动构建。

更详细的部署步骤与常见问题见 [docs/部署说明.md](docs/部署说明.md)。

## 常见问题

**Q：启动时报 `未配置 DASHSCOPE_API_KEY`？**
A：复制 `.env.example` 为 `.env` 并填入 Key；或确认终端/部署平台已注入环境变量。Streamlit Cloud 要在 Secrets 中配置，而不是只写在代码里。

**Q：对话时报 `Free quota exhausted` / `AllocationQuota.FreeTierOnly`？**
A：当前账号的模型免费额度用尽。可到阿里云百炼控制台开通/充值，或在 `.env` 中把 `CHAT_MODEL` 换成其他可用模型，或切换 `LLM_PROVIDER=openai_compatible` 使用其他服务商。运行 `scripts/check_env.py` 可快速定位。

**Q：报 `Model not exist`？**
A：模型已下线或当前地域不可用。修改 `config/rag.yml` 或环境变量 `CHAT_MODEL`/`EMBEDDING_MODEL`；模型列表以服务商控制台为准。

**Q：报 `No module named 'streamlit'` 或依赖缺失？**
A：说明用的不是项目 `.venv`。请用 `.\.venv\Scripts\python.exe -m streamlit run app.py`，或在 PyCharm 中选择项目 `.venv\Scripts\python.exe` 作为解释器。另注意本应用必须用 `streamlit run` 启动，不能直接 `python app.py`。

**Q：知识库更新了但回答没变？**
A：运行 `scripts/build_kb.py --reset` 重建；或确认新文件放进了 `data/knowledge/`、格式在允许列表中。

**Q：换了向量模型后报维度不匹配？**
A：运行 `scripts/build_kb.py --reset` 清空旧库重建。

**Q：如何在课程报告中说明这个项目？**
A：见 [docs/项目说明.md](docs/项目说明.md)，已按“选题背景、核心原理、实践探索、总结与思考、成员分工”组织；同时提供可直接提交的 Word 版 `docs/项目说明.docx` 与 PDF 版 `docs/项目说明.pdf`（提交前请填写成员分工）。

## 上游与致谢

- 原始项目结构参考了“智扫通机器人智能客服”课程项目（Streamlit + LangChain/LangGraph + Chroma 的 ReAct Agent + RAG 架构），本项目将其改造为深度学习知识问答场景。
- 核心技术：LangChain / LangGraph、Chroma、DashScope（阿里云百炼）、Streamlit。
- 知识库内容为本项目整理撰写的深度学习学习资料，参考了《深度学习》《动手学深度学习》等经典教材的通用知识框架。
