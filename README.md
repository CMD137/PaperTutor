# LangChain 教学型论文 RAG 助手

本项目演示如何结合 LangChain、Milvus (Zilliz) 与通义千问 ChatTongyi 构建“教学型”论文阅读助手：
1. 将 PDF 论文切分后写入 Milvus，底层向量化模型固定为 `text-embedding-v4`。
2. 通过 ChatTongyi（默认为 `qwen-max`，temperature=0.2）结合检索上下文，输出教学式讲解。
3. 每个答案包含论文本体总结、分步讲解以及练习/反思问题，方便自学。

## 目录结构

```
rag_app/
  app.py            # Typer CLI，提供 ingest/chat 命令
  chatbot.py        # 教学风格的检索问答链
  config.py         # 环境变量与运行参数
  ingestion.py      # PDF 加载、切分、向量化
  milvus_store.py   # Milvus/Zilliz 连接与索引参数
  prompts.py        # 系统提示词与教学指南
  __init__.py       # 便于导入的聚合
README.md
requirements.txt
.env
2310.11511v1.pdf    # 示例论文，可直接 ingest
```

## 模块逐一拆解

为方便教学与复现，这里按模块详细解释主要代码，读者可以一边阅读 README、一边打开对应文件查看实现。

### `rag_app/config.py`
- **入口配置**：`load_dotenv()` 自动加载 `.env`；`RagSettings.from_env()` 把向量模型、LLM、切分粒度、Top-K、Milvus 连接等放进 dataclass，便于在其余模块复用。
- **Milvus 参数**：`MilvusSettings.connection_args()` 兼容两种配置方式——Zilliz Cloud（`uri`+`token`）或自建集群（`host`/`port`/`user`/`password`）；必要的 `db_name`、`collection` 也在这里统一设置。
 - **必填校验**：`ensure_env()` 会在缺少关键 Key（此处为 `DASHSCOPE_API_KEY`）时抛出异常，防止运行过程中才发现鉴权失败。

### `rag_app/milvus_store.py`
- **封装 VectorStore**：`get_vector_store()` 根据传入的 embedding 函数和配置创建 `langchain_milvus.Milvus` 对象；统一使用 `text` 字段保存 chunk 正文。
- **默认索引策略**：演示用 `IVF_FLAT + COSINE`，`nlist=128`；`DEFAULT_SEARCH_PARAMS` 设为 `nprobe=16`，便于课堂上讨论召回/精度的平衡。
- **Schema 预热**：`ensure_collection_schema()` 通过一次空检索触发 collection 初始化，适合第一次教学时验证连接是否正常。
- **向量维度**：集合会以首次写入的向量长度（由 `EMBEDDING_DIM` 或模型默认值决定）自动建表；若要同时实验 768 与 1024，可设置不同 `MILVUS_COLLECTION` 名称分别写入。

### `rag_app/ingestion.py`
- **PDF 加载**：`load_documents()` 调用 `PyPDFLoader` 并补全 `source` metadata；若 Loader 自带页码，也会自动写入 metadata，后续回答中可引用。
- **文本切分**：`split_documents()` 采用 `RecursiveCharacterTextSplitter`，优先按段落/换行切，再退化为空格；`chunk_size`、`chunk_overlap` 均可在 `.env` 中调节，以便比较不同切分设置对检索的影响。
- **写入向量库**：`ingest()` 会先校验是否加载到任何文档，然后用 `DashScopeEmbeddings(model='text-embedding-v4')` 生成向量（可通过 `EMBEDDING_DIM` 切换到 768 等维度），最后调用 Milvus 的 `add_documents()`。函数返回实际入库的 chunk 数，方便在课堂上给出“建库规模”概念。

### `rag_app/prompts.py`
- **系统提示**：`EDUCATOR_SYSTEM_PROMPT` 明确角色是“耐心的研究导师”，强调与前沿工作建立联系并回溯来源。
- **教学三步法**：`GUIDELINE_BLOCK` 规定回答结构——`Thesis`（总结）、`Teach`（引用证据解释）、`Reflect`（练习题/反思）。修改这里即可定制不同教学风格。

### `rag_app/chatbot.py`
- **核心类**：`ChatPaperTutor` 在 `__post_init__()` 中串联 embeddings、Milvus retriever、`ChatTongyi` LLM 以及 prompt。
- **链式组合**：
  - `RunnableMap` 同时准备 `question` 和 `context`，后者通过 `self.retriever.get_relevant_documents()` 找到 `k` 条最相关 chunk，并由 `_format_docs()` 格式化成 `[source: 文件名 p页码]\n正文` 方便引用。
  - `self.prompt → self.llm → StrOutputParser()` 构成最终的 RAG chain。
- **交互方法**：`ask()` 调用链路返回答案并写入 `history`，`pretty_history()` 则按 Q/A 列表输出，便于教学回顾或写入日志。

### `rag_app/app.py`
- **CLI Command**：借助 Typer 暴露 `ingest-papers` 与 `chat` 两个命令，初学者可以依次运行“建库→提问”。
  - `ingest-papers`：接收多个 PDF，逐个调用 `ingest()`；结束时打印集合名与 chunk 数。
  - `chat`：循环读取用户输入；输入 `exit` 或 `quit` 退出；回答时自动加上 “Tutor:” 前缀，模拟导师语气。
- **教学亮点**：Typer 会自动生成 `--help`，适合课堂演示如何快速把 LangChain 管线变成可复用工具。

### `rag_app/__init__.py`
- **聚合导出**：暴露 `RagSettings` 与 `ChatPaperTutor`，后续若要写成 Streamlit/Gradio 前端，只需 `from rag_app import ChatPaperTutor` 即可复用整套逻辑。

## 架构图

```mermaid
graph TD
    CLI["Typer CLI\n(app.py)"] -->|读取 .env| CFG["Config Loader\n(config.py)"]
    CLI -->|ingest 命令| ING["Ingestion Pipeline\n(ingestion.py)"]
    ING -->|PyPDFLoader| DOC["LangChain Documents"]
    DOC -->|Recursive Splitter| CHK["Chunks"]
    CHK -->|text-embedding-v4| EMB["DashScopeEmbeddings"]
    EMB -->|向量写入| MIL["Milvus Vector Store\n(milvus_store.py)"]
    CLI -->|chat 命令| BOT["ChatPaperTutor\n(chatbot.py)"]
    BOT -->|Retriever| MIL
    BOT -->|Prompt+LLM| LLM["ChatTongyi\n(qwen-max)"]
    LLM -->|教学式回答| USER["Learner"]
    BOT -->|Prompt 模板| PRM["prompts.py"]
```

## 调用链（聊天流程）

```mermaid
sequenceDiagram
    participant U as User
    participant CLI as Typer CLI
    participant BOT as ChatPaperTutor
    participant RET as Milvus Retriever
    participant LLM as ChatTongyi

    U->>CLI: 输入问题
    CLI->>BOT: tutor.ask(question)
    BOT->>RET: get_relevant_documents(question)
    RET-->>BOT: 最相近的 k 个 chunks
    BOT->>LLM: system+human prompt（含上下文）
    LLM-->>BOT: 教学式回答
    BOT-->>CLI: 返回文本
    CLI-->>U: 在终端展示总结/讲解/练习
```

## 安装与环境

1. 创建虚拟环境并安装依赖：
   ```bash
   python -m venv .venv
   .\.venv\\Scripts\\activate  # Windows
   pip install -r requirements.txt
   ```
2. 复制/修改 `.env`，填入：
   - `DASHSCOPE_API_KEY`：通义千问 DashScope Token（同时用于 ChatTongyi 和 DashScopeEmbeddings）。
   - `BASE_URL`：ChatTongyi OpenAI-Compatible Endpoint（如不使用兼容模式可留空）。
   - `TONGYI_MODEL`、`TONGYI_TEMPERATURE`（可选）。
   - `EMBEDDING_MODEL` & `EMBEDDING_DIM`（可选）：`text-embedding-v4` 默认 1024 维，如需 768 只需 `EMBEDDING_DIM=768` （DashScope 官方已开放多维度）。
   - `MILVUS_URI` + `MILVUS_TOKEN`（Zilliz Cloud 推荐）或 `MILVUS_HOST`/`PORT`/`USER`/`PASSWORD`/`DB`/`COLLECTION`。

## 数据入库

```bash
python -m rag_app.app ingest-papers 2310.11511v1.pdf
```

- 通过环境变量 `CHUNK_SIZE`、`CHUNK_OVERLAP` 调整切分策略。
- 首次运行会自动创建 `paper_chunks` collection；如果需要特定分区，在 `.env` 设置 `MILVUS_PARTITION`。

## 开始教学对话

```bash
python -m rag_app.app chat
```

CLI 会提示输入问题，助手会检索相应片段并按以下模板回答：
1. **Thesis**：一句话总结论文核心。
2. **Teach**：结合引用分步骤解释。
3. **Reflect**：给出练习或反思问题。

## 后续拓展

- 接入 Streamlit / Gradio，展示检索片段与思维导图。
- 使用 `RunnableWithMessageHistory` 记录多轮上下文。
- 在 Milvus 中增加章节标签字段，支持章节级过滤检索。
- 对接 LangSmith/Helicone 监控延迟与答案质量。

如需补充 Zilliz/Milvus 集群连接信息（URI、Token、用户名等），告诉我即可进一步配置。
