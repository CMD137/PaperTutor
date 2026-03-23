# LangChain + Milvus 学习课本：从 PDF 到 RAG 问答

这不是一个“大而全”的 RAG 项目，而是一个很适合学习的实验项目。

它聚焦在一条最核心的链路上：

1. 读取 PDF 论文
2. 切分成适合检索的文本块
3. 生成向量并写入 Milvus / Zilliz
4. 对用户问题做向量检索
5. 把检索结果交给 LLM 组织答案

如果你正在学 `LangChain`、`Milvus`、`RAG`，这个项目最有价值的地方在于：

- 代码规模小，容易完整看懂
- 既用了 LangChain，又保留了 Milvus 的原生形态
- 没有把关键逻辑都藏进黑盒封装里
- 很适合一边跑、一边看源码、一边改参数做实验

---

## 1. 你会在这个项目里学到什么

读完并跑通这个项目后，你应该能回答这些问题：

- RAG 到底和“直接问大模型”有什么区别？
- 为什么 PDF 不能整篇直接丢进向量库？
- `chunk_size` 和 `chunk_overlap` 为什么会影响检索质量？
- 什么是 embedding，为什么 Milvus 要关心向量维度？
- 为什么 collection 建好后，768 维和 1024 维不能混写？
- LangChain 在这个项目里到底负责什么，不负责什么？
- 为什么我们这里保留 LangChain，但放弃 `langchain-milvus`，改用原生 `pymilvus`？

如果你能把这些问题讲清楚，这个项目就已经学到位了。

---

## 2. 先建立全局图景

先不要急着看代码细节。先把整条链路记住：

```text
PDF
  -> Document Loader
  -> Text Splitter
  -> Embedding Model
  -> Milvus Collection
  -> Similarity Search
  -> Prompt Assembly
  -> LLM Answer
```

这个项目实际上可以拆成两个阶段：

### 阶段 A：建库

目标是把论文变成“可检索知识”。

对应命令：

```bash
python -m rag_app.app ingest-papers 2310.11511v1.pdf
```

### 阶段 B：问答

目标是把用户问题和向量库连接起来，形成 RAG 问答。

对应命令：

```bash
python -m rag_app.app chat
```

建议你把这两个阶段分开理解。很多问题其实根本不在“聊天”这一步，而在“建库”时就已经埋下了。

---

## 3. 为什么这个项目适合学 LangChain

很多人一开始学 LangChain，会陷入两个误区：

- 误区 1：以为 LangChain 是一个“帮你自动做 RAG 的魔法框架”
- 误区 2：以为只要套上 LangChain 的高层封装，项目就自然正确

这个项目正好能帮你摆正理解。

在这里，LangChain 主要负责这些事：

- 用 `PyPDFLoader` 把 PDF 变成 `Document`
- 用 `RecursiveCharacterTextSplitter` 做文本切分
- 用 `ChatPromptTemplate` 组装 prompt
- 用 `RunnableMap` / `RunnableLambda` 组织链路
- 用 `StrOutputParser` 把模型输出整理成字符串

但 LangChain **不负责**：

- 决定你的 chunk 怎么切才最好
- 决定你的 embedding 模型是否适合
- 自动保证 Milvus schema 正确
- 自动保证检索结果就一定高质量
- 自动保证 prompt 不胡说

你可以把 LangChain 理解成“RAG 的编排层”，不是“RAG 正确性的来源”。

---

## 4. 为什么这个项目保留 LangChain，但不用 `langchain-milvus`

这是这个项目很有教学价值的一点。

项目现在的做法是：

- 保留 LangChain 在文档加载、切分、prompt 链上的优势
- 放弃 `langchain-milvus`
- 直接使用原生 `pymilvus`

这样做的原因很现实：

- 之前项目已经踩过 `langchain` 各种插件之间的兼容性坑
- 使用原生 `pymilvus` 后，Milvus 的 schema、index、insert、search 都更透明
- 出问题时更容易判断到底是“LangChain 封装层的问题”还是“Milvus 本身的问题”

从学习角度看，这反而是好事。

因为你会直接接触这些真正重要的概念：

- `Collection`
- `CollectionSchema`
- `FieldSchema`
- `FLOAT_VECTOR`
- `create_index`
- `insert`
- `search`
- 向量维度一致性

这比只记住一个高层 `vectorstore.add_documents()` 更扎实。

---

## 5. 项目结构怎么读

建议你按下面顺序读代码。

```text
rag_app/
  app.py
  config.py
  ingestion.py
  dashscope_embeddings.py
  milvus_store.py
  prompts.py
  chatbot.py
```

推荐阅读顺序：

1. `app.py`
2. `config.py`
3. `ingestion.py`
4. `dashscope_embeddings.py`
5. `milvus_store.py`
6. `prompts.py`
7. `chatbot.py`

为什么这样排：

- 先从入口看整体流程
- 再看配置，知道运行时依赖什么
- 再看建库链路
- 然后看 embedding 与 Milvus 的底层细节
- 最后看聊天阶段，把检索和生成串起来

---

## 6. 模块逐章精读

### 6.1 `rag_app/app.py`

这是 CLI 入口。

它做的事情其实很简单：

- 暴露 `ingest-papers` 命令
- 暴露 `chat` 命令
- 调用底层业务函数

这里最值得学习的点不是功能，而是工程习惯：

- 入口层要尽量薄
- CLI 只做参数收集与流程分发
- 核心逻辑放到独立模块，后续才方便测试、复用和替换前端

你以后如果把这个项目改成 Web UI，通常 `app.py` 基本可以不动，真正复用的是底层模块。

---

### 6.2 `rag_app/config.py`

这里负责把 `.env` 里的环境变量整理成结构化配置。

核心对象有两个：

- `MilvusSettings`
- `RagSettings`

为什么这一步重要？

因为真实项目里，RAG 的问题经常不是“代码错了”，而是“配置不一致”：

- embedding 模型换了，但 collection 还是旧维度
- Milvus collection 名字没换，结果写进旧表
- `TOP_K` 太小，检索不到足够证据
- API Key 没配对，运行时才爆掉

所以把配置集中起来，本质上是在降低认知负担。

你还要特别注意 `EMBEDDING_DIM`：

- 这不是“模型输出的一个小参数”
- 它会直接影响 Milvus schema
- collection 一旦建立，向量维度就固定了

这也是你之前碰到维度冲突报错的根因。

---

### 6.3 `rag_app/ingestion.py`

这是项目的建库主流程。

它对应一条很标准的 RAG ingest pipeline：

```text
load_documents
  -> split_documents
  -> embed_documents
  -> insert into Milvus
```

这里有三个特别重要的学习点。

#### 学习点 1：什么是 LangChain `Document`

`Document` 一般包含两部分：

- `page_content`：正文
- `metadata`：来源文件、页码等附加信息

这意味着：LangChain 不只是帮你保存文本，还帮你把“文本 + 来源”捆在一起。

在 RAG 里，`metadata` 非常重要，因为：

- 可以给回答加来源引用
- 可以做过滤检索
- 可以支持按文件、章节、页码回溯

#### 学习点 2：为什么一定要切块

很多初学者会问：为什么不把整篇论文直接 embedding？

因为整篇太长会带来三个问题：

- 向量过于粗糙，语义混得太多
- 检索命中后上下文过大，不适合直接喂给 LLM
- 用户问题通常只对应论文中的局部内容，不需要整篇一起参与匹配

所以我们把长文档切成 chunk。

#### 学习点 3：为什么要 overlap

如果 chunk 完全不重叠，就可能出现：

- 概念定义在 chunk A 末尾
- 方法解释在 chunk B 开头
- 检索时只命中 A 或只命中 B

这会让模型看到的证据不完整。

所以 `chunk_overlap` 的作用，是让边界信息有一点冗余，减少语义被切断的概率。

---

### 6.4 `rag_app/dashscope_embeddings.py`

这个模块做了一件很典型、很真实的事：

> 在 LangChain 自带封装的基础上，包一层适配项目需要的行为。

这里主要补了两点：

- 指定输出维度
- 控制批量大小

为什么这很重要？

#### 向量维度

在“调用 embedding 接口”的视角里，向量维度像是模型参数。

但在“向量数据库”的视角里，向量维度是 schema 的一部分。

所以它不是一个“随便改改”的设置。

#### 批量限制

你已经实际踩到了这个坑：

- 业务上：我们想一次处理 150 个 chunk
- 接口上：DashScope 单次最多允许 10 条

所以必须自己做 batching。

这也是工程上很常见的一类代码：不是算法复杂，而是要把“业务批量”和“接口限制”对齐。

---

### 6.5 `rag_app/milvus_store.py`

这是 Milvus 学习最核心的一章。

你应该重点理解这些对象：

#### `Collection`

可以把它理解成向量数据库的一张表。

这张表不是只存向量，它还可以存：

- 原始文本
- 来源文件名
- 页码
- 其他 metadata

#### `CollectionSchema`

这是表结构定义。

在这个项目里，字段有：

- `id`
- `text`
- `source`
- `page`
- `vector`

其中最关键的是：

```python
FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=vector_dim)
```

这一行定义了：

- 这是一个向量字段
- 向量类型是浮点数组
- 维度是固定的

一旦这张表按 `dim=1024` 建好了，后续就不能写 `768` 维向量进去。

这不是项目自己的规则，是向量数据库 schema 的约束。

#### `create_index`

向量索引的作用不是“存数据”，而是“让搜索更快、更可用”。

这个项目里用了：

- `metric_type = COSINE`
- `index_type = AUTOINDEX`

为什么这样选？

- 文本 embedding 常用余弦相似度
- `AUTOINDEX` 适合实验项目，减少你在索引选择上的负担

#### `insert`

把数据真正写入 collection。

注意这里插入的不是“只有向量”，而是一整行结构化数据：

- `text`
- `source`
- `page`
- `vector`

这就是为什么后续聊天阶段既能检索，又能引用来源。

#### `search`

聊天阶段会对用户问题做 embedding，然后拿 query 向量去 collection 里搜索相似向量。

本质上是：

```text
query vector
  vs
document vectors
```

Milvus 返回的是最相近的若干条记录，也就是常说的 top-k。

---

## 7. `rag_app/prompts.py` 为什么也很重要

很多人学 RAG 时，只盯着向量库和检索，却忽略了 prompt 层。

但 prompt 实际上决定了一个关键问题：

> 模型会不会老老实实使用检索到的证据。

这个项目的 prompt 不是为了“文风好看”，而是为了约束行为：

- 优先基于上下文回答
- 不足时承认不确定
- 不要编造页码、章节号、实验结果
- 多个子问题要拆开回答
- 尽量带来源引用

所以 prompt 在 RAG 里更像“行为协议”，不是简单的文案。

---

## 8. `rag_app/chatbot.py` 是怎样把检索和生成接起来的

这是聊天阶段的主模块。

你可以把它理解成四步：

### 第一步：对用户问题做向量化

```text
question -> query embedding
```

### 第二步：去 Milvus 做相似度搜索

```text
query vector -> Milvus search -> top-k chunks
```

### 第三步：把命中的 chunk 格式化成可读上下文

项目里会格式化成类似：

```text
[证据1] [source: xxx.pdf p3]
...
```

这一步不是装饰，而是为了让模型更容易引用来源，也让你更容易 debug。

### 第四步：把 `question + context` 一起交给 LLM

LangChain 在这里负责把：

- system prompt
- answer template
- question
- retrieved context

拼成一条可以执行的 runnable 链。

---

## 9. 两张你一定要记住的图

### 图 A：建库流程

```mermaid
graph TD
    PDF["PDF 文件"] --> LOADER["PyPDFLoader"]
    LOADER --> DOC["LangChain Documents"]
    DOC --> SPLIT["RecursiveCharacterTextSplitter"]
    SPLIT --> CHUNK["Chunks"]
    CHUNK --> EMB["DashScope Embedding"]
    EMB --> MIL["Milvus Collection"]
```

### 图 B：聊天流程

```mermaid
graph TD
    Q["用户问题"] --> QEMB["Query Embedding"]
    QEMB --> SEARCH["Milvus Search"]
    SEARCH --> TOPK["Top-K Chunks"]
    TOPK --> PROMPT["Prompt Assembly"]
    PROMPT --> LLM["ChatTongyi"]
    LLM --> A["最终回答"]
```

---

## 10. 环境准备

### 安装依赖

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### 关键环境变量

你至少需要这些：

```env
DASHSCOPE_API_KEY=...
BASE_URL=...
MILVUS_URI=...
MILVUS_TOKEN=...
MILVUS_DB=paper_rag
MILVUS_COLLECTION=paper_chunks
EMBEDDING_MODEL=text-embedding-v4
EMBEDDING_DIM=1024
```

注意这几个学习重点：

- `MILVUS_COLLECTION` 决定你写到哪张 collection
- `EMBEDDING_DIM` 必须和该 collection 的 schema 一致
- 如果你想实验不同维度，最好换一个新的 collection 名字

---

## 11. 怎么真正带着问题去学

不要只是“运行成功”就结束。建议你按下面顺序做实验。

### 实验 1：先跑通 ingest

```bash
python -m rag_app.app ingest-papers 2310.11511v1.pdf
```

观察这些输出：

- 加载了多少页
- 切成了多少 chunk
- 最终插入了多少条

思考：

- 为什么 30 页最后会变成 150 个 chunk？
- 如果我把 `CHUNK_SIZE` 调大，会发生什么？

### 实验 2：再跑 chat

```bash
python -m rag_app.app chat
```

建议先问这几类问题：

- 这篇论文解决什么问题？
- 该论文相比已有方法新在哪里？
- 这篇论文的方法流程是什么？
- 论文实验验证了什么？

思考：

- 回答里有没有真正引用证据？
- 回答是在“总结”，还是在“泛泛发挥”？
- top-k 如果变大，回答会更好还是更散？

### 实验 3：改参数看效果

优先改这几个：

- `CHUNK_SIZE`
- `CHUNK_OVERLAP`
- `TOP_K`
- `EMBEDDING_DIM`
- `MILVUS_COLLECTION`

你会很快意识到：RAG 的效果往往不是“换个大模型”决定的，而是这些基础参数决定的。

---

## 12. 你已经踩过、也最值得记住的两个坑

### 坑 1：向量维度不一致

你之前遇到的典型问题是：

```text
collection uses dim=1024
but config requested dim=768
```

这说明：

- collection 是按 1024 维建立的
- 当前 embedding 配置却在输出 768 维

这类问题不是 prompt 问题，也不是 LangChain 问题，而是向量库 schema 问题。

### 坑 2：embedding 接口 batch 超限

你也已经踩到过：

```text
batch size is invalid, it should not be larger than 10
```

这说明：

- 业务上可以一次处理很多 chunk
- 但第三方 embedding API 并不接受这么大的单批请求

所以工程上要自己做分批。

这也是为什么项目里会有 `dashscope_embeddings.py` 这一层包装。

---

## 13. 当前项目不是“完整产品”，而是“学习实验台”

它现在更像一个教学用最小系统，而不是生产级 RAG 产品。

这正是它的优点。

因为你可以在这上面继续练这些方向：

- 给 chunk 增加更多 metadata
- 调整检索策略
- 加 rerank
- 加多轮对话记忆
- 加 Web UI
- 加测试
- 做 collection 版本管理

当你把这些都做过一遍，你对 LangChain 和 Milvus 的理解会比只看教程深得多。

---

## 14. 建议你的学习顺序

如果你想把这个项目真的当“课本”来学，我建议按下面顺序推进：

### 第一遍：跑通

- 配好 `.env`
- 运行 `ingest-papers`
- 运行 `chat`

目标：知道项目能跑。

### 第二遍：看代码

- 先读 `app.py`
- 再读 `config.py`
- 再读 `ingestion.py`
- 再读 `milvus_store.py`
- 最后读 `chatbot.py`

目标：知道每个模块负责什么。

### 第三遍：做实验

- 改 chunk 参数
- 改 top-k
- 改 collection 名称
- 重新 ingest
- 对比 chat 输出

目标：知道参数和效果之间的关系。

### 第四遍：开始自己改功能

- 改 prompt
- 改输出格式
- 改检索逻辑
- 加新 metadata

目标：从“读懂”进入“能主导修改”。

---

## 15. 最后给你的阅读建议

学这个项目时，尽量不要只停留在“知道 API 名字”。

你应该追着这几类问题去读：

- 这一步输入的数据长什么样？
- 这一步输出的数据长什么样？
- 这一步为什么放在这里，而不是放在别处？
- 这一层到底是 LangChain 负责，还是 Milvus 负责，还是我们自己负责？

如果你一直带着这四个问题读代码，这个项目就真的会从“样例仓库”变成你的“学习课本”。

---

## 16. 常用命令

```bash
python -m rag_app.app --help
python -m rag_app.app ingest-papers 2310.11511v1.pdf
python -m rag_app.app chat
```

---

## 17. 下一步可以怎么继续学

如果你愿意，接下来我们可以继续把这个“课本版项目”再往前推一层。我建议的方向有三个：

1. 给 README 再加“每章配套练习题”
2. 给项目补一个 `tests/`，把它变成“边学边测”的教材
3. 给 `chat` 增加更强的检索可视化，让你看到每次到底命中了哪些 chunk

如果目标是学习，我最推荐第 `1 + 2` 条，收益会很高。
