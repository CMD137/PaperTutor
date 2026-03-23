# LangChain RAG 实验课本：面向微服务的 Python 检索问答后端

这个仓库当前推荐学习分支是：

`experiment/langchain-milvus-retriever`

这条分支的定位很明确：

- 主目标：学习基于 `LangChain` 的 RAG 服务搭建
- 现实目标：后续作为 `JavaWeb` 主服务的 Python RAG 微服务后端
- 学习重点：`VectorStore`、`Retriever`、Prompt 链、服务化拆分

如果你当前最关心的是：

- 怎么用 LangChain 组织一个 RAG 服务
- 怎么让 Python 端变成可被 Java 调用的后端
- 怎么用更“LangChain 标准教程”的方式写 RAG

那么这条分支比 `master` 更适合你。

---

## 1. 先明确：这个项目现在在学什么

这条实验分支不是为了“最底层最透明”，而是为了练这件事：

> 用 LangChain 组织一个可服务化的 RAG 后端

也就是说，这里的重点不再是：

- 手写每一个 Milvus 原生细节

而是：

- 用 LangChain 的 `VectorStore`
- 用 LangChain 的 `Retriever`
- 用 LangChain 的 `Runnable` 组织问答链
- 让这套逻辑以后能平滑变成 HTTP API，被 JavaWeb 主服务调用

你可以把它想成：

```text
JavaWeb 主服务
    -> 调用 Python RAG 服务
        -> LangChain 负责检索与回答链
        -> Milvus 负责向量存储
        -> DashScope 负责 embedding + LLM
```

---

## 2. 为什么这个分支更适合“面向微服务”的学习

这个分支比 `master` 更适合微服务主线学习，主要因为它更贴近 LangChain 典型写法：

- 写入向量库：`vector_store.add_documents(...)`
- 创建检索器：`vector_store.as_retriever(...)`
- 执行检索：`retriever.invoke(question)`
- 组装链路：`RunnableMap | prompt | llm | parser`

这种风格的优点是：

- 代码更短
- 结构更像教程和生产服务代码
- 更容易抽成 service 层
- 更容易后续挂 FastAPI / Flask / gRPC
- 更容易和 LangChain 其他组件继续拼

如果以后你要给 Java 提供这种接口：

```text
POST /ingest
POST /chat
POST /search
```

那这条分支的组织方式会更自然。

---

## 3. 这条分支学什么，不学什么

### 这条分支特别适合学

- LangChain 风格的 RAG 写法
- VectorStore / Retriever 的标准使用方式
- 如何快速组织一个 Python RAG 后端
- 如何让代码更适合 API 服务化
- 如何把检索链路和生成链路拆干净

### 这条分支不如 `master` 适合学

- Milvus 最底层 schema 设计
- 原生 `pymilvus` 的 `insert/search` 细节
- 每一步原始数据结构到底长什么样
- 出 bug 时如何从底层一路查到根因

所以更准确的说法是：

- `experiment` 更适合学 LangChain 应用层
- `master` 更适合学 Milvus 底层和排错

---

## 4. 项目全局图景

先记住这条链：

```text
PDF
  -> PyPDFLoader
  -> Text Splitter
  -> Embedding
  -> langchain-milvus VectorStore
  -> Retriever
  -> Prompt
  -> LLM
  -> Answer
```

这里最重要的变化是中间这段：

```text
Milvus Collection
    被包装成
LangChain VectorStore
    再导出成
Retriever
```

这正是这条分支的核心学习点。

---

## 5. 两阶段理解：建库 vs 问答

和任何 RAG 一样，这个项目还是分两阶段。

### 阶段 A：建库

命令：

```bash
python -m rag_app.app ingest-papers 2310.11511v1.pdf
```

这一步做的是：

1. 读 PDF
2. 切 chunk
3. 生成 embedding
4. 写入 Milvus

### 阶段 B：问答

命令：

```bash
python -m rag_app.app chat
```

这一步做的是：

1. 把用户问题向量化
2. 通过 retriever 检索
3. 把检索结果拼到 prompt
4. 让 LLM 组织回答

---

## 6. 模块阅读顺序

建议你按这个顺序读：

1. `rag_app/app.py`
2. `rag_app/config.py`
3. `rag_app/ingestion.py`
4. `rag_app/milvus_store.py`
5. `rag_app/chatbot.py`
6. `rag_app/prompts.py`
7. `rag_app/dashscope_embeddings.py`

原因：

- 先看入口
- 再看配置
- 再看 ingest
- 再看 vector store 包装
- 再看 retriever + llm 问答链

---

## 7. 模块逐章精读

### 7.1 `rag_app/app.py`

这是 CLI 入口层。

作用很简单：

- 暴露 `ingest-papers`
- 暴露 `chat`
- 调用底层模块

学习重点：

- CLI 层要薄
- 核心逻辑不要写在入口里
- 以后做微服务时，CLI 层会被 API 层替代，但业务层基本能复用

---

### 7.2 `rag_app/config.py`

这里统一管理 `.env` 配置。

重点看两类配置：

- 模型配置
  - `TONGYI_MODEL`
  - `EMBEDDING_MODEL`
  - `EMBEDDING_DIM`
- Milvus 配置
  - `MILVUS_URI`
  - `MILVUS_TOKEN`
  - `MILVUS_DB`
  - `MILVUS_COLLECTION`

学习重点：

- 向量维度不是“普通参数”，而是 schema 约束
- collection 名称决定你到底写进哪张表
- 微服务环境里，配置统一收口非常重要

---

### 7.3 `rag_app/ingestion.py`

这是 LangChain 风格建库流程。

它做的事情是：

```text
load_documents
  -> split_documents
  -> vector_store.add_documents
```

你需要注意这个分支和 `master` 的关键差异：

- `master`：自己先 embedding，再手动组装行，再原生 `insert`
- `experiment`：直接把 `Document` 交给 `langchain-milvus`

也就是说，在这个分支里，LangChain 帮你做了更多事。

---

### 7.4 `rag_app/milvus_store.py`

这是这条分支最值得重点看的文件之一。

它的意义是：

> 把 Milvus 连接封装成 LangChain `Milvus` VectorStore

于是上层代码就可以使用：

- `add_documents()`
- `similarity_search()`
- `as_retriever()`

这也是 LangChain 的典型设计思路：

- 底层是具体数据库
- 上层统一抽象成 vector store

但这个文件里还保留了少量原生 `pymilvus` 逻辑，为什么？

因为真实世界里你会发现：

- 光靠 LangChain 封装并不总是稳
- 某些预检查还是得回到底层做
- 某些兼容性 bug 只能通过底层 bridge 修

这次你实际就踩到了 `langchain-milvus` 的连接 alias 问题。

---

### 7.5 `rag_app/chatbot.py`

这是 LangChain 风格问答主链。

这条分支里，最重要的是理解这行：

```python
self.retriever = self.vector_store.as_retriever(
    search_kwargs={"k": self.settings.k}
)
```

它的意义是：

- `vector_store` 是“存储 + 检索能力”的统一对象
- `as_retriever()` 把它转换成“专门负责找证据”的检索器

然后在后面：

```python
documents = self.retriever.invoke(question)
```

这就变成了一个非常标准的 LangChain 心智模型：

```text
question -> retriever -> documents
documents -> prompt -> llm -> answer
```

这对服务化很重要，因为你以后会自然拆成：

- 检索服务逻辑
- 提示词逻辑
- 生成逻辑

---

### 7.6 `rag_app/prompts.py`

这里负责提示词行为约束。

重点不是“文风”，而是“行为边界”：

- 必须基于检索证据
- 不足时要承认不确定
- 多子问题要拆开回答
- 尽量引用来源

RAG 项目里，prompt 不只是“润色器”，更像“LLM 的行为协议”。

---

### 7.7 `rag_app/dashscope_embeddings.py`

这层包装解决两个现实问题：

- embedding 维度控制
- batch 大小限制

这里的学习重点是：

- LangChain 提供的是通用封装
- 真实项目里常常还要自己包一层适配业务和接口限制

---

## 8. 最重要的 LangChain 概念：VectorStore 和 Retriever

这条分支最适合学的就是这两个概念。

### 8.1 什么是 VectorStore

VectorStore 可以理解成：

> “一个既知道怎么存向量，也知道怎么按相似度取向量的对象”

在这个项目里，它背后实际上是 Milvus。

但在 LangChain 上层，你不再直接写：

- `Collection.insert(...)`
- `Collection.search(...)`

而是写：

- `add_documents(...)`
- `similarity_search(...)`
- `as_retriever(...)`

这就是 LangChain 提供的统一抽象。

### 8.2 什么是 Retriever

Retriever 可以理解成：

> “一个专门负责根据问题找证据文档的组件”

它不负责：

- 最终回答
- 语言组织
- 推理表达

它只负责：

- 输入问题
- 输出相关文档

所以 RAG 链里常见结构就是：

```text
Retriever 负责找材料
LLM 负责读材料并作答
```

---

## 9. 环境准备

### 安装依赖

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### 关键环境变量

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

注意：

- `EMBEDDING_DIM` 要和 collection schema 一致
- 如果你想实验不同维度，最好换 collection 名称
- `MILVUS_DB` 在云上多库场景里也不能忽略

---

## 10. 常用命令

```bash
python -m rag_app.app --help
python -m rag_app.app ingest-papers 2310.11511v1.pdf
python -m rag_app.app chat
```

---

## 11. 建议你怎么学这条分支

### 第一遍：只跑通

- 跑 `ingest-papers`
- 跑 `chat`
- 感受一条标准 LangChain RAG 流程

### 第二遍：重点看这三行

```python
vector_store.add_documents(chunks)
```

```python
self.retriever = self.vector_store.as_retriever(...)
```

```python
documents = self.retriever.invoke(question)
```

如果你能真正讲清楚这三行各自代表什么，这条分支的主线就抓住了。

### 第三遍：想象服务化

你要开始带着下面这些问题看代码：

- 这段逻辑以后应该放在哪个 service 层？
- 如果 JavaWeb 调 Python，这段逻辑该对应哪个 API？
- 输入输出 JSON 应该长什么样？

当你带着这个视角看，这个项目就会自动从“脚本”转成“微服务雏形”。

---

## 12. 为什么这条分支更适合接 JavaWeb 主服务

因为 Java 通常不会直接嵌 Python 检索逻辑，而是通过 HTTP / RPC 调用它。

所以更合理的架构是：

```text
JavaWeb 主服务
    -> 调 Python RAG 服务
        -> LangChain 负责：
           - VectorStore
           - Retriever
           - Prompt
           - LLM 调用
```

从这个目标看，这条分支更适合作为主学习线，因为它更接近未来的服务代码形态。

---

## 13. `langchain-milvus` 的坑：这一章要单独记住

这部分非常重要，因为你已经真实踩到了。

### 坑 1：连接别名问题

你这次最典型的错误是：

```text
ConnectionNotExistException: should create connection first.
```

这不是简单的“没连 Milvus”，而是更具体的问题：

- `langchain-milvus` 内部创建 `MilvusClient`
- `MilvusClient` 用一套连接管理机制
- 但后面 `utility.has_collection()` 又走 ORM alias 机制
- 两套机制没有完全衔接好
- 于是 alias 不存在，直接报错

这个坑说明：

> LangChain 把底层细节藏起来以后，出错时反而更难一眼看出根因

你现在实验分支里之所以能跑，是因为我们专门补了一个 bridge，把 client handler 显式注册回 ORM alias。

### 坑 2：封装层更黑盒

你写的是：

```python
vector_store.add_documents(chunks)
```

但底下实际上发生了很多事：

- 提取文本
- 提取 metadata
- 调 embedding
- 建 collection
- 检查 schema
- 插入数据
- 创建或复用索引

优点是省事。  
缺点是出错时不透明。

### 坑 3：兼容性风险更高

这也是你当初弃用它的核心原因之一。

当你依赖这些层同时工作时：

- `langchain`
- `langchain-core`
- `langchain-community`
- `langchain-milvus`
- `pymilvus`

只要其中某几层内部接口变化，问题就可能非常怪。

---

## 14. 两种写法到底差在哪：`langchain-milvus` 包装了什么

这一章就是你要求的代码对照。

---

### 14.1 建库写法对比

#### LangChain 风格写法

```python
vector_store = get_vector_store(embeddings, settings)
vector_store.add_documents(chunks)
```

这两行背后，`langchain-milvus` 帮你包装了这些事：

- 从 `Document` 中提取 `page_content`
- 从 `Document` 中提取 `metadata`
- 调用 `embedding.embed_documents(...)`
- 检查 collection 是否存在
- 不存在时初始化 collection
- 把文本和 metadata 组织成写入格式
- 调用 Milvus 插入

#### 原生 `pymilvus` 写法

```python
texts = [chunk.page_content for chunk in chunks]
vectors = embeddings.embed_documents(texts)

rows = []
for chunk, vector in zip(chunks, vectors, strict=True):
    rows.append(
        {
            "text": chunk.page_content,
            "source": chunk.metadata.get("source", "unknown"),
            "page": chunk.metadata.get("page", -1),
            "vector": vector,
        }
    )

collection.insert(rows)
collection.flush()
```

这里你能看到的就是 `langchain-milvus` 包装掉的真实细节。

---

### 14.2 检索写法对比

#### LangChain 风格写法

```python
retriever = vector_store.as_retriever(search_kwargs={"k": 4})
documents = retriever.invoke(question)
```

它帮你包装了：

- 对问题做 query embedding
- 调用 Milvus 相似度搜索
- 解析返回结果
- 把结果再包装成 LangChain `Document`

#### 原生 `pymilvus` 写法

```python
query_vector = embedding.embed_query(question)
results = collection.search(
    data=[query_vector],
    anns_field="vector",
    param={"metric_type": "COSINE", "params": {}},
    limit=4,
    output_fields=["text", "source", "page"],
)
```

然后你还得自己做：

```python
documents = []
for result in results[0]:
    entity = result.entity
    documents.append(
        Document(
            page_content=entity.get("text"),
            metadata={
                "source": entity.get("source", "unknown"),
                "page": entity.get("page", "?"),
            },
        )
    )
```

也就是说，`langchain-milvus` 把“搜索 + 结果转文档”的细活帮你包起来了。

---

### 14.3 你真正要记住的一句话

`langchain-milvus` 包装掉的，不是“Milvus 原理”，而是“Milvus 接入细节”。

它帮你省下的是：

- 建表衔接
- 数据结构转换
- embedding 调用衔接
- 搜索结果转 `Document`
- retriever 抽象

但它没有帮你省下这些本质问题：

- 向量维度要一致
- collection 要管理好
- 检索质量仍然取决于 chunk / embedding / top-k
- 兼容性问题还是可能发生

---

## 15. 我对两种方案的建议

基于你当前目标：

> 第一目的是学习基于 LangChain 的 RAG 微服务搭建，并最终连接到 JavaWeb 主服务

我的建议是：

- 主学习线：`experiment/langchain-milvus-retriever`
- 底层排错参考线：`master`

这会是最实用的组合。

因为你现在最应该先学会的是：

- 怎样把 RAG 逻辑组织成服务
- 怎样用 LangChain 的抽象加快搭建
- 怎样设计未来给 Java 用的接口

而不是一上来就把全部底层细节都扛在自己身上。

---

## 16. 下一步最合适学什么

如果以“要接 JavaWeb 主服务”为目标，接下来最自然的下一步不是继续改 CLI，而是：

1. 把这条实验分支改成 FastAPI 微服务
2. 暴露 `/ingest` 和 `/chat` 接口
3. 定义清晰的请求响应 JSON
4. 让 Java 端只负责业务编排，Python 端只负责 RAG

如果你愿意，下一步我就可以直接在这个实验分支上开始搭微服务骨架。
