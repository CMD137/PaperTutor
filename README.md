# LangChain + Milvus RAG 学习课本

这个仓库当前最适合作为一份教学型实验项目来学习：

- `LangChain` 如何组织 RAG 链路
- `Milvus` 如何承担向量存储与检索
- 一篇 PDF 论文如何变成“可检索知识”
- 一个最小 RAG 项目如何从建库走到问答

这份 README 的目标不是强调部署、微服务或前后端对接，而是把注意力放在：

> 基于 Milvus 的 LangChain RAG 项目，到底是怎么搭起来的。

---

## 1. 这个项目适合拿来学什么

读这个项目时，你应该重点学会这些问题：

- RAG 和“直接问大模型”有什么区别？
- 为什么 PDF 不能整篇直接塞进向量库？
- `chunk_size` 和 `chunk_overlap` 为什么会影响检索效果？
- 什么是 embedding？为什么 Milvus 要关心向量维度？
- LangChain 在这个项目里负责什么，不负责什么？
- `langchain-milvus` 和原生 `pymilvus` 的区别是什么？
- retriever 到底是什么，它和 vector store 是什么关系？

如果你能把这些问题讲清楚，这个项目就不只是“跑通了”，而是真的学到了。

---

## 2. 项目现在的学习主线

当前推荐学习分支是：

`experiment/langchain-milvus-retriever`

原因不是因为它“绝对更好”，而是因为它更适合作为 LangChain 教学主线：

- 用 `langchain-milvus` 连接 Milvus
- 用 `VectorStore` 抽象组织向量库
- 用 `Retriever` 抽象组织检索
- 用 `RunnableMap`、Prompt、LLM 串成完整 RAG 问答链

如果你把这个分支学懂了，你会更容易理解典型 LangChain 教程中的 RAG 写法。

而 `master` 分支则更偏底层透明，适合对照着理解 Milvus 本体和排错细节。

---

## 3. 先建立整体图景

不要一开始就陷进某个文件。先把整个链路记住：

```text
PDF
  -> Loader
  -> Documents
  -> Text Splitter
  -> Chunks
  -> Embedding
  -> Milvus
  -> Retriever
  -> Prompt
  -> LLM
  -> Answer
```

这就是一个最小 RAG 项目的骨架。

你可以再把它拆成两阶段：

### 阶段 A：建库

把论文变成“可检索知识”。

### 阶段 B：问答

把用户问题变成 query，去 Milvus 检索，再交给 LLM 作答。

---

## 4. 为什么这个项目适合学 LangChain

很多初学者会误以为：

- LangChain 会自动把 RAG 做对
- 只要用了 LangChain，高层封装就能解决所有问题

这个项目正好能帮你建立更准确的认识。

在这里，LangChain 主要负责：

- 文档加载
- 文本切分
- prompt 组织
- retriever 调用
- runnable 链路拼装
- LLM 输出解析

但 LangChain 不会自动替你解决：

- chunk 是否切得合理
- embedding 是否适合当前文档
- collection 维度是否正确
- 检索结果是否真的高质量
- 第三方库兼容性问题

所以更准确的说法是：

> LangChain 是 RAG 的编排层，不是 RAG 正确性的保证器。

---

## 5. 为什么这个项目同时值得学 Milvus

这个项目虽然是 LangChain 主线，但 Milvus 仍然是核心角色。

因为 RAG 的关键不是“把大模型叫起来”，而是：

> 如何把知识存进去，以及如何把相关知识找出来。

Milvus 在这个项目里负责的就是这件事。

你要特别理解这几个概念：

- `collection`
- `schema`
- `vector field`
- `index`
- `search`
- 向量维度

其中最重要的一条是：

> collection 一旦按某个维度建好，后续写入的向量长度必须一致。

你之前碰到的 `1024 vs 768` 冲突，就是这条规则的直接体现。

---

## 6. 项目结构怎么读

推荐按这个顺序看：

```text
rag_app/
  app.py
  config.py
  ingestion.py
  milvus_store.py
  chatbot.py
  prompts.py
  dashscope_embeddings.py
```

建议阅读顺序：

1. `app.py`
2. `config.py`
3. `ingestion.py`
4. `milvus_store.py`
5. `chatbot.py`
6. `prompts.py`
7. `dashscope_embeddings.py`

原因是：

- 先从入口建立整体流程
- 再看配置
- 再看建库
- 再看向量存储
- 最后看问答链

---

## 7. 模块逐章精读

### 7.1 `rag_app/app.py`

这是项目入口。

它暴露了两个命令：

- `ingest-papers`
- `chat`

这里最重要的学习点是：

- CLI 层要薄
- 入口只负责接收命令和调用业务模块
- 具体逻辑应该放在独立文件里

这是一种很值得学的工程习惯。

---

### 7.2 `rag_app/config.py`

这里负责统一读取 `.env`。

重点要学会这几类配置：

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

- 向量维度不是“普通参数”，而是向量库 schema 的一部分
- collection 名称决定你到底写进哪张表
- RAG 项目中，配置不一致比代码 bug 更常见

---

### 7.3 `rag_app/ingestion.py`

这是建库主流程。

它对应这条链：

```text
load_documents
  -> split_documents
  -> add_documents
```

这里最值得重点理解三件事。

#### 第一件：什么是 `Document`

LangChain 的 `Document` 通常包含：

- `page_content`
- `metadata`

这意味着它不是“只有文本”，而是“文本 + 来源信息”的组合。

这在 RAG 里非常关键，因为后续回答需要能回溯来源。

#### 第二件：为什么要切 chunk

整篇论文太长，不适合直接做一个整体向量。

原因包括：

- 语义太粗
- 检索不精确
- 命中后上下文太大

所以必须切块。

#### 第三件：为什么要 overlap

因为知识点经常跨 chunk 边界。

`chunk_overlap` 的作用，是减少边界切断语义的问题。

---

### 7.4 `rag_app/milvus_store.py`

这是这个实验分支最重要的文件之一。

它的作用是：

> 把 Milvus 包装成 LangChain 可直接使用的 `VectorStore`

这里你需要理解两个层次：

#### 第一层：Milvus 本体

Milvus 本身关心的是：

- collection
- schema
- vector field
- index
- search

#### 第二层：LangChain 抽象

LangChain 希望把上面这些底层能力统一成：

- `add_documents()`
- `similarity_search()`
- `as_retriever()`

这就是 `langchain-milvus` 在做的事情：

> 它没有改变 Milvus 的本质，只是把 Milvus 接成了 LangChain 认识的接口。

---

### 7.5 `rag_app/chatbot.py`

这是问答链的核心。

最值得关注的是这两行：

```python
self.retriever = self.vector_store.as_retriever(
    search_kwargs={"k": self.settings.k}
)
```

以及：

```python
documents = self.retriever.invoke(question)
```

这两行体现了 LangChain RAG 的标准思路：

- `VectorStore` 负责“存 + 查”
- `Retriever` 负责“根据问题找证据”
- `LLM` 负责“读证据并回答”

这是你以后看大多数 LangChain RAG 示例时会反复遇到的结构。

---

### 7.6 `rag_app/prompts.py`

这里决定模型怎么使用检索上下文。

重点不是“文风”，而是“行为约束”：

- 必须优先基于检索证据回答
- 不确定时要承认不知道
- 不要编造页码、章节号、实验结果
- 多子问题要分开回答

在 RAG 里，prompt 更像一份“行为协议”。

---

### 7.7 `rag_app/dashscope_embeddings.py`

这个模块的重点是两个现实工程问题：

- embedding 输出维度
- embedding API 的 batch 限制

它提醒你一件很重要的事：

> LangChain 提供的是通用抽象，但真实项目常常还要自己包一层。

---

## 8. 当前分支最该学的两个概念

### 8.1 什么是 VectorStore

可以把 `VectorStore` 理解成：

> 一个统一抽象，表示“我能存向量，也能按相似度找向量”。

在这个项目里，底层实现是 Milvus。

但上层 LangChain 代码并不直接写：

- `Collection.insert(...)`
- `Collection.search(...)`

而是写：

- `add_documents(...)`
- `similarity_search(...)`
- `as_retriever(...)`

这就是 LangChain 的价值之一：统一接口。

### 8.2 什么是 Retriever

Retriever 可以理解成：

> 一个专门负责“找证据文档”的组件。

它的职责很单纯：

- 输入：用户问题
- 输出：相关文档列表

它不负责最终语言表达。

所以典型 RAG 链可以简化成：

```text
question -> retriever -> documents -> llm -> answer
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

注意这些学习重点：

- `MILVUS_COLLECTION` 决定写到哪张 collection
- `EMBEDDING_DIM` 必须和 schema 一致
- 想测试不同维度时，最好换 collection 名称

---

## 10. 常用命令

```bash
python -m rag_app.app --help
python -m rag_app.app ingest-papers 2310.11511v1.pdf
python -m rag_app.app chat
```

---

## 11. 最推荐的学习方式

### 第一遍：先跑通

先跑：

```bash
python -m rag_app.app ingest-papers 2310.11511v1.pdf
python -m rag_app.app chat
```

目标：先建立“一个最小 RAG 项目是能跑起来的”直觉。

### 第二遍：抓主线

重点盯住这几行：

```python
vector_store.add_documents(chunks)
```

```python
self.retriever = self.vector_store.as_retriever(...)
```

```python
documents = self.retriever.invoke(question)
```

如果你能讲清楚这三行各代表什么，这条分支的主线就抓住了。

### 第三遍：做参数实验

优先改这些：

- `CHUNK_SIZE`
- `CHUNK_OVERLAP`
- `TOP_K`
- `EMBEDDING_DIM`
- `MILVUS_COLLECTION`

去观察：

- 检索结果是否变好
- 回答是否更具体
- 是否更容易丢失上下文

---

## 12. `langchain-milvus` 的坑：需要单独记住

这部分非常重要，因为你已经真实踩过。

### 坑 1：连接 alias 问题

你实际遇到过的报错是：

```text
ConnectionNotExistException: should create connection first.
```

这不是简单的“没连上 Milvus”，而是更具体的问题：

- `langchain-milvus` 内部创建 `MilvusClient`
- `MilvusClient` 用一套连接机制
- 后面又走 ORM alias 机制去 `has_collection`
- 两套机制衔接得不稳定

这就是为什么实验分支里专门补了连接桥接逻辑。

### 坑 2：高层封装更黑盒

你写的是：

```python
vector_store.add_documents(chunks)
```

但底层其实发生了很多事：

- 提取文本
- 提取 metadata
- 调 embedding
- 检查或初始化 collection
- 插入数据
- 创建或复用索引

这带来的特点是：

- 优点：写起来短
- 缺点：出错时不透明

### 坑 3：兼容性风险更高

这里链路里涉及的层很多：

- `langchain`
- `langchain-core`
- `langchain-community`
- `langchain-milvus`
- `pymilvus`

层一多，兼容性问题就更容易冒出来。

---

## 13. 代码对照：`langchain-milvus` 到底包装了什么

这一章专门回答：

> 它到底帮你省掉了哪些代码？

---

### 13.1 建库写法对比

#### LangChain 风格写法

```python
vector_store = get_vector_store(embeddings, settings)
vector_store.add_documents(chunks)
```

这背后它帮你做了：

- 从 `Document` 提取 `page_content`
- 从 `Document` 提取 `metadata`
- 调用 `embedding.embed_documents(...)`
- 检查 collection
- 初始化或复用 collection
- 组织写入结构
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

也就是说，它包装掉的是：

- 文档到写入结构的转换
- embedding 调用衔接
- 插入流程封装

---

### 13.2 检索写法对比

#### LangChain 风格写法

```python
retriever = vector_store.as_retriever(search_kwargs={"k": 4})
documents = retriever.invoke(question)
```

它帮你包装了：

- query embedding
- Milvus search
- 返回结果解析
- 结果转回 `Document`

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

然后你还要自己转换：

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

所以它包装掉的是：

- 搜索执行
- 搜索结果转文档
- retriever 抽象

---

### 13.3 你真正要记住的一句话

`langchain-milvus` 包装掉的是“Milvus 接入细节”，不是“RAG 原理”。

它帮你省的是：

- 文档转换
- 向量写入衔接
- 检索结果转换
- retriever 接口

但它没有帮你省掉这些本质问题：

- 向量维度一致性
- chunk 质量
- top-k 设置
- embedding 质量
- 兼容性问题

---

## 14. 我对这个项目当前学习路线的建议

如果你的当前目标是：

> 学基于 Milvus 的 LangChain RAG 项目搭建

那这条实验分支很适合作为主学习线。

建议你这样学：

1. 先跑通
2. 再理解 `VectorStore` 和 `Retriever`
3. 再对照 `master` 看底层原理
4. 最后自己改参数、改 prompt、改检索逻辑

这样你既能抓到 LangChain 主线，又不会被封装层困住。

---

## 15. 下一步最值得做什么

如果你要继续把这个项目当教材来学，下一步最合适的是：

1. 给 README 每一章补“思考题”
2. 给项目补 `tests/`
3. 加一个“检索结果可视化输出”，方便观察命中了哪些 chunk

如果是纯学习目的，我最推荐先做第 `1` 条。
