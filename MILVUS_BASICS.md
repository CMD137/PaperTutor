# Milvus 向量数据库基础速读

这份文档用于给本项目补充一份 Milvus 先导知识。

目标不是覆盖 Milvus 的全部能力，而是帮助你在阅读本项目代码前，先掌握：

- 这个项目会用到哪些 Milvus 基本概念
- 这些概念之间是什么关系
- 常见 API 在做什么
- 常用参数是什么意思

如果你先读这份文档，再看 `rag_app/milvus_store.py`、`rag_app/ingestion.py`、`rag_app/chatbot.py`，理解会顺很多。

---

## 1. Milvus 是什么

Milvus 是一个向量数据库。

它擅长做的事情不是传统 SQL 那种“按精确字段查找”，而是：

> 给定一个向量，快速找到数据库中“最相似”的若干向量。

在 RAG 中，这个能力通常被用来做：

- 把文档 chunk 变成向量存起来
- 把用户问题也变成向量
- 用“问题向量”去找最相关的“文档向量”

所以它解决的是“语义相似检索”问题。

---

## 2. 这个项目里 Milvus 的位置

在本项目中，Milvus 负责的是：

```text
文档 chunk -> embedding -> 存进 collection
用户问题 -> embedding -> 搜索最相近 chunk
```

大模型不直接读整个 PDF，而是先通过 Milvus 找出相关片段，再基于这些片段回答问题。

---

## 3. 最重要的几个概念

### 3.1 Collection

`Collection` 可以理解成 Milvus 里的一张“向量表”。

它和关系型数据库的表有点像，但核心字段通常是向量字段。

本项目里，一张 collection 里会保存：

- `text`
- `source`
- `page`
- `vector`

### 3.2 Schema

`Schema` 是 collection 的字段定义。

它规定：

- 字段名是什么
- 字段类型是什么
- 哪个字段是主键
- 向量字段的维度是多少

### 3.3 Vector Field

向量字段是 Milvus 最核心的字段。

例如：

```python
FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=768)
```

这个定义表示：

- 字段名叫 `vector`
- 类型是浮点向量
- 每个向量长度必须是 `768`

### 3.4 Primary Key

主键用于唯一标识一条记录。

常见做法：

- 手动提供主键
- 让 Milvus 自动生成主键（`auto_id=True`）

本项目常用的是自动主键。

### 3.5 Index

索引不是拿来“存数据”的，而是拿来“加速向量搜索”的。

没有索引也可以查，但通常不适合实际使用。

### 3.6 Search

`search` 是向量检索操作。

输入是：

- query 向量

输出是：

- 最相近的 top-k 条记录

---

## 4. 为什么向量维度特别重要

向量维度是 Milvus 中最容易踩坑、也最必须理解的基础概念。

例如：

- 某个 embedding 模型输出 `1024` 维
- 另一个输出 `768` 维

如果 collection 的向量字段是按 `1024` 建的，就不能再写 `768` 维向量进去。

所以你要记住一句话：

> collection 的向量维度一旦确定，后续写入和检索都必须保持一致。

这也是为什么：

- `EMBEDDING_MODEL`
- `EMBEDDING_DIM`
- `MILVUS_COLLECTION`

这三项通常需要一起考虑。

---

## 5. Milvus 中常见的数据类型

本项目最常见的是这些：

- `INT64`
- `VARCHAR`
- `FLOAT_VECTOR`

常见用途：

- `INT64`：页码、主键
- `VARCHAR`：文本、来源文件名
- `FLOAT_VECTOR`：embedding 向量

---

## 6. 这个项目会接触到的典型 API

下面按“建库 -> 写入 -> 检索”顺序说明。

### 6.1 连接

原生 `pymilvus` 常见写法：

```python
connections.connect(alias="default", uri=..., token=..., db_name=...)
```

作用：

- 建立到 Milvus / Zilliz 的连接
- 后续 collection 操作通过 alias 复用这条连接

### 6.2 判断 collection 是否存在

```python
utility.has_collection("paper_chunks", using="default")
```

作用：

- 判断某张 collection 是否已经存在

### 6.3 创建 collection

```python
collection = Collection(
    name="paper_chunks",
    schema=schema,
    using="default",
)
```

作用：

- 按给定 schema 创建 collection

### 6.4 创建索引

```python
collection.create_index(
    field_name="vector",
    index_params={...},
)
```

作用：

- 给向量字段建立索引

### 6.5 插入数据

```python
collection.insert(rows)
```

作用：

- 把文本、metadata、向量一起写入 collection

### 6.6 刷盘

```python
collection.flush()
```

作用：

- 让刚插入的数据尽快落盘并可见

### 6.7 加载 collection

```python
collection.load()
```

作用：

- 让 collection 进入可检索状态

### 6.8 相似度搜索

```python
results = collection.search(
    data=[query_vector],
    anns_field="vector",
    param={"metric_type": "COSINE", "params": {}},
    limit=4,
    output_fields=["text", "source", "page"],
)
```

作用：

- 用 query 向量搜索最相似的文档向量
- 返回 top-k 结果

---

## 7. 常见参数怎么理解

### 7.1 `dim`

向量维度。

例如：

- `768`
- `1024`

必须和 embedding 实际输出长度一致。

### 7.2 `metric_type`

相似度度量方式。

文本 embedding 场景里最常见的是：

- `COSINE`

表示用余弦相似度衡量“方向是否相近”。

### 7.3 `index_type`

索引类型。

本项目接触到的示例包括：

- `AUTOINDEX`
- `IVF_FLAT`

初学阶段可以先这样理解：

- `AUTOINDEX`：让系统帮你选
- `IVF_FLAT`：较常见、也较容易在教程里看到

### 7.4 `limit`

返回多少条结果。

例如：

```python
limit=4
```

表示取最相近的 4 条。

在 LangChain 里，这通常对应：

- `TOP_K`
- `search_kwargs={"k": 4}`

### 7.5 `output_fields`

指定搜索结果要带回哪些标量字段。

例如：

```python
output_fields=["text", "source", "page"]
```

这样搜索结果里就不只有相似度命中本身，还带有文本和来源信息。

---

## 8. 原生 `pymilvus` 与 `langchain-milvus` 的关系

这两者不是互相替代的数据库，而是：

- `pymilvus`：Milvus 的原生 Python SDK
- `langchain-milvus`：建立在 `pymilvus` 之上的 LangChain 封装层

可以把它们理解成：

```text
Milvus 数据库
    ↑
pymilvus
    ↑
langchain-milvus
```

所以：

- `langchain-milvus` 更偏“LangChain 风格使用体验”
- `pymilvus` 更偏“Milvus 本体控制能力”

---

## 9. 本项目为什么两种写法都值得学

### 学 `langchain-milvus`

有助于理解：

- LangChain 标准 VectorStore 写法
- Retriever 写法
- 更短的 RAG 业务代码

### 学原生 `pymilvus`

有助于理解：

- collection/schema/index/search 的底层概念
- 向量数据到底怎么写入
- 检索结果到底长什么样
- 出错时如何排查根因

---

## 10. 本项目里最需要记住的几条规则

1. embedding 输出维度必须和 collection schema 一致
2. collection 名称会决定你到底在操作哪张表
3. chunk 切分策略会直接影响检索质量
4. Milvus 只负责找相似内容，不负责生成语言回答
5. LLM 的回答质量不仅取决于模型，也取决于检索出来的上下文质量

---

## 11. 最小心智模型

如果你只想先记住一个最小版本，可以记这个：

```text
Milvus = 存向量 + 找相似向量
LangChain = 把检索、提示词、模型调用串起来
RAG = 先检索，再生成
```

---

## 12. 建议如何配合本项目学习

建议阅读顺序：

1. 先读本文件
2. 再读 `README.md`
3. 再看 `rag_app/milvus_store.py`
4. 再看 `rag_app/ingestion.py`
5. 最后看 `rag_app/chatbot.py`

这样会更容易把：

- Milvus 基础概念
- LangChain 抽象
- 项目具体实现

这三层对应起来。
