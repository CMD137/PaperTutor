# Milvus 基础速读

本文只覆盖本项目需要的 Milvus 基础知识，重点是：

- Milvus 在 RAG 中的角色
- `langchain_milvus` 提供的主要抽象
- 需要理解的核心概念、API 和参数

---

## 1. Milvus 的角色

Milvus 是向量数据库。

在 RAG 中，它负责两件事：

1. 存储文档 chunk 的向量
2. 根据问题向量检索最相近的 chunk

最小链路可以写成：

```text
文档 -> 切块 -> embedding -> 存入 Milvus
问题 -> embedding -> 在 Milvus 检索 -> 返回相关 chunk
```

Milvus 不负责生成回答，它只负责：

> 存向量、找相似向量

---

## 2. 核心概念

### 2.1 Collection

`Collection` 可以理解成 Milvus 中的一张向量表。

一条记录通常对应一个 chunk，记录中除了向量，还会包含文本和 metadata。

### 2.2 Vector

向量是 embedding 模型把文本转换后的结果。

Milvus 不理解原始自然语言，但可以比较向量之间的相似度。

### 2.3 Dimension

维度就是向量长度，例如：

- `768`
- `1024`

同一个 collection 的向量维度必须一致。

### 2.4 Search

`Search` 表示给定一个 query 向量，返回最相近的若干条记录。

### 2.5 Top-K

`top-k` 表示返回前多少条最相关结果。

在 LangChain 中通常对应：

- `search_kwargs={"k": ...}`

---

## 3. `langchain_milvus` 的位置

`langchain_milvus` 是 LangChain 对 Milvus 的封装层。

关系可以理解成：

```text
Milvus 数据库
    ↑
langchain_milvus
    ↑
VectorStore / Retriever
```

它的作用不是替代 Milvus，而是把 Milvus 接成 LangChain 可直接使用的接口。

---

## 4. `langchain_milvus` 主要 API

### 4.1 `Milvus(...)`

这是向量库对象本身。

典型写法：

```python
vector_store = Milvus(
    embedding_function=embedding,
    collection_name=...,
    connection_args=...,
)
```

作用：

- 连接 Milvus
- 绑定 embedding
- 关联指定 collection
- 提供 LangChain 风格的写入与检索接口

### 4.2 `add_documents(...)`

用于写入 `Document` 列表：

```python
vector_store.add_documents(chunks)
```

背后会完成：

- 提取文本
- 提取 metadata
- 生成向量
- 写入 Milvus

### 4.3 `similarity_search(...)`

按文本问题直接做相似度检索。

它内部会：

- 先把问题做 embedding
- 再搜索 Milvus
- 最后把结果转回 `Document`

### 4.4 `as_retriever(...)`

把 vector store 包装成 LangChain `Retriever`：

```python
retriever = vector_store.as_retriever(search_kwargs={"k": 4})
```

这是 LangChain RAG 代码里最常见的一步。

### 4.5 `Retriever.invoke(...)`

执行检索：

```python
documents = retriever.invoke(question)
```

输入是问题，输出是相关 `Document` 列表。

---

## 5. 关键参数

### 5.1 `collection_name`

决定操作的是哪张 collection。

### 5.2 `embedding_function`

决定文本如何转换成向量。

### 5.3 `EMBEDDING_DIM`

决定期望的向量维度。

必须和 embedding 实际输出一致。

### 5.4 `search_kwargs={"k": ...}`

决定每次检索返回多少条结果。

### 5.5 `metric_type`

相似度度量方式。

文本 embedding 场景常用：

- `COSINE`

---

## 6. 常见问题

### 6.1 向量维度不一致

如果：

- 配置维度
- embedding 实际输出维度
- collection schema 维度

三者不一致，就会出错，或者建出错误的 collection。

### 6.2 collection 复用

如果复用旧 collection，但配置已经变化，容易出现冲突。

测试不同维度或不同实验时，更安全的方式是使用新的 collection 名称。

### 6.3 高层封装的黑盒感

`langchain_milvus` 让代码更短，但也意味着：

- 底层细节被包起来了
- 出错时不如原生方式直观

它简化的是接入方式，不是底层原理。

---

## 7. 最小心智模型

```text
Milvus = 存 chunk 向量 + 找相似 chunk
langchain_milvus = 把 Milvus 包装成 LangChain VectorStore
Retriever = 从 VectorStore 中按问题取相关文档
RAG = 先检索，再生成
```

---

## 8. 建议阅读顺序

读完本文后，建议直接阅读：

1. `rag_app/milvus_store.py`
2. `rag_app/chatbot.py`

这样最容易把：

- Milvus 的角色
- `langchain_milvus` 的包装层
- Retriever 的使用方式

对应起来。
