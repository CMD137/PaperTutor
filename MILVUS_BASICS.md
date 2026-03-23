# Milvus 基础速读

这份文档只讲本项目真正需要的 Milvus 前置知识。

目标是让你在阅读当前项目代码时，先知道：

- Milvus 在 RAG 里负责什么
- `langchain_milvus` 把 Milvus 包装成了什么
- 本项目需要理解哪些核心概念和 API

不展开与当前项目关系不大的内容。

---

## 1. Milvus 在这个项目里做什么

Milvus 是向量数据库。

在本项目中，它负责两件事：

1. 存储文档 chunk 的向量
2. 根据用户问题的向量，搜索最相近的 chunk

也就是说，Milvus 不负责生成回答，它只负责：

> 存向量、找相似向量

---

## 2. Milvus 在 RAG 里的最小角色

一个最小 RAG 检索链可以写成：

```text
文档 -> 切块 -> embedding -> 存入 Milvus
问题 -> embedding -> 在 Milvus 检索 -> 返回相关 chunk
```

然后这些 chunk 再交给 LLM 回答。

所以：

- LLM 负责回答
- Milvus 负责找资料

---

## 3. 只需要先掌握的几个概念

### 3.1 Collection

`Collection` 可以理解成 Milvus 里的一张向量表。

本项目里，一条记录通常对应一个 chunk，记录中不仅有向量，还会带着文本和 metadata。

### 3.2 Vector

向量是 embedding 模型把文本转换后的结果。

Milvus 不理解原始自然语言，但可以比较向量之间的相似度。

### 3.3 Dimension

维度就是向量长度，比如：

- `768`
- `1024`

这是最重要的约束之一：

> 同一个 collection 的向量维度必须一致。

### 3.4 Search

搜索时，Milvus 接收一个 query 向量，然后返回最相近的若干条记录。

这就是语义检索的核心。

### 3.5 Top-K

`top-k` 就是返回前多少条最相关结果。

在本项目里，它通常对应：

- `TOP_K`
- `search_kwargs={"k": ...}`

---

## 4. 为什么当前项目主要看 `langchain_milvus`

当前主线分支使用的是：

`langchain_milvus`

它的作用不是替代 Milvus，而是把 Milvus 封装成 LangChain 风格的接口。

你可以把关系理解成：

```text
Milvus 数据库
    ↑
langchain_milvus
    ↑
本项目中的 VectorStore / Retriever
```

也就是说，本项目学习的重点不是原生 SDK 全套 API，而是：

> Milvus 被接入 LangChain 之后，项目代码是怎么组织的。

---

## 5. 当前项目里最重要的 `langchain_milvus` API

### 5.1 `Milvus(...)`

这是 LangChain 封装后的向量库对象。

在项目里大致对应：

```python
vector_store = Milvus(
    embedding_function=embedding,
    collection_name=...,
    connection_args=...,
    ...
)
```

它的作用是：

- 连接 Milvus
- 绑定 embedding
- 关联指定 collection
- 提供 LangChain 风格的写入与检索接口

### 5.2 `add_documents(...)`

用于写入 `Document` 列表：

```python
vector_store.add_documents(chunks)
```

它背后会做这些事：

- 提取 `Document.page_content`
- 提取 `Document.metadata`
- 调用 embedding 生成向量
- 把文本、metadata、向量写入 Milvus

这就是当前项目建库阶段最关键的一步。

### 5.3 `similarity_search(...)`

用于直接按文本问题做相似度搜索。

它会在内部：

- 先把问题做 embedding
- 再去 Milvus 搜索
- 再把结果转回 LangChain `Document`

### 5.4 `as_retriever(...)`

这是本项目问答阶段最关键的接口：

```python
self.retriever = self.vector_store.as_retriever(
    search_kwargs={"k": self.settings.k}
)
```

它会把 vector store 包装成一个标准 LangChain `Retriever`。

这样后面你就可以统一写：

```python
documents = self.retriever.invoke(question)
```

这一步非常重要，因为它把“向量数据库检索”转换成了“LangChain 检索组件”。

### 5.5 `Retriever.invoke(...)`

这表示：

- 输入：用户问题
- 输出：相关 `Document` 列表

也就是说，从这一步开始，上层代码不再关心 Milvus 的底层搜索返回结构，而只关心“我拿到了哪些文档片段”。

---

## 6. 本项目里你真正需要盯住的参数

### 6.1 `collection_name`

决定你操作的是哪张 collection。

### 6.2 `embedding_function`

决定文本如何变成向量。

### 6.3 `EMBEDDING_DIM`

决定你期望的向量维度。

必须和实际 embedding 输出一致。

### 6.4 `search_kwargs={"k": ...}`

决定每次检索取多少条结果。

### 6.5 `metric_type`

相似度度量方式。

本项目常用：

- `COSINE`

---

## 7. 当前项目里最容易踩的 Milvus 相关问题

### 7.1 向量维度不一致

如果 embedding 实际输出维度和 collection schema 不一致，就会出错，或者建出错误的 collection。

所以维度必须同时在三个地方对得上：

- 配置
- embedding 实际输出
- collection schema

### 7.2 collection 复用

如果你复用了旧 collection，但配置已经变了，就容易出现冲突。

因此测试不同维度或不同实验时，通常更安全的做法是：

- 使用新的 collection 名称

### 7.3 高层封装带来的黑盒感

`langchain_milvus` 让代码更短，但也意味着：

- 底层细节被包起来了
- 出错时不如原生写法直观

所以学习时要知道：

它简化的是接入方式，不是底层原理。

---

## 8. 最小心智模型

对本项目来说，记住下面这几句就够了：

```text
Milvus = 存 chunk 向量 + 找相似 chunk
langchain_milvus = 把 Milvus 包装成 LangChain VectorStore
Retriever = 从 VectorStore 中按问题取相关文档
RAG = 先检索，再生成
```

---

## 9. 阅读建议

读完这份文档后，建议直接看这两个文件：

1. `rag_app/milvus_store.py`
2. `rag_app/chatbot.py`

这样最容易把：

- Milvus 的角色
- `langchain_milvus` 的包装层
- Retriever 的实际使用方式

对应起来。
