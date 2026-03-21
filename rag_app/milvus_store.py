"""Helpers to connect to Milvus/Zilliz."""
from __future__ import annotations

from langchain_milvus import Milvus
from pymilvus import connections, utility

from .config import RagSettings

# -----------------------------------------
# 索引/检索参数教学说明
# -----------------------------------------
# - metric_type: 与 embedding 模型保持一致；text-embedding-v4 输出单位向量,
#   因此使用 COSINE 相似度最直观。
# - index_type: IVF_FLAT 适合演示倒排文件 + 精确距离的混合机制，便于讲解
#   "nlist"、"nprobe" 如何影响召回。
# - nlist: 倒排桶数量；增大后召回更快但需要更多内存。
DEFAULT_INDEX_PARAMS = {
    "metric_type": "COSINE",
    "index_type": "AUTOINDEX",
    "params": {"nlist": 128},
}

# - nprobe: 查询时要扫描的桶数量；越大越准（召回率高），越小越快。
DEFAULT_SEARCH_PARAMS = {
    "metric_type": "COSINE",
    "params": {"nprobe": 16},
}


def get_vector_store(embedding, settings: RagSettings) -> Milvus:
    """Instantiate or connect to the Milvus collection.

    关键点：
    1. connection_args 来自 config.MilvusSettings，可自动区分 Zilliz URI / 自建集群。
    2. collection_name = MILVUS_COLLECTION；若集合不存在，LangChain 会以第一次
       插入的向量维度自动创建 Schema（无需手写 dim）。
    3. text_field 固定为 "text"，对应 LangChain Document 的 page_content。
    4. enable_dynamic_field=True 允许同期保存 metadata（source、page 等）。
    5. drop_old=False 避免重复运行 ingest 时覆盖旧的集合，便于课堂保留历史数据。
    """
    
    # 显式创建连接
    alias = "default"
    connections.connect(
        alias=alias,
        uri=settings.milvus.uri,  # 从配置读取
        token=settings.milvus.token,  # 从配置读取
        secure=True,  # Zilliz 必加
        timeout=30
    )
    
    print(f"已连接到 Milvus: {settings.milvus.uri}")

    store = Milvus(
        embedding_function=embedding,
        collection_name=settings.milvus.collection,
        connection_args={"alias": alias},  # 只传别名！
        text_field="text",
        index_params=DEFAULT_INDEX_PARAMS,
        search_params=DEFAULT_SEARCH_PARAMS,
        auto_id=True,
        enable_dynamic_field=True,
        drop_old=False,
    )

    print("向量存储创建成功")
    return store


def ensure_collection_schema(store: Milvus) -> None:
    """Optional helper to验证集合是否可用。

    在教学中可以调用一次 `ensure_collection_schema(get_vector_store(...))`：
    - 如果集合不存在，会在第一次 similarity_search 时创建。
    - 如果凭证错误/网络不通，会立即暴露异常，方便调试。
    """

    try:
        _ = store.similarity_search("schema health check", k=1)
        print("集合健康检查通过")
    except Exception as e:
        print(f"集合健康检查失败: {str(e)}")
        raise
