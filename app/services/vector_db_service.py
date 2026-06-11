"""
企业级向量数据库服务 (基于 Milvus 2.4+)。
核心特性：
1. 支持 Parent-Child 块的同库存储与关联。
2. 支持基于 Metadata (is_parent, parent_id, source) 的高效标量过滤。
3. 支持 Dense (语义) + Sparse (BM25关键词) 的混合检索 (Hybrid Search)。
"""

import logging
from typing import List, Dict, Any, Optional
from pymilvus import (
    connections,
    Collection,
    CollectionSchema,
    FieldSchema,
    DataType,
    Function,
    FunctionType,
    AnnSearchRequest,
    WeightedRanker,
    utility
)
from app.core.config import settings

logger = logging.getLogger(__name__)


class MilvusService:
    def __init__(
            self,
            host: str = "localhost",
            port: str = "19530",
            collection_name: str = "agentic_rag_knowledge",
            dense_dim: int = 1024,  # 与 BGE-M3 的 dense 维度挂钩
    ):
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self.dense_dim = dense_dim
        self.collection: Optional[Collection] = None

        self._connect()
        self._init_collection()

    def _connect(self):
        """连接到 Milvus 服务器"""
        try:
            connections.connect(alias="default", host=self.host, port=self.port)
            logger.info(f"Successfully connected to Milvus at {self.host}:{self.port}")
        except Exception as e:
            logger.error(f"Failed to connect to Milvus: {e}")
            raise

    def _init_collection(self):
        """初始化 Collection Schema 和索引 (幂等操作)"""
        if utility.has_collection(self.collection_name):
            self.collection = Collection(self.collection_name)
            self.collection.load()
            logger.info(f"Collection '{self.collection_name}' loaded.")
            return

        # 1. 定义字段 Schema
        fields = [
            FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, max_length=100, is_primary=True,
                        description="Unique Chunk ID"),
            FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535, description="Chunk text content"),
            FieldSchema(name="dense_vector", dtype=DataType.FLOAT_VECTOR, dim=self.dense_dim,
                        description="Dense embedding for semantic search"),
            FieldSchema(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR,
                        description="Sparse embedding for BM25 keyword search"),

            # Metadata 标量字段 (用于高效过滤)
            FieldSchema(name="is_parent", dtype=DataType.BOOL, description="Is this a parent chunk"),
            FieldSchema(name="parent_id", dtype=DataType.VARCHAR, max_length=100, description="Parent chunk ID"),
            FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=255, description="Source document name"),
            FieldSchema(name="headers", dtype=DataType.JSON,
                        description="Markdown header hierarchy (e.g., {'H1': '...', 'H2': '...'})"),
        ]

        schema = CollectionSchema(fields, description="Agentic RAG Parent-Child Collection")
        self.collection = Collection(self.collection_name, schema)
        logger.info(f"Collection '{self.collection_name}' created.")

        # 2. 创建索引 (Index)
        # Dense Vector 索引 (HNSW 适合高召回率要求)
        dense_index_params = {"index_type": "HNSW", "metric_type": "IP", "params": {"M": 16, "efConstruction": 256}}
        self.collection.create_index(field_name="dense_vector", index_params=dense_index_params)

        # Sparse Vector 索引 (用于 BM25)
        sparse_index_params = {"index_type": "SPARSE_INVERTED_INDEX", "metric_type": "IP"}
        self.collection.create_index(field_name="sparse_vector", index_params=sparse_index_params)

        # 标量字段自动创建索引 (Milvus 2.4+ 默认对 VARCHAR, BOOL, JSON 创建优化索引)

        # 3. 加载到内存
        self.collection.load()
        logger.info("Indexes created and collection loaded into memory.")

    def upsert_chunks(self, chunks: List[Dict[str, Any]]):
        """
        批量插入或更新父子块。
        注意：调用此方法前，chunks 必须已经通过 Embedding 模型生成了 dense_vector 和 sparse_vector。
        """
        if not chunks:
            return

        try:
            # 准备 Milvus 需要的数据格式 (List of Dicts)
            entities = []
            for chunk in chunks:
                entities.append({
                    "chunk_id": chunk["chunk_id"],
                    "content": chunk["content"],
                    "dense_vector": chunk["dense_vector"],
                    "sparse_vector": chunk["sparse_vector"],  # 必须是 scipy.sparse 或 dict 格式的稀疏向量
                    "is_parent": chunk["metadata"]["is_parent"],
                    "parent_id": chunk["metadata"]["parent_id"],
                    "source": chunk["metadata"]["source"],
                    "headers": chunk["metadata"]["headers"],
                })

            # 执行 Upsert (如果 chunk_id 存在则更新，否则插入)
            self.collection.upsert(entities)
            self.collection.flush()  # 确保数据持久化
            logger.info(f"Successfully upserted {len(entities)} chunks into Milvus.")

        except Exception as e:
            logger.error(f"Failed to upsert chunks: {e}", exc_info=True)
            raise

    def hybrid_search_children(
            self,
            query: str,
            dense_query_vector: List[float],
            sparse_query_vector: Dict[int, float],  # 稀疏向量格式
            top_k: int = 5,
            source_filter: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        核心检索逻辑：针对 Child Chunks 进行 Dense + Sparse (BM25) 混合检索。
        """
        try:
            # 1. 构建标量过滤表达式 (只检索子块，且可选限定特定文档)
            expr = "is_parent == false"
            if source_filter:
                expr += f' and source == "{source_filter}"'

            # 2. 构建 Dense (语义) 检索请求
            dense_search_param = {"metric_type": "IP", "params": {"ef": 64}}
            req1 = AnnSearchRequest(
                data=[dense_query_vector],
                anns_field="dense_vector",
                param=dense_search_param,
                limit=top_k * 2,  # 先召回多一些，交给 Ranker 重新排序
                expr=expr
            )

            # 3. 构建 Sparse (BM25关键词) 检索请求
            sparse_search_param = {"metric_type": "IP"}
            req2 = AnnSearchRequest(
                data=[sparse_query_vector],
                anns_field="sparse_vector",
                param=sparse_search_param,
                limit=top_k * 2,
                expr=expr
            )

            # 4. 执行混合检索 (Hybrid Search)
            # WeightedRanker(0.7, 0.3) 表示语义占 70% 权重，关键词 BM25 占 30% 权重 (可根据业务调整)
            results = self.collection.hybrid_search(
                reqs=[req1, req2],
                rerank=WeightedRanker(0.7, 0.3),
                limit=top_k,
                output_fields=["chunk_id", "content", "parent_id", "source", "headers"]
            )

            # 5. 解析结果
            # results 是一个列表，因为只传了一个 query，所以取 results[0]
            child_hits = []
            for hit in results[0]:
                child_hits.append({
                    "chunk_id": hit.entity.get("chunk_id"),
                    "content": hit.entity.get("content"),
                    "parent_id": hit.entity.get("parent_id"),
                    "source": hit.entity.get("source"),
                    "headers": hit.entity.get("headers"),
                    "score": hit.score
                })

            logger.info(f"Hybrid search found {len(child_hits)} relevant child chunks.")
            return child_hits

        except Exception as e:
            logger.error(f"Hybrid search failed: {e}", exc_info=True)
            return []

    def get_parent_chunks_by_ids(self, parent_ids: List[str]) -> List[Dict[str, Any]]:
        """
        根据子块检索出的 parent_id 列表，批量捞取完整的 Parent 上下文。
        """
        if not parent_ids:
            return []

        # 去重
        unique_parent_ids = list(set(parent_ids))

        # 构建 Milvus 查询表达式: parent_id in ["id1", "id2"]
        # 注意：Milvus 的 in 语法需要使用单引号包裹字符串
        formatted_ids = ", ".join([f"'{pid}'" for pid in unique_parent_ids])
        expr = f"chunk_id in [{formatted_ids}]"

        try:
            results = self.collection.query(
                expr=expr,
                output_fields=["chunk_id", "content", "source", "headers"],
                limit=len(unique_parent_ids)
            )
            logger.info(f"Retrieved {len(results)} parent chunks for context.")
            return results
        except Exception as e:
            logger.error(f"Failed to retrieve parent chunks: {e}", exc_info=True)
            return []

# ==========================================
# 全局单例实例
# ==========================================

vector_db_service = MilvusService(
    host=settings.MILVUS_HOST,
    port=settings.MILVUS_PORT,
    collection_name=settings.MILVUS_COLLECTION_NAME,
    dense_dim=settings.MILVUS_DENSE_DIM,
)
