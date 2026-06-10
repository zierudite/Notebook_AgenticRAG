import asyncio
from typing import List, Optional, Dict, Any
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from sentence_transformers import CrossEncoder
from loguru import logger

from rag.retrievers.base_retriever import BaseRetriever
from rag.core.md5_store import MD5Store  # 🌟 引入 MD5Store 类型


class HybridRetriever(BaseRetriever):
    """
    混合检索器：向量检索 + BM25 关键词检索 + Reranker 精排

    核心流水线：
    1. 双路并发召回 (Vector + SQLite FTS5 BM25)
    2. RRF (Reciprocal Rank Fusion) 倒数排名融合
    3. CrossEncoder Reranker 精排 (可选)
    """

    def __init__(
            self,
            vector_store: VectorStore,
            md5_store: MD5Store,  # 🌟 修复 2：注入 MD5Store
            reranker: Optional[CrossEncoder] = None,  # 🌟 修复 3：注入 Reranker
            weights: Dict[str, float] = None,
            name: str = "hybrid"
    ):
        self.vector_store = vector_store
        self.md5_store = md5_store  # 🌟 保存引用
        self.reranker = reranker
        self.weights = weights or {'vector': 0.7, 'bm25': 0.3}
        self.name = name

    async def retrieve(
            self,
            query: str,
            k: int = 5,
            filters: Optional[Dict[str, Any]] = None  # 🌟 修复 1：改为 filters
    ) -> List[Document]:
        """执行完整的混合检索流水线"""
        logger.debug(f"🔍 [{self.name}] 开始检索: query='{query[:50]}...', k={k}")

        # 策略 1: 如果没有配置 MD5Store (BM25)，直接走纯向量检索
        if not self.md5_store:
            logger.info(f"⚠️ [{self.name}] 未配置 MD5Store，降级为纯向量检索")
            docs = await self._vector_search(query, k, filters)
            return await self._apply_rerank(query, docs, k)

        # 策略 2: 并行执行向量检索和 BM25 检索 (多召回一些，给 Reranker 留候选池)
        candidate_k = k * 3 if self.reranker else k * 2

        vector_task = self._vector_search(query, candidate_k, filters)
        bm25_task = self._bm25_search(query, candidate_k, filters)

        vector_docs, bm25_docs = await asyncio.gather(
            vector_task,
            bm25_task,
            return_exceptions=True
        )

        # 优雅降级处理
        if isinstance(bm25_docs, Exception):
            logger.error(f"❌ [{self.name}] BM25 检索失败，降级为纯向量: {bm25_docs}")
            bm25_docs = []
        if isinstance(vector_docs, Exception):
            logger.error(f"❌ [{self.name}] 向量检索失败，降级为纯 BM25: {vector_docs}")
            vector_docs = []

        # 如果两路都失败了
        if not vector_docs and not bm25_docs:
            return []

        # 策略 3: RRF 融合
        merged_docs = self._reciprocal_rank_fusion(
            vector_docs,
            bm25_docs,
            alpha=self.weights.get('bm25', 0.3)
        )

        # 策略 4: Reranker 精排 (如果有)
        final_docs = await self._apply_rerank(query, merged_docs, k)

        logger.info(f"✅ [{self.name}] 检索完成: 最终返回 {len(final_docs)} 个文档")
        return final_docs

    async def _apply_rerank(self, query: str, documents: List[Document], top_k: int) -> List[Document]:
        """应用 Reranker 精排（如果配置了）"""
        if not self.reranker or not documents:
            # 如果没有 Reranker，直接去重并截断
            return self._deduplicate_documents(documents)[:top_k]

        return await self._rerank(query, documents, top_k)

    async def _vector_search(
            self,
            query: str,
            k: int,
            filters: Optional[Dict[str, Any]]  # 🌟 改为 filters
    ) -> List[Document]:
        """执行向量相似度检索"""
        try:
            search_kwargs = {"k": k}
            if filters:
                search_kwargs["filter"] = filters  # ChromaDB 内部依然使用 filter 关键字

            retriever = self.vector_store.as_retriever(
                search_type="similarity",
                search_kwargs=search_kwargs
            )
            return await asyncio.to_thread(retriever.invoke, query)
        except Exception as e:
            logger.error(f"❌ [{self.name}] 向量检索异常: {e}")
            raise

    async def _bm25_search(
            self,
            query: str,
            k: int,
            filters: Optional[Dict[str, Any]]  # 🌟 改为 filters
    ) -> List[Document]:
        """执行 SQLite FTS5 原生 BM25 检索"""
        try:
            if not self.md5_store:
                return []

            # 提取 user_id 用于底层 SQL 过滤
            user_id = filters.get('user_id') if filters else None

            # 调用 SQLite FTS5
            fts_results = await self.md5_store.bm25_search(
                query=query,
                user_id=user_id,
                k=k
            )

            if not fts_results:
                return []

            # 转换为 LangChain Document
            docs = []
            for row in fts_results:
                doc = Document(
                    page_content=row['content'],
                    metadata={
                        'chunk_id': row['chunk_id'],
                        'source': 'bm25_fts5',
                        'bm25_score': abs(row['score'])  # FTS5 返回负数，取绝对值
                    }
                )
                docs.append(doc)

            logger.debug(f"🔍 [BM25-FTS5] 召回 {len(docs)} 个文档 (user_id={user_id})")
            return docs

        except Exception as e:
            logger.exception(f"❌ [{self.name}] SQLite FTS5 BM25 检索异常")
            return []

    async def _rerank(
            self,
            query: str,
            documents: List[Document],
            top_k: int
    ) -> List[Document]:
        """
        🌟 核心：使用 HuggingFace CrossEncoder 进行真实重排序
        """
        try:
            # 1. 构造 Query-Doc 配对
            pairs = [(query, doc.page_content) for doc in documents]

            # 2. 异步调用同步模型（防止阻塞事件循环）
            scores = await asyncio.to_thread(self.reranker.predict, pairs)

            # 3. 注入分数并排序
            for doc, score in zip(documents, scores):
                doc.metadata['rerank_score'] = float(score)

            ranked_docs = sorted(
                documents,
                key=lambda x: x.metadata.get('rerank_score', 0.0),
                reverse=True
            )

            logger.debug(f"🔄 Rerank 完成: {len(documents)} -> {top_k}")
            return ranked_docs[:top_k]

        except Exception as e:
            logger.exception("❌ Reranker 推理失败，降级为原始排序")
            return self._deduplicate_documents(documents)[:top_k]

    def _reciprocal_rank_fusion(
            self,
            vector_docs: List[Document],
            bm25_docs: List[Document],
            alpha: float = 0.3,
            k_param: int = 60
    ) -> List[Document]:
        """倒数排名融合 (RRF)"""
        scores: Dict[str, float] = {}
        doc_map: Dict[str, Document] = {}

        # 1. 向量检索分数 (权重 1-alpha)
        for rank, doc in enumerate(vector_docs, 1):
            doc_id = self._get_doc_id(doc)
            score = (1 - alpha) / (k_param + rank)
            scores[doc_id] = scores.get(doc_id, 0) + score
            if doc_id not in doc_map:
                doc_map[doc_id] = doc

        # 2. BM25 检索分数 (权重 alpha)
        for rank, doc in enumerate(bm25_docs, 1):
            doc_id = self._get_doc_id(doc)
            score = alpha / (k_param + rank)
            scores[doc_id] = scores.get(doc_id, 0) + score
            if doc_id not in doc_map:
                doc_map[doc_id] = doc

        # 3. 按总分排序
        sorted_docs = sorted(
            doc_map.values(),
            key=lambda doc: scores.get(self._get_doc_id(doc), 0),
            reverse=True
        )

        # 4. 写入 RRF 分数
        for doc in sorted_docs:
            doc.metadata['rrf_score'] = scores.get(self._get_doc_id(doc), 0)

        return sorted_docs

    def _get_doc_id(self, doc: Document) -> str:
        """获取文档唯一标识 (确保返回字符串)"""
        chunk_id = doc.metadata.get('chunk_id')
        if chunk_id:
            return str(chunk_id)
        # Fallback: 使用内容哈希，并转为字符串
        return str(hash(doc.page_content))

    def _deduplicate_documents(self, documents: List[Document]) -> List[Document]:
        """基于 chunk_id 去重"""
        seen_ids = set()
        unique_docs = []
        for doc in documents:
            doc_id = self._get_doc_id(doc)
            if doc_id not in seen_ids:
                seen_ids.add(doc_id)
                unique_docs.append(doc)
        return unique_docs