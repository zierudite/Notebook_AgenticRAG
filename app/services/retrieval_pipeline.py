"""
三段式检索 Pipeline：
Phase 1: Dense + Sparse 混合召回
Phase 2: ColBERT 精细化重排序
Phase 3: 返回最终结果给 LLM
"""

import logging
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from app.services.embedding_service import embedding_service
from app.services.vector_db_service import vector_db_service
from app.services.colbert_reranker import colbert_reranker
from app.services.rerank_service import rerank_service
from app.core.config import settings

logger = logging.getLogger(__name__)


class RetrievalPipeline:
    """
    三段式检索 Pipeline
    支持灵活配置：可跳过 ColBERT 阶段，使用传统 Reranker
    """

    def __init__(
            self,
            phase1_top_k: int = 100,  # Phase 1 召回数量
            phase2_top_k: int = 10,  # Phase 2 精排后数量
            use_colbert: bool = True,  # 是否使用 ColBERT 精排
            use_reranker: bool = False  # 是否使用传统 Reranker（如 BGE-Reranker）
    ):
        self.phase1_top_k = phase1_top_k
        self.phase2_top_k = phase2_top_k
        self.use_colbert = use_colbert
        self.use_reranker = use_reranker

        logger.info(
            f"RetrievalPipeline initialized | Phase1 Top-K: {phase1_top_k} | Phase2 Top-K: {phase2_top_k} | ColBERT: {use_colbert} | Reranker: {use_reranker}")

    def retrieve(self, query: str, filters: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """
        完整检索流程

        Args:
            query: 用户查询
            filters: Milvus 过滤条件（如 {"source": "doc.pdf"}）

        Returns:
            List[Dict] 包含文档内容、分数、元数据等
        """
        logger.info(f" Starting retrieval pipeline for query: {query[:50]}...")

        # ========== Phase 1: 混合召回 ==========
        phase1_results = self._phase1_hybrid_retrieval(query, filters)
        logger.info(f"Phase 1 (Hybrid Retrieval): Retrieved {len(phase1_results)} documents")

        if not phase1_results:
            logger.warning("No documents retrieved in Phase 1.")
            return []

        # ========== Phase 2: 精排 ==========
        if self.use_colbert:
            phase2_results = self._phase2_colbert_rerank(query, phase1_results)
            logger.info(f"Phase 2 (ColBERT Rerank): Reranked to {len(phase2_results)} documents")
        elif self.use_reranker:
            phase2_results = self._phase2_traditional_rerank(query, phase1_results)
            logger.info(f"Phase 2 (Traditional Rerank): Reranked to {len(phase2_results)} documents")
        else:
            # 直接返回 Phase 1 结果
            phase2_results = phase1_results[:self.phase2_top_k]
            logger.info(f"Phase 2 (Skipped): Returning top {len(phase2_results)} from Phase 1")

        # ========== Phase 3: 格式化输出 ==========
        final_results = self._phase3_format_output(phase2_results)
        logger.info(f"✅ Retrieval pipeline completed. Returning {len(final_results)} documents.")

        return final_results

    def _phase1_hybrid_retrieval(self, query: str, filters: Optional[Dict]) -> List[Document]:
        """
        Phase 1: Dense + Sparse 混合检索召回

        Args：
            query: 用户问题
            filters: 筛选条件
        """
        # 1. 编码 Query 的 Dense + Sparse 向量
        dense_vec, sparse_vec = embedding_service.embed_query(query)

        # 2. Milvus Hybrid Search
        source_filter = filters.get("source") if filters else None
        child_hits = vector_db_service.hybrid_search_children(
            query=query,
            dense_query_vector=dense_vec,
            sparse_query_vector=sparse_vec,
            top_k=self.phase1_top_k,
            source_filter=source_filter
        )

        # 3. 提取 Parent Chunks
        parent_ids = list(set([hit["parent_id"] for hit in child_hits if hit.get("parent_id")]))
        parent_docs = vector_db_service.get_parent_chunks_by_ids(parent_ids)

        # 4. 转换为 LangChain Document
        documents = [
            Document(
                page_content=doc["content"],
                metadata={
                    "chunk_id": doc["chunk_id"],
                    "source": doc["source"],
                    "headers": doc.get("headers", {}),
                    "phase1_score": next((h["score"] for h in child_hits if h["parent_id"] == doc["chunk_id"]), 0.0)
                }
            )
            for doc in parent_docs
        ]

        return documents

    def _phase2_colbert_rerank(self, query: str, documents: List[Document]) -> List[Document]:
        """
        Phase 2: ColBERT 精细化重排序
        """
        # 使用 ColBERT 重排序
        ranked_results = colbert_reranker.rerank(query, documents, top_k=self.phase2_top_k)

        # 提取 Document 并附加 ColBERT 分数
        reranked_docs = []
        for doc, score in ranked_results:
            doc.metadata["colbert_score"] = score
            reranked_docs.append(doc)

        return reranked_docs

    def _phase2_traditional_rerank(self, query: str, documents: List[Document]) -> List[Document]:
        """
        Phase 2: 传统 Reranker（BGE-Reranker）
        """
        rerank_results = rerank_service.rerank(query, documents, top_k=self.phase2_top_k)

        reranked_docs = []
        for result in rerank_results:
            doc = result.document
            doc.metadata["reranker_score"] = result.score
            reranked_docs.append(doc)

        return reranked_docs

    def _phase3_format_output(self, documents: List[Document]) -> List[Dict[str, Any]]:
        """
        Phase 3: 格式化输出，适配 LangGraph 和 LLM
        """
        formatted_results = []

        for i, doc in enumerate(documents):
            formatted_results.append({
                "rank": i + 1,
                "content": doc.page_content,
                "metadata": doc.metadata,
                "source": doc.metadata.get("source", "Unknown"),
                "headers": doc.metadata.get("headers", {}),
                # 综合分数（可用于 LLM 的置信度判断）
                "combined_score": self._calculate_combined_score(doc.metadata)
            })

        return formatted_results

    def _calculate_combined_score(self, metadata: Dict) -> float:
        """
        计算综合分数（融合 Phase 1 和 Phase 2 的分数）
        """
        score = 0.0

        # Phase 1 分数（Hybrid Search）
        if "phase1_score" in metadata:
            score += metadata["phase1_score"] * 0.3

        # Phase 2 分数（ColBERT 或 Reranker）
        if "colbert_score" in metadata:
            # ColBERT 分数通常较大，需要归一化
            score += min(metadata["colbert_score"] / 10.0, 1.0) * 0.7
        elif "reranker_score" in metadata:
            score += metadata["reranker_score"] * 0.7

        return round(score, 4)


# 全局实例
# 配置：Phase 1 召回 100 条，Phase 2 ColBERT 精排到 10 条
retrieval_pipeline = RetrievalPipeline(
    phase1_top_k=settings.PHASE1_TOP_K,
    phase2_top_k=settings.PHASE2_TOP_K,
    use_colbert=settings.USE_COLBERT,
    use_reranker=settings.USE_RERANKER,
)