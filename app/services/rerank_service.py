"""
Reranker 服务：对检索结果进行精排，提升 Top-K 相关性。
支持：
1. BGE-Reranker (开源本地部署)
"""

import logging
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from app.core.config import settings
from pydantic import BaseModel
from FlagEmbedding import FlagReranker

logger = logging.getLogger(__name__)


class RerankResult(BaseModel):
    """精排结果项"""
    document: Document
    score: float
    rank: int


class RerankService:
    """
    Reranker 精排服务类。
    支持多种后端，使用本地 BGE-Reranker
    """

    def __init__(self):
        self.model = None
        self._initialize_model()

    def _initialize_model(self):
        """根据配置初始化 Reranker 模型"""
        try:
            self.model = FlagReranker(
                settings.RERANK_MODEL_NAME or "BAAI/bge-reranker-v2-m3",
                use_fp16=True
            )
            logger.info(f"✅ BGE-Reranker loaded: {settings.RERANK_MODEL_NAME or 'BAAI/bge-reranker-v2-m3'}")

        except Exception as e:
            logger.error(f"Failed to initialize reranker: {e}. Reranking will be disabled.")
            self.model = None

    def rerank(
            self,
            query: str,
            documents: List[Document],
            top_k: int = 5
    ) -> List[RerankResult]:
        """
        对检索结果进行精排。

        Args:
            query: 用户查询
            documents: 待精排的文档列表
            top_k: 返回 Top-K 结果

        Returns:
            精排后的文档列表 (带分数和排名)
        """
        if not documents:
            return []

        if not self.model:
            logger.warning("Reranker not initialized. Returning original documents.")
            return [
                RerankResult(document=doc, score=0.0, rank=i)
                for i, doc in enumerate(documents[:top_k])
            ]

        try:
            return self._rerank_bge(query, documents, top_k)

        except Exception as e:
            logger.error(f"Reranking failed: {e}. Returning original documents.")
            return [RerankResult(document=doc, score=0.0, rank=i) for i, doc in enumerate(documents[:top_k])]

    def _rerank_bge(self, query: str, documents: List[Document], top_k: int) -> List[RerankResult]:
        """使用 BGE-Reranker 模型精排"""
        texts = [doc.page_content for doc in documents]

        # BGE-Reranker 返回 scores 列表
        scores = self.model.compute_score([[query, text] for text in texts], normalize=True)

        # 如果是单个分数，转换为列表
        if isinstance(scores, float):
            scores = [scores] * len(texts)

        # 组合 (document, score) 并排序
        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        # 返回 Top-K
        return [
            RerankResult(document=doc, score=float(score), rank=i)
            for i, (doc, score) in enumerate(scored_docs[:top_k])
        ]


# ==========================================
# 全局单例实例
# ==========================================
rerank_service = RerankService()
