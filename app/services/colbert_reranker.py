"""
基于 BGE-M3 ColBERT 向量的精细化重排序服务
使用 Late Interaction 机制计算 Query 与 Document 的最大相似度
"""

import logging
import torch
import numpy as np
from typing import List, Tuple, Dict
from langchain_core.documents import Document
from app.core.config import Settings
from app.services.embedding_service import embedding_service

logger = logging.getLogger(__name__)


class ColBERTReranker:
    """
    ColBERT 重排序器
    原理：对 Query 和 Document 的每个 token 向量计算相似度，取最大值后求和
    公式：Score(Q, D) = Σ_{q∈Q} max_{d∈D} (q · d^T)
    """

    def __init__(self, top_k: int = 10):
        self.top_k = top_k
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"ColBERT Reranker initialized on {self.device}")

    def _colbert_score(self, q_vectors: List[List[float]], d_vectors: List[List[float]]) -> float:
        """
        计算单个 Query-Document 对的 ColBERT 分数
        使用 MaxSim 操作（Late Interaction）

        Args:
            q_vectors: Query 的 ColBERT 向量，形状 (seq_len_q, 128)
            d_vectors: Document 的 ColBERT 向量，形状 (seq_len_d, 128)

        Returns:
            相似度分数（越高越相关）
        """
        if not q_vectors or not d_vectors:
            return 0.0

        # 转换为 Tensor
        q_tensor = torch.tensor(q_vectors, dtype=torch.float32, device=self.device)  # (Q, 128)
        d_tensor = torch.tensor(d_vectors, dtype=torch.float32, device=self.device)  # (D, 128)

        # 归一化（可选，提升稳定性）
        q_tensor = torch.nn.functional.normalize(q_tensor, p=2, dim=1)
        d_tensor = torch.nn.functional.normalize(d_tensor, p=2, dim=1)

        # 计算相似度矩阵 (Q, D)
        # sim_matrix[i, j] = q_i · d_j
        sim_matrix = torch.matmul(q_tensor, d_tensor.transpose(0, 1))

        # MaxSim: 对每个 Query token，取与所有 Doc token 的最大相似度
        # max_scores 形状: (Q,)
        max_scores, _ = torch.max(sim_matrix, dim=1)

        # 求和得到最终分数
        score = torch.sum(max_scores).item()

        return score

    def rerank(
            self,
            query: str,
            documents: List[Document],
            top_k: int = None
    ) -> List[Tuple[Document, float]]:
        """
        使用 ColBERT 对检索结果进行精排

        Args:
            query: 用户查询
            documents: 待精排的文档列表（来自 Phase 1 召回）
            top_k: 返回 Top-K 结果

        Returns:
            List[Tuple[Document, score]] 按分数降序排列
        """
        if not documents:
            return []

        top_k = top_k or self.top_k
        logger.info(f"ColBERT reranking {len(documents)} documents...")

        # 1. 编码 Query 的 ColBERT 向量
        q_colbert_vecs = embedding_service.embed_for_colbert_rerank([query])[0]

        # 2. 编码所有 Document 的 ColBERT 向量
        doc_texts = [doc.page_content for doc in documents]
        d_colbert_vecs_list = embedding_service.embed_for_colbert_rerank(doc_texts)

        # 3. 计算每个 Document 的 ColBERT 分数
        scored_docs = []
        for i, (doc, d_vecs) in enumerate(zip(documents, d_colbert_vecs_list)):
            score = self._colbert_score(q_colbert_vecs, d_vecs)
            scored_docs.append((doc, score))

        # 4. 按分数降序排序
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        # 5. 返回 Top-K
        top_results = scored_docs[:top_k]

        logger.info(
            f"✅ ColBERT reranking completed. Top score: {top_results[0][1]:.4f}" if top_results else "No results")
        return top_results


# 全局实例
colbert_reranker = ColBERTReranker(top_k=10)