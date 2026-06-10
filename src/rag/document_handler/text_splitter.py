import asyncio
from typing import Optional, List
import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger


from rag.config import app_config


class AsyncTextSplitter:
    """
    异步文本分割器 + 语义优化

    核心功能：
    1. 递归字符分割（保持文档结构）
    2. 语义相似度合并（避免过度切分）
    3. 异步/同步双模式支持
    """

    def __init__(
            self,
            chunk_size: int = 300,
            chunk_overlap: int = 30,
            separators: Optional[List[str]] = None,
            embedding_model: Optional[Embeddings] = None,
            similarity_threshold: float = 0.8,
            max_chunk_size: int = 600,
            batch_size: int = 64
    ):
        """
        Args:
            chunk_size: 每个文本片段的最大长度（字符数）
            chunk_overlap: 片段之间的重叠长度
            separators: 分割符列表（按优先级排序）
            embedding_model: 嵌入模型（用于语义相似度计算）
            similarity_threshold: 语义相似度阈值（> 阈值则合并）
            max_chunk_size: 合并后的最大长度
            batch_size: 批量计算 embedding 的批次大小
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or app_config.chroma.separators
        self.embedding_model = embedding_model

        # 初始化递归字符分割器
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=self.separators
        )

        # 初始化语义优化器
        self.optimizer = DocumentOptimizer(
            embedding_model=embedding_model,
            similarity_threshold=similarity_threshold,
            max_chunk_size=max_chunk_size,
            batch_size=batch_size
        )

    def split_documents_sync(self, documents: List[Document]) -> List[Document]:
        """
        同步分割文档（包含语义优化）

        Args:
            documents: 原始文档列表

        Returns:
            分割并优化后的文档列表
        """
        if not documents:
            return []

        # 1. 基础切分
        split_docs = self.splitter.split_documents(documents)
        logger.debug(f"基础切分完成：{len(documents)} -> {len(split_docs)} 个片段")

        # 2. 语义优化（如果没有 embedding model，直接返回）
        if not self.embedding_model:
            logger.warning("未配置 embedding 模型，跳过语义优化")
            return split_docs

        # 3. 同步优化
        optimized_docs = self.optimizer.optimize_documents_sync(split_docs)
        logger.debug(f"语义优化完成：{len(split_docs)} -> {len(optimized_docs)} 个片段")

        return optimized_docs

    async def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        异步分割文档（对外暴露的主接口）

        Args:
            documents: 原始文档列表

        Returns:
            分割并优化后的文档列表
        """
        if not documents:
            return []

        # 1. 基础切分（在线程池中执行，避免阻塞事件循环）
        split_docs = await asyncio.to_thread(self.splitter.split_documents, documents)
        logger.debug(f"📄 基础切分完成：{len(documents)} -> {len(split_docs)} 个片段")

        # 2. 语义优化（如果没有 embedding model，直接返回）
        if not self.embedding_model:
            logger.warning("⚠️ 未配置 embedding 模型，跳过语义优化")
            return split_docs

        # 3. 判断模型类型，选择异步或同步优化
        try:
            # 检查是否是异步模型（如 OpenAI Embeddings）
            if hasattr(self.embedding_model, 'aembed_documents') and asyncio.iscoroutinefunction(
                    self.embedding_model.aembed_documents):
                logger.info(" 使用异步 embedding 模型优化...")
                optimized_docs = await self.optimizer.optimize_documents_async(split_docs)
            else:
                # 本地模型（如 HuggingFace），使用线程池
                logger.info("💻 使用同步 embedding 模型优化（线程池）...")
                optimized_docs = await asyncio.to_thread(
                    self.optimizer.optimize_documents_sync,
                    split_docs
                )

            logger.debug(f"✨ 语义优化完成：{len(split_docs)} -> {len(optimized_docs)} 个片段")
            return optimized_docs

        except Exception as e:
            logger.exception(f"❌ 语义优化失败，降级为原始切分结果")
            return split_docs


class DocumentOptimizer:
    """
    文档语义优化器

    核心逻辑：
    - 计算相邻片段的 embedding 相似度
    - 如果相似度高且合并后不超长，则合并
    - 批量计算 embedding 提升性能
    """

    def __init__(
            self,
            embedding_model: Optional[Embeddings],
            similarity_threshold: float = 0.8,
            max_chunk_size: int = 600,
            batch_size: int = 64
    ):
        self.embedding_model = embedding_model
        self.similarity_threshold = similarity_threshold
        self.max_chunk_size = max_chunk_size
        self.batch_size = batch_size

    def optimize_documents_sync(self, documents: List[Document]) -> List[Document]:
        """
        同步优化文档（批量计算 embedding）

        Args:
            documents: 切分后的文档列表

        Returns:
            语义优化后的文档列表
        """
        if not self.embedding_model or not documents:
            return documents

        try:
            # 1. 批量计算所有文档的 embedding
            all_embeddings = []
            for i in range(0, len(documents), self.batch_size):
                batch_docs = documents[i:i + self.batch_size]
                batch_texts = [doc.page_content for doc in batch_docs]

                # 批量获取 embedding
                batch_embeddings = self.embedding_model.embed_documents(batch_texts)
                all_embeddings.extend(batch_embeddings)

                logger.debug(
                    f"  计算 embedding 批次 {i // self.batch_size + 1}/{(len(documents) - 1) // self.batch_size + 1}")

            # 2. 语义合并
            optimized_docs = self._merge_similar_chunks(documents, all_embeddings)
            return optimized_docs

        except Exception as e:
            logger.exception(f"❌ 同步优化失败，返回原始文档")
            return documents

    async def optimize_documents_async(self, documents: List[Document]) -> List[Document]:
        """
        异步优化文档（适用于远程 API，如 OpenAI）

        Args:
            documents: 切分后的文档列表

        Returns:
            语义优化后的文档列表
        """
        if not self.embedding_model or not documents:
            return documents

        try:
            # 1. 批量异步计算所有文档的 embedding
            all_embeddings = []
            for i in range(0, len(documents), self.batch_size):
                batch_docs = documents[i:i + self.batch_size]
                batch_texts = [doc.page_content for doc in batch_docs]

                # ✅ 修复：添加 await
                batch_embeddings = await self.embedding_model.aembed_documents(batch_texts)
                all_embeddings.extend(batch_embeddings)

                logger.debug(
                    f"  异步计算 embedding 批次 {i // self.batch_size + 1}/{(len(documents) - 1) // self.batch_size + 1}")

            # 2. 语义合并
            optimized_docs = self._merge_similar_chunks(documents, all_embeddings)
            return optimized_docs

        except Exception as e:
            logger.exception(f"❌ 异步优化失败，返回原始文档")
            return documents

    def _merge_similar_chunks(
            self,
            documents: List[Document],
            all_embeddings: List[List[float]]
    ) -> List[Document]:
        """
        语义合并逻辑

        算法：
        1. 从第一个文档开始
        2. 计算与下一个文档的相似度
        3. 如果相似度 > 阈值 且 合并后不超长 → 合并
        4. 否则 → 将当前文档加入结果，开始新的合并组
        """
        if len(documents) <= 1:
            return documents

        optimized_docs = []
        current_doc = documents[0]
        current_emb = all_embeddings[0]

        for i in range(1, len(documents)):
            next_doc = documents[i]
            next_emb = all_embeddings[i]

            # 计算相似度
            similarity = self._cosine_similarity(current_emb, next_emb)

            # 计算合并后的长度
            merged_length = len(current_doc.page_content) + len(next_doc.page_content)

            # 判断是否合并
            if (similarity > self.similarity_threshold and
                    merged_length <= self.max_chunk_size):
                # 合并文档
                current_doc = Document(
                    page_content=current_doc.page_content + " " + next_doc.page_content,
                    metadata=self._merge_metadata(current_doc.metadata, next_doc.metadata)
                )
                # 更新 embedding（取平均）
                current_emb = [(a + b) / 2 for a, b in zip(current_emb, next_emb)]
            else:
                # 不合并，将当前文档加入结果
                optimized_docs.append(current_doc)
                current_doc = next_doc
                current_emb = next_emb

        # 添加最后一个文档
        optimized_docs.append(current_doc)

        logger.debug(f"🔀 语义合并：{len(documents)} -> {len(optimized_docs)} 个片段")
        return optimized_docs

    def _merge_metadata(self, meta1: dict, meta2: dict) -> dict:
        """
        合并元数据

        策略：
        - 保留第一个文档的元数据（如 filename, user_id）
        - 合并特殊字段（如 page_numbers, chunk_indices）
        """
        merged = meta1.copy()

        # 如果有 page_number，记录范围
        if 'page_number' in meta1 and 'page_number' in meta2:
            p1 = meta1['page_number']
            p2 = meta2['page_number']
            if p1 != p2:
                merged['page_range'] = [min(p1, p2), max(p1, p2)]

        # 如果有 chunk_index，记录范围
        if 'chunk_index' in meta1 and 'chunk_index' in meta2:
            c1 = meta1['chunk_index']
            c2 = meta2['chunk_index']
            if c1 != c2:
                merged['chunk_range'] = [min(c1, c2), max(c1, c2)]

        return merged

    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """
        计算余弦相似度

        公式：cos(θ) = (A·B) / (||A|| * ||B||)
        """
        try:
            v1 = np.array(vec1, dtype=np.float32)
            v2 = np.array(vec2, dtype=np.float32)

            # 计算点积
            dot_product = np.dot(v1, v2)

            # 计算模长
            norm1 = np.linalg.norm(v1)
            norm2 = np.linalg.norm(v2)

            # 防止除零
            if norm1 == 0 or norm2 == 0:
                return 0.0

            # 计算相似度
            similarity = dot_product / (norm1 * norm2)

            # 确保结果在 [-1, 1] 之间（处理浮点误差）
            return float(np.clip(similarity, -1.0, 1.0))

        except Exception as e:
            logger.warning(f"⚠️ 计算余弦相似度失败：{e}")
            return 0.0