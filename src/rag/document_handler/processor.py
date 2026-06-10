import asyncio
import os
from typing import List, Optional
from langchain_core.documents import Document
from loguru import logger

from src.rag.document_handler.text_splitter import AsyncTextSplitter


# 假设你在其他地方定义了 Pydantic 模型，如果没有可以先注释掉
# from rag.api.schemas import StandardDocumentMetadata 


class DocumentHandler:
    """
    文档处理器 (单一职责：只负责把文件变成干净的 Chunks)
    不负责入库，不负责进度回调，不负责 MD5 校验。
    """

    def __init__(
            self,
            embedding_model=None,
            chunk_size: int = 300,
            chunk_overlap: int = 30
    ):
        """
        Args:
            embedding_model: 嵌入模型（传给 TextSplitter 用于语义合并）
            chunk_size: 切分块大小
            chunk_overlap: 重叠大小
        """
        # ✅ 修复拼写错误：chunk_size
        self.splitter = AsyncTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embedding_model=embedding_model
        )

    async def process_file_to_chunks(self, file_path: str, md5: str, user_id: str) -> List[Document]:
        """
        🌟 核心对外入口：将文件直接转换为干净、标准化的 Chunk 列表
        """
        # 1. 加载并标准化基础 Metadata
        raw_docs = await self._load_and_normalize(file_path, md5, user_id)
        if not raw_docs:
            logger.warning(f"⚠️ 文件加载为空或格式不支持: {file_path}")
            return []

        # 2. 切分与语义优化
        chunks = await self.splitter.split_documents(raw_docs)
        if not chunks:
            logger.warning(f"⚠️ 文件切分后为空: {file_path}")
            return []

        # 3. 补充 Chunk 专属字段 (切分后数量变了，重新分配 index)
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
            # 生成全局唯一的 chunk_id (方便后续在 ChromaDB 中精准定位)
            chunk.metadata["chunk_id"] = f"{md5}_chunk_{i}"

        logger.info(f"✂️ 文件处理完成: {os.path.basename(file_path)} -> {len(chunks)} 个 Chunks")
        return chunks

    async def _load_and_normalize(self, file_path: str, md5: str, user_id: str) -> List[Document]:
        """内部方法：根据后缀加载，并强制标准化 Metadata"""
        ext = os.path.splitext(file_path)[1].lower()

        # 1. 调用对应的 Loader (注意：必须用 to_thread 包装同步的 LangChain Loader)
        raw_documents = []
        try:
            if ext == '.txt':
                raw_documents = await self._load_txt(file_path)
            elif ext == '.pdf':
                raw_documents = await self._load_pdf(file_path)
            elif ext == '.md':
                raw_documents = await self._load_markdown(file_path)
            elif ext == '.docx':
                raw_documents = await self._load_docx(file_path)
            elif ext == '.pptx':
                raw_documents = await self._load_pptx(file_path)
            else:
                logger.warning(f"不支持的文件格式: {ext}")
                return []
        except Exception as e:
            logger.exception(f"❌ 加载文件失败: {file_path}")
            return []

        if not raw_documents:
            return []

        # 2. 强制标准化 Metadata
        normalized_docs = [
            self._normalize_metadata(doc, file_path, md5, user_id)
            for doc in raw_documents
        ]

        return normalized_docs

    # ================= 具体的 Loader 封装 =================
    # 💡 建议：如果 Loader 逻辑很复杂，可以把这些方法抽离到单独的 loaders.py 文件中

    async def _load_txt(self, file_path: str) -> List[Document]:
        from langchain_community.document_loaders import TextLoader
        loader = TextLoader(file_path, encoding='utf-8')
        # ✅ 关键：LangChain 的 Loader 是同步的，必须用 to_thread 扔进线程池！
        return await asyncio.to_thread(loader.load)

    async def _load_pdf(self, file_path: str) -> List[Document]:
        from langchain_community.document_loaders import PyPDFLoader
        loader = PyPDFLoader(file_path)
        return await asyncio.to_thread(loader.load)

    async def _load_markdown(self, file_path: str) -> List[Document]:
        from langchain_community.document_loaders import UnstructuredMarkdownLoader
        loader = UnstructuredMarkdownLoader(file_path)
        return await asyncio.to_thread(loader.load)

    async def _load_docx(self, file_path: str) -> List[Document]:
        from langchain_community.document_loaders import Docx2txtLoader
        loader = Docx2txtLoader(file_path)
        return await asyncio.to_thread(loader.load)

    async def _load_pptx(self, file_path: str) -> List[Document]:
        from langchain_community.document_loaders import UnstructuredPowerPointLoader
        loader = UnstructuredPowerPointLoader(file_path)
        return await asyncio.to_thread(loader.load)

    # ================= 元数据标准化 =================

    def _normalize_metadata(self, doc: Document, file_path: str, md5: str, user_id: str) -> Document:
        """
        强制清洗并标准化 Document 的 metadata
        """
        file_name = os.path.basename(file_path)
        file_type = file_path.split('.')[-1].lower() if '.' in file_path else "unknown"
        original_meta = doc.metadata or {}

        # 构造干净的字典
        clean_meta = {
            "source": file_path,
            "file_name": file_name,
            "file_type": file_type,
            "user_id": user_id or "anonymous",
            "file_md5": md5 or "unknown",
            # 兼容不同 Loader 返回的页码字段名
            "page_number": original_meta.get("page") or original_meta.get("page_num") or original_meta.get(
                "page_number") or 0,
            "has_image": bool(original_meta.get("image_path") or original_meta.get("has_image")),
        }

        # 💡 如果你定义了 Pydantic 模型 StandardDocumentMetadata，可以在这里验证：
        # validated_meta = StandardDocumentMetadata(**clean_meta)
        # doc.metadata = validated_meta.model_dump()

        # 如果没有 Pydantic，直接赋值干净的字典
        doc.metadata = clean_meta

        return doc