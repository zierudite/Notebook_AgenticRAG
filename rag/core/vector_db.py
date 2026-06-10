import os
import shutil
import asyncio
import threading
from typing import Optional, List, Dict, Any

from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from loguru import logger


class VectorDB:
    """
    向量数据库客户端管理 (单例模式)
    负责 ChromaDB 的连接管理、缓存清理和基础增删改查
    """

    _instance = None
    _lock = threading.Lock()

    def __init__(self, collection_name: str, embedding_function: Embeddings, persist_dir: str):
        self.collection_name = collection_name
        self.embedding_function = embedding_function
        self.persist_dir = persist_dir
        self._store: Optional[Chroma] = None

        self._init_client()

    @classmethod
    def get_instance(cls, persist_dir: str, collection_name: str, embedding_function: Embeddings) -> "VectorDB":
        """
        线程安全的单例获取 (双重检查锁定)
        """
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls(
                        collection_name=collection_name,
                        embedding_function=embedding_function,
                        persist_dir=persist_dir,
                    )
        return cls._instance

    def _clear_chroma_cache(self):
        """清除 ChromaDB 0.5.x+ 内部单例缓存，避免 KeyError"""
        try:
            from chromadb.api.shared_system_client import SharedSystemClient
            SharedSystemClient.clear_system_cache()
        except ImportError:
            pass  # 兼容旧版本 ChromaDB
        except Exception:
            pass

    def _init_client(self):
        """初始化 Chroma 客户端（带自我修复机制）"""
        self._clear_chroma_cache()
        try:
            self._store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embedding_function,
                persist_directory=self.persist_dir,
            )
            logger.info(f"✅ ChromaDB 初始化成功: {self.persist_dir}")
        except Exception as e:
            # 记录完整堆栈
            logger.exception(f"❌ ChromaDB 初始化失败，尝试重置目录并重试...")

            # 物理删除损坏的数据库目录
            if os.path.exists(self.persist_dir):
                try:
                    shutil.rmtree(self.persist_dir)
                    logger.info(f"🗑️ 已清理损坏的 ChromaDB 目录: {self.persist_dir}")
                except Exception as clean_err:
                    logger.error(f"清理目录失败: {clean_err}")

            self._clear_chroma_cache()

            # 重试一次
            try:
                self._store = Chroma(
                    collection_name=self.collection_name,
                    embedding_function=self.embedding_function,
                    persist_directory=self.persist_dir,
                )
                logger.info(f"🔄 ChromaDB 重建并重试初始化成功！")
            except Exception as retry_err:
                logger.exception(f"💥 ChromaDB 重试初始化依然失败，系统可能无法启动！")
                raise retry_err  # 如果重试依然失败，直接抛出异常，阻止 FastAPI 带病启动

    @property
    def store(self) -> Chroma:
        """防御性属性包装器，确保实例已初始化"""
        if self._store is None:
            raise RuntimeError("VectorDB 尚未初始化，请检查 Chroma 连接")
        return self._store

    # ================= 异步基础 CRUD =================

    async def add_documents(self, documents: List[Document]):
        """异步批量添加文档"""
        if not documents:
            return
        await asyncio.to_thread(self.store.add_documents, documents)

    async def delete_by_user(self, user_id: str):
        """按用户删除所有向量"""
        await asyncio.to_thread(self.store.delete, where={"user_id": user_id})

    async def delete_by_md5(self, user_id: str, md5: str):
        """按用户 ID 和 MD5 删除特定文档的向量"""
        # 使用 $and 确保多条件过滤的严谨性
        where_clause = {"$and": [{"user_id": user_id}, {"file_md5": md5}]}
        await asyncio.to_thread(self.store.delete, where=where_clause)

    async def get_documents(self, where: Optional[Dict[str, Any]] = None, include: Optional[List[str]] = None) -> dict:
        """异步获取文档元数据（用于精准查询）"""
        return await asyncio.to_thread(
            self.store.get,
            where=where,
            include=include or ['metadatas', 'documents']
        )

    def as_retriever(self, search_type: str = "similarity", search_kwargs: Optional[Dict[str, Any]] = None):
        """获取 LangChain Retriever (供 HybridRetriever 使用)"""
        return self.store.as_retriever(
            search_type=search_type,
            search_kwargs=search_kwargs or {}
        )