from typing import Optional
from fastapi import Depends

# 导入核心组件和服务
from rag.core.vector_db import VectorDB
from rag.core.md5_store import MD5Store
from rag.core.task_queue import TaskQueue
from rag.service.document_service import DocumentService
from rag.service.rag_service import RAGService
from rag.document_handler.processor import DocumentHandler
from rag.retrievers.hybrid_retriever import HybridRetriever

# ================= 全局单例缓存 =================
# 这些变量在 main.py 的 lifespan 中通过 set_global_instances 初始化
_vector_db: Optional[VectorDB] = None
_md5_store: Optional[MD5Store] = None
_task_queue: Optional[TaskQueue] = None
_doc_handler: Optional[DocumentHandler] = None
_retriever: Optional[HybridRetriever] = None
_rag_service: Optional[RAGService] = None
_doc_service: Optional[DocumentService] = None


def set_global_instances(
        vector_db: VectorDB,
        md5_store: MD5Store,
        task_queue: TaskQueue,
        doc_handler: DocumentHandler,
        retriever: HybridRetriever,
        rag_service: RAGService,
        doc_service: DocumentService
) -> None:
    """
    在应用启动时设置全局实例

    在 main.py 的 lifespan 中调用，确保所有服务在接收请求前已初始化

    Args:
        vector_db: 向量数据库实例
        md5_store: 元数据存储实例
        task_queue: 任务队列实例
        doc_handler: 文档处理器实例
        retriever: 混合检索器实例
        rag_service: RAG 问答服务实例
        doc_service: 文档管理服务实例
    """
    global _vector_db, _md5_store, _task_queue
    global _doc_handler, _retriever, _rag_service, _doc_service

    _vector_db = vector_db
    _md5_store = md5_store
    _task_queue = task_queue
    _doc_handler = doc_handler
    _retriever = retriever
    _rag_service = rag_service
    _doc_service = doc_service


# ================= 依赖注入函数 =================

def get_vector_db() -> VectorDB:
    """
    获取向量数据库实例

    Returns:
        VectorDB: 向量数据库单例实例

    Raises:
        RuntimeError: 如果 VectorDB 未初始化
    """
    if _vector_db is None:
        raise RuntimeError("VectorDB 未初始化，请检查 main.py 的 lifespan 配置")
    return _vector_db


def get_md5_store() -> MD5Store:
    """
    获取元数据存储实例

    Returns:
        MD5Store: 元数据存储单例实例

    Raises:
        RuntimeError: 如果 MD5Store 未初始化
    """
    if _md5_store is None:
        raise RuntimeError("MD5Store 未初始化，请检查 main.py 的 lifespan 配置")
    return _md5_store


def get_task_queue() -> TaskQueue:
    """
    获取任务队列实例

    Returns:
        TaskQueue: 任务队列单例实例

    Raises:
        RuntimeError: 如果 TaskQueue 未初始化
    """
    if _task_queue is None:
        raise RuntimeError("TaskQueue 未初始化，请检查 main.py 的 lifespan 配置")
    return _task_queue


def get_document_handler() -> DocumentHandler:
    """
    获取文档处理器实例

    Returns:
        DocumentHandler: 文档处理器单例实例

    Raises:
        RuntimeError: 如果 DocumentHandler 未初始化
    """
    if _doc_handler is None:
        raise RuntimeError("DocumentHandler 未初始化，请检查 main.py 的 lifespan 配置")
    return _doc_handler


def get_retriever() -> HybridRetriever:
    """
    获取混合检索器实例

    Returns:
        HybridRetriever: 混合检索器单例实例

    Raises:
        RuntimeError: 如果 HybridRetriever 未初始化
    """
    if _retriever is None:
        raise RuntimeError("HybridRetriever 未初始化，请检查 main.py 的 lifespan 配置")
    return _retriever


def get_rag_service() -> RAGService:
    """
    获取 RAG 问答服务实例

    Returns:
        RAGService: RAG 问答服务单例实例

    Raises:
        RuntimeError: 如果 RAGService 未初始化
    """
    if _rag_service is None:
        raise RuntimeError("RAGService 未初始化，请检查 main.py 的 lifespan 配置")
    return _rag_service


def get_document_service() -> DocumentService:
    """
    获取文档管理服务实例

    Returns:
        DocumentService: 文档管理服务单例实例

    Raises:
        RuntimeError: 如果 DocumentService 未初始化
    """
    if _doc_service is None:
        raise RuntimeError("DocumentService 未初始化，请检查 main.py 的 lifespan 配置")
    return _doc_service