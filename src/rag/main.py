# rag/main.py
import asyncio
import sys
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
import uvicorn

# 1. 导入配置
from rag.config import app_config

# 2. 导入核心基础设施
from rag.core.vector_db import VectorDB
from rag.core.md5_store import MD5Store
from rag.core.task_queue import TaskQueue
from rag.core.models import model_manager  # 🌟 引入模型单例管理器

# 3. 导入业务组件
from rag.document_handler.processor import DocumentHandler
from rag.retrievers.hybrid_retriever import HybridRetriever

# ✅ 修复 1：正确导入两个不同的 Service
from rag.service.document_service import DocumentService
from rag.service.rag_service import RAGService

# 4. 导入 API 路由与依赖注入
from rag.api.dependencies import set_global_instances
from rag.api.router import router as api_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI 生命周期管理：启动时初始化所有资源，关闭时清理
    """
    # ================= 启动阶段 =================

    # 0. 动态配置 Loguru 日志级别 (从 .env 读取)
    logger.remove()  # 移除默认 handler
    logger.add(sys.stderr, level=app_config.log_level)

    logger.info("🚀 正在初始化 RAG 系统...")

    # 1. 🌟 核心：异步加载三大 AI 模型 (Embedding, Reranker, LLM)
    logger.info("⏳ 正在异步加载 AI 模型 (首次运行可能需要下载权重)...")
    await model_manager.init_all_models()
    logger.info("✅ AI 模型加载完成并缓存")

    # 2. 初始化基础设施
    vector_db = VectorDB.get_instance(
        persist_dir=app_config.chroma.persist_directory,
        collection_name=app_config.chroma.collection_name,
        embedding_function=model_manager.get_embedding()
    )

    md5_store = MD5Store(db_path=app_config.sqlite.db_path)
    await md5_store.init_db()  # 🌟 初始化 SQLite 表及 FTS5 虚拟表

    task_queue = TaskQueue.get_instance()

    # 3. 初始化文档处理器
    doc_handler = DocumentHandler(
        chunk_size=300,
        chunk_overlap=30,
        embedding_model=model_manager.get_embedding()
    )

    # 4. 🌟 初始化混合检索器 (包含向量 + FTS5 BM25 + Reranker)
    retriever = HybridRetriever(
        vector_store=vector_db.store,
        md5_store=md5_store,             # 🌟 注入 MD5Store，用于 FTS5 检索
        reranker=model_manager.get_reranker(),  # 🌟 注入 Reranker
        weights={'vector': 0.7, 'bm25': 0.3}
    )

    # ✅ 修复 2：正确实例化 RAGService (问答服务)
    rag_service = RAGService(
        retriever=retriever,             # 检索器（内部已包含 Reranker）
        llm=model_manager.get_llm(),     # 大语言模型
        md5_store=md5_store,             # 用于前置检查用户是否有文档
        top_k=5
    )

    # ✅ 正确实例化 DocumentService (文档管理服务)
    doc_service = DocumentService(
        vector_db=vector_db,
        md5_store=md5_store,
        document_handler=doc_handler,
        retriever=retriever              # 用于 search_knowledge 接口
    )

    # 5. 设置全局依赖 (供 API 层的 Depends() 使用)
    set_global_instances(
        vector_db=vector_db,
        md5_store=md5_store,
        task_queue=task_queue,
        doc_handler=doc_handler,
        retriever=retriever,
        rag_service=rag_service,         # 🌟 现在传入的是真正的 RAGService 实例
        doc_service=doc_service
    )

    logger.info("✅ RAG 系统所有组件初始化完成，准备接收请求！")
    logger.info(f"🌐 访问 Swagger 文档: http://{app_config.host}:{app_config.port}/docs")

    yield  # <--- 应用运行中...

    # ================= 关闭阶段 =================
    logger.info("🛑 正在关闭 RAG 系统，清理资源...")


# 创建 FastAPI 应用
app = FastAPI(
    title="RAG Knowledge Base API",
    description="基于 RAG 的个人知识库问答系统 (支持混合检索与重排序)",
    version="1.0.0",
    lifespan=lifespan
)

# 配置 CORS (跨域资源共享)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # ⚠️ 生产环境请务必改为具体的前端域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册 API 路由
app.include_router(api_router)


# 健康检查接口
@app.get("/health", tags=["Health"])
async def health_check():
    return {
        "status": "healthy",
        "version": "1.0.0",
        "models_loaded": model_manager.is_initialized()  # 🌟 使用我们之前定义的 is_initialized() 方法
    }


# 启动命令
if __name__ == "__main__":
    uvicorn.run(
        "rag.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
        # if app_config.app_env == "development" else False
    )