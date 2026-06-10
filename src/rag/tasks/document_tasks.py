import asyncio
import os
from rq import get_current_job
from loguru import logger

# 1. 导入基础设施和服务层
from rag.core.vector_db import VectorDB
from rag.core.md5_store import MD5Store
from rag.core.models import model_manager  # 🌟 使用 ModelManager
from rag.document_handler.processor import DocumentHandler
from rag.service.document_service import DocumentService

# 2. 导入全局配置
from rag.config import app_config


def _init_worker_services() -> DocumentService:
    """
    【核心】在 RQ Worker 进程中手动初始化服务实例。
    因为 RQ Worker 是独立进程，没有 FastAPI 的 Depends() 依赖注入，必须手动组装。
    """
    logger.debug("⚙️ Worker 进程正在初始化服务实例...")

    try:
        # 1. 从 ModelManager 获取 Embedding 模型（单例，已缓存）
        embed_model = model_manager.get_embedding()

        # 2. 初始化 VectorDB (利用单例模式)
        vector_db = VectorDB.get_instance(
            persist_dir=app_config.chroma.persist_dir,  # ✅ 修复：正确的属性名
            collection_name=app_config.chroma.collection_name,
            embedding_function=embed_model
        )

        # 3. 初始化 MD5Store 并确保 FTS5 表已创建
        md5_store = MD5Store(db_path=app_config.sqlite.db_path)
        # 🌟 关键：在 Worker 进程中也要初始化数据库表结构
        asyncio.run(md5_store.init_db())

        # 4. 初始化 DocumentHandler
        doc_handler = DocumentHandler(
            chunk_size=300,
            chunk_overlap=30,
            embedding_model=embed_model
        )

        # 5. 组装 DocumentService (Worker 不需要检索器)
        doc_service = DocumentService(
            vector_db=vector_db,
            md5_store=md5_store,
            document_handler=doc_handler,
            retriever=None  # Worker 只负责入库，不需要检索
        )

        logger.info("✅ Worker 服务实例初始化完成")
        return doc_service

    except Exception as e:
        logger.exception(f"❌ Worker 服务初始化失败: {e}")
        raise


def process_document_task(file_path: str, md5_hex: str, filename: str, user_id: str):
    """
    RQ 后台任务：文档处理流水线入口。
    这是 API 层 task_queue.enqueue() 传入的目标函数。
    """
    # 1. 获取当前 RQ Job 对象，用于向 Redis 实时更新进度
    job = get_current_job()
    logger.info(f"🚀 [Task {job.id}] 开始处理文件: {filename} (User: {user_id})")

    try:
        # 2. 懒加载初始化服务（只在第一次调用时初始化）
        doc_service = _init_worker_services()

        # 3. 定义进度回调函数 (Callback)
        # 将 DocumentService 内部抛出的进度字典，实时写入 RQ Job 的 meta 中
        async def rq_progress_callback(payload: dict):
            if job:
                job.meta = {
                    'step': payload.get('step', 'processing'),
                    'message': payload.get('message', ''),
                    'progress': payload.get('progress', 0),
                    'filename': filename  # 附加文件名，方便前端显示
                }
                job.save_meta()  # 关键：必须调用 save_meta 才能推送到 Redis

        # 4. 【核心执行】调用 DocumentService 的完整入库流程
        # process_and_store 内部会自动完成：
        # 去重检查 -> 加载文档 -> 统一Metadata -> 切分 -> 写入ChromaDB -> 写入SQLite FTS5 -> 清理临时文件
        result = asyncio.run(
            doc_service.process_and_store(
                file_path=file_path,
                md5_hex=md5_hex,
                filename=filename,
                user_id=user_id,
                progress_callback=rq_progress_callback  # 注入进度回调
            )
        )

        logger.info(f"✅ [Task {job.id}] 处理成功: {filename}, 结果: {result}")
        return result

    except Exception as e:
        # ✅ 修复：使用 logger.exception 自动记录堆栈
        logger.exception(f"❌ [Task {job.id}] 处理失败: {filename}")

        # 更新失败状态到 Redis
        if job:
            job.meta = {
                'step': 'error',
                'message': f'处理失败: {str(e)}',
                'progress': 0,
                'filename': filename
            }
            job.save_meta()

        # 兜底清理临时文件（防止 Service 层异常导致文件残留）
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
                logger.debug(f"🗑️ [Task {job.id}] 已清理临时文件: {file_path}")
            except Exception as cleanup_err:
                logger.warning(f"⚠️ [Task {job.id}] 清理临时文件失败: {cleanup_err}")

        # 重新抛出异常，让 RQ 框架标记为 'failed'
        raise