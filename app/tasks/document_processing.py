"""
document_processing.py
文档处理 Celery 任务。
"""

import json
import logging
from pathlib import Path
from datetime import datetime, timezone

import redis

from app.core.config import settings
from app.tasks.celery_app import celery_app
from app.services.parser_service import parser_service
from app.services.chunking_service import chunking_service
from app.services.embedding_service import embedding_service
from app.services.vector_db_service import vector_db_service
from app.models.document_models import ChunkType

logger = logging.getLogger(__name__)

_redis_client = redis.Redis.from_url(settings.REDIS_URL, decode_responses=True)


def _update_progress(
    document_id: str,
    status: str,
    progress: float,
    total_chunks: int = 0,
    chunks_processed: int = 0,
    message: str = "",
):
    """通过 Redis Hash 实时更新进度（前端轮询 /progress 接口读取）"""
    _redis_client.hset(
        f"doc:progress:{document_id}",
        mapping={
            "status": status,
            "progress": str(round(progress, 1)),
            "total_chunks": str(total_chunks),
            "chunks_processed": str(chunks_processed),
            "message": message,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    _redis_client.expire(f"doc:progress:{document_id}", 3600 * 24)


def _update_document_status_sync(
    document_id: str,
    status: str,
    chunk_count: int = 0,
    parent_chunk_count: int = 0,
    child_chunk_count: int = 0,
    error_message: str = "",
):
    """同步方式更新 PostgreSQL 文档状态（Celery Worker 中使用）"""
    from sqlalchemy import create_engine, update
    from sqlalchemy.orm import Session
    from app.db.models import Document
    from app.core.config import settings as cfg

    sync_engine = create_engine(cfg.DATABASE_URL_SYNC)
    with Session(sync_engine) as session:
        values = {
            "status": status,
            "chunk_count": chunk_count,
            "parent_chunk_count": parent_chunk_count,
            "child_chunk_count": child_chunk_count,
            "updated_at": datetime.now(timezone.utc),
        }
        if status == "completed":
            values["processed_at"] = datetime.now(timezone.utc)
        if error_message:
            values["error_message"] = error_message

        stmt = update(Document).where(Document.id == document_id).values(**values)
        session.execute(stmt)
        session.commit()
    sync_engine.dispose()


@celery_app.task(bind=True, name="process_document", max_retries=2)
def process_document_task(
    self,
    document_id: str,
    file_path: str,
    config_json: str,
):
    """
    Celery Task：文档处理完整流程。

    Args:
        document_id: 文档 UUID
        file_path: 文件在服务端的存储路径
        config_json: 序列化的处理配置 JSON
    """
    config = json.loads(config_json)
    path = Path(file_path)
    logger.info(f"[Celery] Starting document processing: {document_id}")

    try:
        _update_progress(document_id, "parsing", 10, message="正在解析文档...")

        markdown_content = parser_service.parse_to_markdown(
            str(path),
            keep_images=config.get("parse_images", False),
        )

        _update_progress(document_id, "chunking", 30, message="正在分块...")

        parent_chunks, child_chunks = chunking_service.process_markdown(
            markdown_content,
            source_name=path.name,
        )

        total_chunks = len(parent_chunks) + len(child_chunks)
        logger.info(f"Created {len(parent_chunks)} parent + {len(child_chunks)} child chunks")

        _update_progress(document_id, "embedding", 50, total_chunks=total_chunks, message="正在生成向量...")

        all_chunks = parent_chunks + child_chunks

        for i, chunk in enumerate(all_chunks):
            dense_vec, sparse_vec = embedding_service.embed_query(chunk.content)
            chunk.dense_vector = dense_vec
            chunk.sparse_vector = sparse_vec

            milvus_entities = [{
                "chunk_id": chunk.chunk_id,
                "content": chunk.content,
                "dense_vector": dense_vec,
                "sparse_vector": sparse_vec,
                "metadata": {
                    "is_parent": chunk.metadata.is_parent,
                    "parent_id": chunk.metadata.parent_id,
                    "source": chunk.metadata.source,
                    "headers": chunk.metadata.headers,
                },
            }]
            vector_db_service.upsert_chunks(milvus_entities)

            if (i + 1) % 10 == 0:
                _update_progress(
                    document_id,
                    "embedding",
                    50 + (i + 1) / total_chunks * 30,
                    total_chunks=total_chunks,
                    chunks_processed=i + 1,
                    message=f"向量化进度: {i + 1}/{total_chunks}",
                )

        _update_progress(document_id, "completed", 100, total_chunks, total_chunks, "处理完成")

        _update_document_status_sync(
            document_id,
            status="completed",
            chunk_count=total_chunks,
            parent_chunk_count=len(parent_chunks),
            child_chunk_count=len(child_chunks),
        )

        logger.info(f"[Celery] Document processing completed: {document_id}")
        return {"document_id": document_id, "status": "completed", "total_chunks": total_chunks}

    except Exception as e:
        logger.error(f"[Celery] Document processing failed: {document_id} - {e}", exc_info=True)

        _update_progress(document_id, "failed", 0, message=f"处理失败: {str(e)[:200]}")
        _update_document_status_sync(
            document_id,
            status="failed",
            error_message=str(e)[:1000],
        )

        raise self.retry(exc=e, countdown=60)
