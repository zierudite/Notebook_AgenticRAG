"""
document_processing.py
文档处理任务（异步）。
"""

import logging
from pathlib import Path
from datetime import datetime

from app.api.schemas.documents import DocumentUploadRequest, ProcessingStatus, DocumentStatus
from app.services.parser_service import parser_service
from app.services.chunking_service import chunking_service
from app.services.embedding_service import embedding_service
from app.services.vector_db_service import vector_db_service
from app.models.document_models import ChunkType

logger = logging.getLogger(__name__)


async def process_document(
        document_id: str,
        file_path: Path,
        config: DocumentUploadRequest
):
    """
    处理文档的完整流程。

    流程：
    1. 解析文档为 Markdown
    2. 分块（Parent-Child）
    3. 生成向量
    4. 存入向量数据库
    5. 更新文档状态
    """
    logger.info(f"Starting document processing: {document_id}")

    try:
        # 更新状态：解析中
        await _update_progress(document_id, ProcessingStatus.PARSING, 10)

        # 1. 解析文档
        markdown_content = parser_service.parse_to_markdown(
            str(file_path),
            keep_images=config.parse_images
        )

        # 更新状态：分块中
        await _update_progress(document_id, ProcessingStatus.CHUNKING, 30)

        # 2. 分块
        parent_chunks, child_chunks = chunking_service.process_markdown(
            markdown_content,
            source_name=file_path.name
        )

        total_chunks = len(parent_chunks) + len(child_chunks)
        logger.info(f"Created {len(parent_chunks)} parent chunks and {len(child_chunks)} child chunks")

        # 更新状态：生成向量中
        await _update_progress(document_id, ProcessingStatus.EMBEDDING, 50, total_chunks)

        # 3. 生成向量并入库
        all_chunks = parent_chunks + child_chunks

        for i, chunk in enumerate(all_chunks):
            # 生成向量
            dense_vec, sparse_vec = embedding_service.embed_query(chunk.content)
            chunk.dense_vector = dense_vec
            chunk.sparse_vector = sparse_vec

            # 添加到向量库
            await vector_db_service.upsert_chunks([chunk])

            # 更新进度
            if (i + 1) % 10 == 0:
                await _update_progress(
                    document_id,
                    ProcessingStatus.EMBEDDING,
                    50 + (i + 1) / total_chunks * 30,
                    total_chunks,
                    i + 1
                )

        # 更新状态：完成
        await _update_progress(document_id, ProcessingStatus.COMPLETED, 100, total_chunks, total_chunks)

        # 更新文档记录
        await _update_document_status(
            document_id,
            DocumentStatus.COMPLETED,
            chunk_count=total_chunks,
            parent_chunk_count=len(parent_chunks),
            child_chunk_count=len(child_chunks)
        )

        logger.info(f"Document processing completed: {document_id}")

    except Exception as e:
        logger.error(f"Document processing failed: {document_id} - {e}", exc_info=True)

        # 更新状态：失败
        await _update_document_status(
            document_id,
            DocumentStatus.FAILED,
            error_message=str(e)
        )

        raise


async def _update_progress(
        document_id: str,
        status: ProcessingStatus,
        progress: float,
        total_chunks: int = None,
        chunks_processed: int = None,
        message: str = None
):
    """更新处理进度（存储到 Redis）"""
    # TODO: 实现 Redis 存储
    # redis_client.hset(
    #     f"doc:progress:{document_id}",
    #     mapping={
    #         "status": status.value,
    #         "progress": progress,
    #         "total_chunks": total_chunks or 0,
    #         "chunks_processed": chunks_processed or 0,
    #         "message": message or "",
    #         "updated_at": datetime.utcnow().isoformat()
    #     }
    # )
    logger.debug(f"Progress update: {document_id} - {status.value} ({progress:.1f}%)")


async def _update_document_status(
        document_id: str,
        status: DocumentStatus,
        chunk_count: int = None,
        parent_chunk_count: int = None,
        child_chunk_count: int = None,
        error_message: str = None
):
    """更新文档状态（存储到数据库）"""
    # TODO: 实现数据库更新
    # await db.documents.update_one(
    #     {"document_id": document_id},
    #     {
    #         "$set": {
    #             "status": status.value,
    #             "chunk_count": chunk_count,
    #             "parent_chunk_count": parent_chunk_count,
    #             "child_chunk_count": child_chunk_count,
    #             "error_message": error_message,
    #             "updated_at": datetime.utcnow(),
    #             "processed_at": datetime.utcnow() if status == DocumentStatus.COMPLETED else None
    #         }
    #     }
    # )
    logger.info(f"Document status update: {document_id} - {status.value}")