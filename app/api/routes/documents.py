"""
documents.py
文档管理接口路由。
支持上传、解析、查询、删除文档。
"""

import logging
import uuid
from pathlib import Path
from typing import Optional
from datetime import datetime

from fastapi import APIRouter, Depends, File, UploadFile, HTTPException, Query
from fastapi.responses import FileResponse

from app.api.schemas.documents import (
    DocumentUploadRequest,
    DocumentUploadResponse,
    DocumentInfo,
    DocumentListResponse,
    DocumentStatus,
    ProcessingStatus,
    DocumentDeleteResponse,
    DocumentProcessingProgress,
)
from app.api.schemas.common import APIResponse, PaginatedResponse, ErrorResponse
from app.core.logger import get_logger
from app.services.parser_service import parser_service
from app.services.chunking_service import chunking_service
from app.services.embedding_service import embedding_service
from app.services.vector_db_service import vector_db_service

logger = get_logger(__name__)
router = APIRouter(prefix="/documents", tags=["Documents"])

# 配置
UPLOAD_DIR = Path("/app/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_FILE_SIZE = 100 * 1024 * 1024  # 100MB
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".txt", ".md"}


@router.post(
    "/upload",
    response_model=APIResponse[DocumentUploadResponse],
    summary="上传文档",
    description="上传文档文件并开始异步处理"
)
async def upload_document(
        file: UploadFile = File(..., description="文档文件"),
        request: DocumentUploadRequest = Depends(),
):
    """
    上传文档接口。

    流程：
    1. 验证文件类型和大小
    2. 保存文件到临时目录
    3. 启动异步处理任务
    4. 返回文档 ID 和初始状态
    """
    request_id = str(uuid.uuid4())

    # 1. 验证文件
    try:
        _validate_file(file)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # 2. 生成文档 ID 和保存路径
    document_id = str(uuid.uuid4())
    file_extension = Path(file.filename).suffix.lower()
    saved_filename = f"{document_id}{file_extension}"
    saved_path = UPLOAD_DIR / saved_filename

    try:
        # 3. 保存文件
        with open(saved_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)

        logger.info(f"[{request_id}] File saved: {saved_path}")

        # 4. 创建文档记录（TODO: 保存到数据库）
        # document_record = await create_document_record(...)

        # 5. 启动异步处理任务
        # 实际项目中应该使用 Celery 或 BackgroundTasks
        # from app.tasks.document_processing import process_document_task
        # process_document_task.delay(document_id, str(saved_path), request)

        # 为了演示，这里模拟启动处理
        # await _start_document_processing(document_id, saved_path, request)

        return APIResponse(
            data=DocumentUploadResponse(
                document_id=document_id,
                filename=file.filename,
                status=DocumentStatus.PROCESSING,
                message="Document uploaded successfully, processing started",
                processing_status=ProcessingStatus.UPLOADED
            ),
            request_id=request_id
        )

    except Exception as e:
        logger.error(f"[{request_id}] Upload error: {e}", exc_info=True)
        # 清理上传的文件
        if saved_path.exists():
            saved_path.unlink()

        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(
                error="UploadError",
                message=f"Failed to upload document: {str(e)}",
                request_id=request_id
            ).model_dump()
        )


@router.get(
    "",
    response_model=APIResponse[PaginatedResponse[DocumentInfo]],
    summary="获取文档列表",
    description="分页获取文档列表，支持筛选和排序"
)
async def list_documents(
        page: int = Query(default=1, ge=1, description="页码"),
        page_size: int = Query(default=20, ge=1, le=100, description="每页数量"),
        status: Optional[DocumentStatus] = Query(default=None, description="文档状态筛选"),
        search: Optional[str] = Query(default=None, description="搜索关键词"),
        sort_by: str = Query(default="created_at", description="排序字段"),
        sort_order: str = Query(default="desc", description="排序方向（asc/desc）")
):
    """获取文档列表"""
    request_id = str(uuid.uuid4())
    logger.info(f"[{request_id}] Listing documents: page={page}, page_size={page_size}")

    # TODO: 从数据库查询文档列表
    # documents = await query_documents(
    #     page=page,
    #     page_size=page_size,
    #     status=status,
    #     search=search,
    #     sort_by=sort_by,
    #     sort_order=sort_order
    # )

    # 模拟返回
    return APIResponse(
        data=PaginatedResponse.create(
            items=[],
            total=0,
            page=page,
            page_size=page_size
        ),
        request_id=request_id
    )


@router.get(
    "/{document_id}",
    response_model=APIResponse[DocumentInfo],
    summary="获取文档详情",
    description="获取指定文档的详细信息和处理状态"
)
async def get_document(document_id: str):
    """获取文档详情"""
    request_id = str(uuid.uuid4())
    logger.info(f"[{request_id}] Getting document: {document_id}")

    # TODO: 从数据库查询文档详情
    # document = await get_document_by_id(document_id)
    # if not document:
    #     raise HTTPException(status_code=404, detail="Document not found")

    # 模拟返回
    return APIResponse(
        data=DocumentInfo(
            document_id=document_id,
            filename="example.pdf",
            title="示例文档",
            file_size=1024000,
            file_type="application/pdf",
            status=DocumentStatus.COMPLETED,
            processing_status=ProcessingStatus.COMPLETED,
            chunk_count=100,
            parent_chunk_count=50,
            child_chunk_count=50,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow()
        ),
        request_id=request_id
    )


@router.get(
    "/{document_id}/progress",
    response_model=APIResponse[DocumentProcessingProgress],
    summary="获取处理进度",
    description="获取文档处理的实时进度"
)
async def get_processing_progress(document_id: str):
    """获取处理进度"""
    request_id = str(uuid.uuid4())
    logger.info(f"[{request_id}] Getting progress for document: {document_id}")

    # TODO: 从 Redis 或数据库获取进度
    # progress = await get_document_progress(document_id)

    # 模拟返回
    return APIResponse(
        data=DocumentProcessingProgress(
            document_id=document_id,
            status=ProcessingStatus.COMPLETED,
            progress=100.0,
            message="处理完成",
            chunks_processed=100,
            total_chunks=100
        ),
        request_id=request_id
    )


@router.delete(
    "/{document_id}",
    response_model=APIResponse[DocumentDeleteResponse],
    summary="删除文档",
    description="删除文档及其所有相关的向量数据"
)
async def delete_document(document_id: str):
    """删除文档"""
    request_id = str(uuid.uuid4())
    logger.info(f"[{request_id}] Deleting document: {document_id}")

    try:
        # 1. 从向量数据库删除相关 chunks
        # chunks_deleted = await vector_db_service.delete_by_document_id(document_id)
        chunks_deleted = 0  # 模拟

        # 2. 删除文件
        # file_path = await get_document_file_path(document_id)
        # if file_path.exists():
        #     file_path.unlink()

        # 3. 更新数据库状态
        # await update_document_status(document_id, DocumentStatus.DELETED)

        return APIResponse(
            data=DocumentDeleteResponse(
                document_id=document_id,
                success=True,
                message="Document deleted successfully",
                chunks_deleted=chunks_deleted
            ),
            request_id=request_id
        )

    except Exception as e:
        logger.error(f"[{request_id}] Delete error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to delete document: {str(e)}"
        )


@router.post(
    "/{document_id}/reprocess",
    response_model=APIResponse[DocumentUploadResponse],
    summary="重新处理文档",
    description="重新解析和索引文档（适用于配置变更或处理失败的情况）"
)
async def reprocess_document(document_id: str):
    """重新处理文档"""
    request_id = str(uuid.uuid4())
    logger.info(f"[{request_id}] Reprocessing document: {document_id}")

    # TODO: 启动重新处理任务
    # await _start_document_reprocessing(document_id)

    return APIResponse(
        data=DocumentUploadResponse(
            document_id=document_id,
            filename="example.pdf",
            status=DocumentStatus.PROCESSING,
            message="Reprocessing started",
            processing_status=ProcessingStatus.PARSING
        ),
        request_id=request_id
    )


@router.get(
    "/{document_id}/download",
    summary="下载文档",
    description="下载原始文档文件"
)
async def download_document(document_id: str):
    """下载文档"""
    request_id = str(uuid.uuid4())
    logger.info(f"[{request_id}] Downloading document: {document_id}")

    # TODO: 获取文件路径并返回
    # file_path = await get_document_file_path(document_id)
    # if not file_path.exists():
    #     raise HTTPException(status_code=404, detail="File not found")

    # return FileResponse(
    #     path=file_path,
    #     filename="example.pdf",
    #     media_type="application/pdf"
    # )

    raise HTTPException(status_code=404, detail="Not implemented")


# ==================== 辅助函数 ====================

def _validate_file(file: UploadFile):
    """验证文件"""
    # 检查文件扩展名
    file_extension = Path(file.filename).suffix.lower()
    if file_extension not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {file_extension}. Allowed: {ALLOWED_EXTENSIONS}")

    # 检查文件大小（在读取后验证）
    # if file.size and file.size > MAX_FILE_SIZE:
    #     raise ValueError(f"File too large: {file.size / 1024 / 1024:.2f}MB. Max: {MAX_FILE_SIZE / 1024 / 1024}MB")


async def _start_document_processing(
        document_id: str,
        file_path: Path,
        config: DocumentUploadRequest
):
    """启动文档处理任务"""
    # 实际项目中应该使用 Celery 或 BackgroundTasks
    from app.tasks.document_processing import process_document

    # 异步执行
    import asyncio
    asyncio.create_task(process_document(document_id, file_path, config))