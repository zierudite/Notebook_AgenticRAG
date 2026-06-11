"""
documents.py
文档管理接口路由。
支持上传、解析、查询、删除文档。
"""

import json
import logging
import uuid
from pathlib import Path
from typing import Optional
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, UploadFile, HTTPException, Query
from fastapi.responses import FileResponse
from sqlalchemy import select, func, update, delete
from sqlalchemy.ext.asyncio import AsyncSession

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
from app.core.config import settings
from app.db import get_db, Document
from app.tasks import document_processing
import redis.asyncio as aioredis

logger = get_logger(__name__)
router = APIRouter(prefix="/documents", tags=["Documents"])

UPLOAD_DIR = Path(settings.UPLOAD_DIR)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_FILE_SIZE = settings.MAX_FILE_SIZE_MB * 1024 * 1024
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".txt", ".md"}

_redis: Optional[aioredis.Redis] = None


async def get_redis() -> aioredis.Redis:
    global _redis
    if _redis is None:
        _redis = aioredis.from_url(settings.REDIS_URL, decode_responses=True)
    return _redis


@router.post(
    "/upload",
    response_model=APIResponse[DocumentUploadResponse],
    summary="上传文档",
    description="上传文档文件并开始异步处理"
)
async def upload_document(
    file: UploadFile = File(..., description="文档文件"),
    request: DocumentUploadRequest = Depends(),
    db: AsyncSession = Depends(get_db),
):
    request_id = str(uuid.uuid4())

    try:
        _validate_file(file)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    document_id = str(uuid.uuid4())
    file_extension = Path(file.filename).suffix.lower()
    saved_filename = f"{document_id}{file_extension}"
    saved_path = UPLOAD_DIR / saved_filename

    try:
        with open(saved_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)

        file_size = saved_path.stat().st_size
        logger.info(f"[{request_id}] File saved: {saved_path} ({file_size} bytes)")

        doc = Document(
            id=document_id,
            filename=file.filename,
            title=request.title,
            description=request.description,
            file_path=str(saved_path),
            file_size=file_size,
            file_type=file.content_type or "",
            status="processing",
            processing_status="uploaded",
            tags=request.tags,
            extra_metadata=request.metadata or {},
        )
        db.add(doc)
        await db.flush()

        config_json = json.dumps({
            "parse_images": request.parse_images,
            "chunk_size": request.chunk_size,
            "child_chunk_size": request.child_chunk_size,
            "enable_hybrid_search": request.enable_hybrid_search,
        })
        document_processing.delay(document_id, str(saved_path), config_json)

        logger.info(f"[{request_id}] Celery task dispatched: {document_id}")

        return APIResponse(
            data=DocumentUploadResponse(
                document_id=document_id,
                filename=file.filename,
                status=DocumentStatus.PROCESSING,
                message="Document uploaded successfully, processing started",
                processing_status=ProcessingStatus.UPLOADED,
            ),
            request_id=request_id,
        )

    except Exception as e:
        logger.error(f"[{request_id}] Upload error: {e}", exc_info=True)
        if saved_path.exists():
            saved_path.unlink()
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(
                error="UploadError",
                message=f"Failed to upload document: {str(e)}",
                request_id=request_id,
            ).model_dump(),
        )


@router.get(
    "",
    response_model=APIResponse[PaginatedResponse[DocumentInfo]],
    summary="获取文档列表",
)
async def list_documents(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    status: Optional[DocumentStatus] = Query(default=None),
    search: Optional[str] = Query(default=None),
    sort_by: str = Query(default="created_at"),
    sort_order: str = Query(default="desc"),
    db: AsyncSession = Depends(get_db),
):
    request_id = str(uuid.uuid4())

    query = select(Document).where(Document.status != "deleted")

    if status:
        query = query.where(Document.status == status.value)
    if search:
        query = query.where(Document.filename.ilike(f"%{search}%"))

    count_q = select(func.count()).select_from(query.subquery())
    total = (await db.execute(count_q)).scalar() or 0

    order_col = getattr(Document, sort_by, Document.created_at)
    order_expr = order_col.desc() if sort_order == "desc" else order_col.asc()
    query = query.order_by(order_expr).offset((page - 1) * page_size).limit(page_size)

    result = await db.execute(query)
    docs = result.scalars().all()

    items = [_doc_to_info(d) for d in docs]

    return APIResponse(
        data=PaginatedResponse.create(items=items, total=total, page=page, page_size=page_size),
        request_id=request_id,
    )


@router.get(
    "/{document_id}",
    response_model=APIResponse[DocumentInfo],
    summary="获取文档详情",
)
async def get_document(document_id: str, db: AsyncSession = Depends(get_db)):
    request_id = str(uuid.uuid4())

    result = await db.execute(select(Document).where(Document.id == document_id))
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    return APIResponse(data=_doc_to_info(doc), request_id=request_id)


@router.get(
    "/{document_id}/progress",
    response_model=APIResponse[DocumentProcessingProgress],
    summary="获取处理进度",
)
async def get_processing_progress(document_id: str):
    request_id = str(uuid.uuid4())
    r = await get_redis()
    progress_data = await r.hgetall(f"doc:progress:{document_id}")

    if not progress_data:
        return APIResponse(
            data=DocumentProcessingProgress(
                document_id=document_id,
                status=ProcessingStatus.UPLOADED,
                progress=0.0,
                message="等待处理...",
            ),
            request_id=request_id,
        )

    return APIResponse(
        data=DocumentProcessingProgress(
            document_id=document_id,
            status=ProcessingStatus(progress_data.get("status", "uploaded")),
            progress=float(progress_data.get("progress", 0)),
            message=progress_data.get("message", ""),
            chunks_processed=int(progress_data.get("chunks_processed", 0)),
            total_chunks=int(progress_data.get("total_chunks", 0)) or None,
        ),
        request_id=request_id,
    )


@router.delete(
    "/{document_id}",
    response_model=APIResponse[DocumentDeleteResponse],
    summary="删除文档",
)
async def delete_document(document_id: str, db: AsyncSession = Depends(get_db)):
    request_id = str(uuid.uuid4())

    try:
        result = await db.execute(select(Document).where(Document.id == document_id))
        doc = result.scalar_one_or_none()
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")

        await db.execute(
            update(Document).where(Document.id == document_id).values(
                status="deleted", updated_at=datetime.now(timezone.utc)
            )
        )

        file_path = Path(doc.file_path)
        if file_path.exists():
            file_path.unlink()

        return APIResponse(
            data=DocumentDeleteResponse(
                document_id=document_id,
                success=True,
                message="Document deleted successfully",
                chunks_deleted=doc.chunk_count,
            ),
            request_id=request_id,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[{request_id}] Delete error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to delete document: {str(e)}")


@router.post(
    "/{document_id}/reprocess",
    response_model=APIResponse[DocumentUploadResponse],
    summary="重新处理文档",
)
async def reprocess_document(document_id: str, db: AsyncSession = Depends(get_db)):
    request_id = str(uuid.uuid4())

    result = await db.execute(select(Document).where(Document.id == document_id))
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    await db.execute(
        update(Document).where(Document.id == document_id).values(
            status="processing", processing_status="parsing", updated_at=datetime.now(timezone.utc)
        )
    )

    config_json = json.dumps({"parse_images": False, "chunk_size": 1000, "child_chunk_size": 300})
    document_processing.delay(document_id, doc.file_path, config_json)

    return APIResponse(
        data=DocumentUploadResponse(
            document_id=document_id,
            filename=doc.filename,
            status=DocumentStatus.PROCESSING,
            message="Reprocessing started",
            processing_status=ProcessingStatus.PARSING,
        ),
        request_id=request_id,
    )


@router.get("/{document_id}/download", summary="下载文档")
async def download_document(document_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Document).where(Document.id == document_id))
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    file_path = Path(doc.file_path)
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found on disk")

    from fastapi.responses import FileResponse
    return FileResponse(path=str(file_path), filename=doc.filename)


def _validate_file(file: UploadFile):
    file_extension = Path(file.filename).suffix.lower()
    if file_extension not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {file_extension}. Allowed: {ALLOWED_EXTENSIONS}")


def _doc_to_info(doc: Document) -> DocumentInfo:
    return DocumentInfo(
        document_id=str(doc.id),
        filename=doc.filename,
        title=doc.title,
        description=doc.description,
        file_size=doc.file_size,
        file_type=doc.file_type,
        page_count=doc.page_count,
        status=DocumentStatus(doc.status),
        processing_status=ProcessingStatus(doc.processing_status) if doc.processing_status else None,
        error_message=doc.error_message,
        chunk_count=doc.chunk_count or None,
        parent_chunk_count=doc.parent_chunk_count or None,
        child_chunk_count=doc.child_chunk_count or None,
        tags=doc.tags or [],
        metadata=doc.extra_metadata or {},
        created_at=doc.created_at,
        updated_at=doc.updated_at,
        processed_at=doc.processed_at,
    )
