import asyncio
import hashlib
import os
import tempfile

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Query
from loguru import logger

from rag.api.dependencies import get_document_service, get_task_queue
from rag.api.schemas import (
    DocumentListResponse, DocumentItem, DocumentChunksResponse,
    ChunkItem, UploadResponse
)
from rag.core.task_queue import TaskQueue
from rag.service.document_service import DocumentService
from rag.config import app_config

router = APIRouter(prefix="/documents", tags=["文档管理"])


@router.post(
    "",
    summary="上传文档",
    response_model=UploadResponse,
    responses={
        200: {"description": "上传成功，返回任务ID"},
        400: {"description": "文件格式不支持"},
        413: {"description": "文件超过大小限制"}
    }
)
async def upload_document(
        file: UploadFile = File(..., description="要上传的知识库文件"),
        user_id: str = Query(..., min_length=1, description="用户唯一标识"),
        doc_service: DocumentService = Depends(get_document_service),
        task_queue: TaskQueue = Depends(get_task_queue)
) -> UploadResponse:
    """
    上传文档并触发后台处理任务。
    """
    temp_path = None

    allowed_extensions = app_config.chroma.allow_knowledge_file_types
    MAX_FILE_SIZE = app_config.max_file_size
    CHUNK_SIZE = app_config.chunk_size

    # 1. 提前校验文件类型
    file_ext = os.path.splitext(file.filename or "")[1].lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型 '{file_ext}'。支持的类型: {', '.join(allowed_extensions)}"
        )

    md5_hash = hashlib.md5()
    file_size = 0
    filename = file.filename

    try:
        # 2. 创建临时文件
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=file_ext)
        temp_path = temp_file.name

        # 3. 核心：流式读取、增量计算 MD5、分块写入
        while True:
            chunk = await file.read(CHUNK_SIZE)
            if not chunk:
                break

            file_size += len(chunk)

            # 边读边检查大小
            if file_size > MAX_FILE_SIZE:
                raise HTTPException(
                    status_code=413,
                    detail=f"文件大小超过限制 (最大 {app_config.max_file_size_mb}MB)"
                )

            md5_hash.update(chunk)
            await asyncio.to_thread(temp_file.write, chunk)

        # 4. 获取最终 MD5 并关闭文件
        md5_hex = md5_hash.hexdigest()
        await asyncio.to_thread(temp_file.close)

        logger.info(f"文件接收成功: {filename} (user={user_id}, size={file_size}, md5={md5_hex})")

        # 5. 推入任务队列
        from rag.tasks.document_tasks import process_document_task

        job = task_queue.enqueue(
            process_document_task,
            file_path=temp_path,
            md5_hex=md5_hex,
            filename=filename,
            user_id=user_id,
            job_timeout=600
        )

        logger.info(f"任务已入队: {job.id}")

        from rag.api.schemas import UploadStatusEnum

        return UploadResponse(
            task_id=job.id,
            filename=filename,
            status= UploadStatusEnum.QUEUED,
            message="文件已接收，正在后台处理"
        )

    except HTTPException:
        # 清理临时文件并向上抛出
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except Exception as cleanup_err:
                logger.warning(f"清理临时文件失败: {cleanup_err}")
        raise

    except Exception as e:
        logger.exception(f"❌ 文件上传/入队失败: {filename}")

        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except Exception as cleanup_err:
                logger.warning(f"清理临时文件失败: {cleanup_err}")

        raise HTTPException(status_code=500, detail=f"服务器内部错误: {str(e)}")


@router.get(
    "",
    summary="获取文档列表",
    response_model=DocumentListResponse
)
async def list_documents(
        user_id: str = Query(..., min_length=1, description="用户ID"),
        doc_service: DocumentService = Depends(get_document_service)
) -> DocumentListResponse:
    """获取指定用户的所有知识库文档列表。"""
    documents = await doc_service.get_user_documents(user_id)

    items = [
        DocumentItem(
            filename=doc['filename'],
            original_filename=doc.get('original_filename', doc['filename']),
            md5=doc['md5'],
            chunk_count=doc.get('chunk_count', 0),
            created_at=doc.get('created_at', '')
        )
        for doc in documents
    ]

    return DocumentListResponse(total=len(items), items=items)


# 注意：如果 filename 包含 '/'，会导致路由 404。
# 建议前端在请求时对 filename 进行 URL Encode，或者后续将接口改为使用 md5 作为标识。
@router.get(
    "/{filename}/chunks",
    summary="获取文档切片详情",
    response_model=DocumentChunksResponse
)
async def get_document_chunks(
        filename: str,
        user_id: str = Query(..., min_length=1, description="用户ID"),
        doc_service: DocumentService = Depends(get_document_service)
) -> DocumentChunksResponse:
    """获取指定文档的所有切片内容。"""
    result = await doc_service.get_document_chunks(user_id, filename)

    if result.get('md5') is None:
        raise HTTPException(status_code=404, detail=f"文档 '{filename}' 不存在")

    chunks = [
        ChunkItem(
            chunk_id=chunk['chunk_id'],
            index=chunk['index'],
            content=chunk['content'],
            page_number=chunk.get('page_number', 0),
            images=chunk.get('images', [])
        )
        for chunk in result.get('chunks', [])
    ]

    return DocumentChunksResponse(
        filename=result['filename'],
        md5=result['md5'],
        total_chunks=result['total_chunks'],
        chunks=chunks
    )


@router.delete(
    "/{filename}",
    summary="删除文档",
    responses={200: {"description": "删除成功"}, 404: {"description": "文档不存在"}}
)
async def delete_document(
        filename: str,
        user_id: str = Query(..., min_length=1, description="用户ID"),
        doc_service: DocumentService = Depends(get_document_service)
) -> dict:
    """删除指定文档及其在向量库中的所有切片。"""
    success = await doc_service.delete_document(user_id, filename)

    if not success:
        raise HTTPException(status_code=404, detail=f"文档 '{filename}' 不存在或删除失败")

    return {"message": "删除成功", "filename": filename}
