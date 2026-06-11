"""
文档管理相关的 API 模型。
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime
from enum import Enum


class DocumentStatus(str, Enum):
    """文档状态"""
    PENDING = "pending"  # 待处理
    PROCESSING = "processing"  # 处理中
    COMPLETED = "completed"  # 已完成
    FAILED = "failed"  # 失败
    DELETED = "deleted"  # 已删除


class ProcessingStatus(str, Enum):
    """处理状态"""
    UPLOADED = "uploaded"
    PARSING = "parsing"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXING = "indexing"
    COMPLETED = "completed"
    FAILED = "failed"


class DocumentUploadRequest(BaseModel):
    """
    文档上传请求。
    """
    title: Optional[str] = Field(default=None, max_length=200, description="文档标题")
    description: Optional[str] = Field(default=None, max_length=1000, description="文档描述")
    tags: List[str] = Field(default_factory=list, description="标签列表")

    # 解析配置
    parse_images: bool = Field(default=False, description="是否提取图片")
    chunk_size: int = Field(default=1000, ge=500, le=2000, description="父块大小")
    child_chunk_size: int = Field(default=300, ge=100, le=500, description="子块大小")

    # 索引配置
    enable_hybrid_search: bool = Field(default=True, description="是否启用混合检索")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="自定义元数据")

    class Config:
        json_schema_extra = {
            "example": {
                "title": "员工手册 2024",
                "description": "公司最新员工手册",
                "tags": ["HR", "政策"],
                "parse_images": False,
                "chunk_size": 1000,
                "child_chunk_size": 300,
                "enable_hybrid_search": True
            }
        }


class DocumentUploadResponse(BaseModel):
    """
    文档上传响应。
    """
    document_id: str = Field(..., description="文档 ID")
    filename: str = Field(..., description="文件名")
    status: DocumentStatus = Field(..., description="处理状态")
    message: str = Field(default="Upload successful", description="处理消息")
    processing_status: Optional[ProcessingStatus] = Field(default=None, description="处理进度")

    class Config:
        json_schema_extra = {
            "example": {
                "document_id": "doc-123456",
                "filename": "employee_handbook.pdf",
                "status": "processing",
                "message": "Document uploaded successfully, processing started",
                "processing_status": "parsing"
            }
        }


class DocumentInfo(BaseModel):
    """
    文档信息。
    """
    document_id: str = Field(..., description="文档 ID")
    filename: str = Field(..., description="文件名")
    title: Optional[str] = Field(default=None, description="文档标题")
    description: Optional[str] = Field(default=None, description="文档描述")

    # 文件信息
    file_size: int = Field(..., description="文件大小（字节）")
    file_type: str = Field(..., description="文件类型（MIME type）")
    page_count: Optional[int] = Field(default=None, description="页数（PDF）")

    # 状态
    status: DocumentStatus = Field(..., description="文档状态")
    processing_status: Optional[ProcessingStatus] = Field(default=None, description="处理进度")
    error_message: Optional[str] = Field(default=None, description="错误信息（如果失败）")

    # 统计信息
    chunk_count: Optional[int] = Field(default=None, description="分块数量")
    parent_chunk_count: Optional[int] = Field(default=None, description="父块数量")
    child_chunk_count: Optional[int] = Field(default=None, description="子块数量")

    # 元数据
    tags: List[str] = Field(default_factory=list, description="标签")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="自定义元数据")

    # 时间
    created_at: datetime = Field(..., description="创建时间")
    updated_at: datetime = Field(..., description="更新时间")
    processed_at: Optional[datetime] = Field(default=None, description="处理完成时间")

    class Config:
        json_schema_extra = {
            "example": {
                "document_id": "doc-123456",
                "filename": "employee_handbook.pdf",
                "title": "员工手册 2024",
                "file_size": 2048576,
                "file_type": "application/pdf",
                "page_count": 50,
                "status": "completed",
                "processing_status": "completed",
                "chunk_count": 150,
                "parent_chunk_count": 50,
                "child_chunk_count": 100,
                "tags": ["HR", "政策"],
                "created_at": "2024-01-01T00:00:00Z",
                "updated_at": "2024-01-01T00:05:00Z",
                "processed_at": "2024-01-01T00:05:00Z"
            }
        }


class DocumentListResponse(BaseModel):
    """
    文档列表响应。
    """
    documents: List[DocumentInfo] = Field(..., description="文档列表")
    total: int = Field(..., description="总数")
    page: int = Field(..., description="当前页码")
    page_size: int = Field(..., description="每页数量")

    class Config:
        json_schema_extra = {
            "example": {
                "documents": [],
                "total": 10,
                "page": 1,
                "page_size": 20
            }
        }


class DocumentProcessingProgress(BaseModel):
    """
    文档处理进度。
    """
    document_id: str = Field(..., description="文档 ID")
    status: ProcessingStatus = Field(..., description="当前处理阶段")
    progress: float = Field(..., description="进度百分比（0-100）", ge=0.0, le=100.0)
    message: str = Field(..., description="进度消息")
    chunks_processed: int = Field(default=0, description="已处理的分块数")
    total_chunks: Optional[int] = Field(default=None, description="总分块数")

    class Config:
        json_schema_extra = {
            "example": {
                "document_id": "doc-123456",
                "status": "embedding",
                "progress": 65.5,
                "message": "正在生成向量嵌入...",
                "chunks_processed": 65,
                "total_chunks": 100
            }
        }


class DocumentDeleteResponse(BaseModel):
    """
    文档删除响应。
    """
    document_id: str = Field(..., description="文档 ID")
    success: bool = Field(..., description="是否删除成功")
    message: str = Field(default="Document deleted successfully", description="删除消息")
    chunks_deleted: int = Field(default=0, description="删除的分块数")

    class Config:
        json_schema_extra = {
            "example": {
                "document_id": "doc-123456",
                "success": True,
                "message": "Document and all associated chunks deleted",
                "chunks_deleted": 150
            }
        }