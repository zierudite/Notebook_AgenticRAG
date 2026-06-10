from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional
from datetime import datetime
from enum import Enum


# ================= 枚举定义 =================

class TaskStatusEnum(str, Enum):
    """任务状态枚举"""
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"


class UploadStatusEnum(str, Enum):
    """上传状态枚举"""
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


# ================= 文档管理相关 =================

class DocumentItem(BaseModel):
    """文档列表项"""
    model_config = ConfigDict(from_attributes=True)

    filename: str = Field(..., description="文件名", examples=["report.pdf"])
    original_filename: Optional[str] = Field(default=None, description="原始文件名", examples=["原始报告.pdf"])
    md5: str = Field(..., description="文件 MD5 值", examples=["d41d8cd98f00b204e9800998ecf8427e"])
    chunk_count: int = Field(..., ge=0, description="切片数量", examples=[42])
    file_size: int = Field(default=0, ge=0, description="文件大小（字节）", examples=[102400])
    created_at: datetime = Field(..., description="创建时间", examples=["2024-01-01T12:00:00"])


class DocumentListResponse(BaseModel):
    """文档列表响应"""
    total: int = Field(..., ge=0, description="文档总数", examples=[10])
    items: List[DocumentItem] = Field(..., description="文档列表")


class ChunkItem(BaseModel):
    """文档切片项"""
    model_config = ConfigDict(from_attributes=True)

    chunk_id: str = Field(..., description="切片唯一ID", examples=["chunk_001"])
    index: int = Field(..., ge=0, description="切片索引", examples=[0])
    content: str = Field(..., description="切片内容", examples=["这是文档的第一段内容..."])
    page_number: int = Field(default=0, ge=0, description="页码", examples=[1])
    images: List[str] = Field(default_factory=list, description="关联图片URL列表")


class DocumentChunksResponse(BaseModel):
    """文档切片详情响应"""
    filename: str = Field(..., description="文件名", examples=["report.pdf"])
    md5: str = Field(..., description="文件 MD5 值")
    total_chunks: int = Field(..., ge=0, description="总切片数", examples=[42])
    chunks: List[ChunkItem] = Field(..., description="切片列表")


class UploadResponse(BaseModel):
    """文件上传响应"""
    task_id: str = Field(..., description="后台任务ID", examples=["task_123456"])
    filename: str = Field(..., description="文件名", examples=["report.pdf"])
    status: UploadStatusEnum = Field(..., description="任务状态")
    message: str = Field(..., description="提示信息", examples=["文件已接收，正在后台处理"])


# ================= 任务进度相关 =================

class TaskStatusResponse(BaseModel):
    """任务状态响应"""
    model_config = ConfigDict(from_attributes=True)

    task_id: str = Field(..., description="任务ID", examples=["task_123456"])
    status: TaskStatusEnum = Field(..., description="任务状态")
    progress: int = Field(..., ge=0, le=100, description="处理进度 (0-100)", examples=[75])
    message: str = Field(default="", description="状态消息", examples=["正在解析文档..."])
    step: str = Field(default="", description="当前步骤", examples=["processing"])
    error: Optional[str] = Field(default=None, description="错误信息（仅失败时）", examples=None)


# ================= RAG 问答相关 =================

class ChatRequest(BaseModel):
    """问答请求"""
    model_config = ConfigDict(json_schema_extra={
        "example": {
            "user_id": "user_123",
            "query": "什么是RAG？",
            "top_k": 5
        }
    })

    user_id: str = Field(   ..., min_length=1, max_length=100, description="用户ID", examples=["user_123"])
    query: str = Field(..., min_length=1, max_length=5000, description="用户问题",
                       examples=["什么是RAG？"])
    top_k: int = Field(default=5, ge=1, le=20, description="检索文档数量", examples=[5])


class SourceItem(BaseModel):
    """引用来源"""
    model_config = ConfigDict(from_attributes=True)

    index: int = Field(..., ge=1, description="引用序号", examples=[1])
    filename: str = Field(..., description="来源文件名", examples=["rag_paper.pdf"])
    page: int = Field(default=0, ge=0, description="页码", examples=[3])
    score: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="相关性分数", examples=[0.95])  # 🌟 新增：分数


class ChatResponse(BaseModel):
    """问答响应"""
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "answer": "RAG（检索增强生成）是一种...",
                "sources": [
                    {"index": 1, "filename": "rag_paper.pdf", "page": 3, "score": 0.95}
                ],
                "is_fallback": False
            }
        }
    )

    answer: str = Field(..., description="AI 生成的答案", examples=["RAG（检索增强生成）是一种..."])
    sources: List[SourceItem] = Field(default_factory=list, description="引用来源列表")
    is_fallback: bool = Field(default=False, description="是否为降级响应", examples=[False])