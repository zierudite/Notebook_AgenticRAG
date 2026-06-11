"""
API Schemas 初始化。
统一导出所有 API 请求/响应模型。
"""

from app.api.schemas.chat import (
    ChatRequest,
    ChatResponse,
    ChatStreamChunk,
    ChatMessage,
    Citation,
)

from app.api.schemas.documents import (
    DocumentUploadRequest,
    DocumentUploadResponse,
    DocumentInfo,
    DocumentListResponse,
    DocumentStatus,
    ProcessingStatus,
)

from app.api.schemas.common import (
    APIResponse,
    PaginatedResponse,
    ErrorResponse,
    HealthCheckResponse,
)

__all__ = [
    # Chat
    "ChatRequest",
    "ChatResponse",
    "ChatStreamChunk",
    "ChatMessage",
    "Citation",

    # Documents
    "DocumentUploadRequest",
    "DocumentUploadResponse",
    "DocumentInfo",
    "DocumentListResponse",
    "DocumentStatus",
    "ProcessingStatus",

    # Common
    "APIResponse",
    "PaginatedResponse",
    "ErrorResponse",
    "HealthCheckResponse",
]