"""
common.py
通用 API 响应模型。
"""

from datetime import datetime
from typing import Generic, TypeVar, Optional, List, Any, Dict
from pydantic import BaseModel, Field
from enum import Enum

T = TypeVar('T')


class ResponseCode(int, Enum):
    """API 响应状态码"""
    SUCCESS = 200
    CREATED = 201
    BAD_REQUEST = 400
    UNAUTHORIZED = 401
    FORBIDDEN = 403
    NOT_FOUND = 404
    INTERNAL_ERROR = 500
    SERVICE_UNAVAILABLE = 503


class APIResponse(BaseModel, Generic[T]):
    """
    统一的 API 响应模型。
    """
    code: ResponseCode = Field(default=ResponseCode.SUCCESS, description="响应状态码")
    message: str = Field(default="Success", description="响应消息")
    data: Optional[T] = Field(default=None, description="响应数据")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="响应时间戳")
    request_id: Optional[str] = Field(default=None, description="请求 ID（用于追踪）")

    class Config:
        json_schema_extra = {
            "example": {
                "code": 200,
                "message": "Success",
                "data": {},
                "timestamp": "2024-01-01T00:00:00Z",
                "request_id": "req-123456"
            }
        }


class PaginatedResponse(BaseModel, Generic[T]):
    """
    分页响应模型。
    """
    items: List[T] = Field(..., description="数据列表")
    total: int = Field(..., description="总数")
    page: int = Field(..., description="当前页码")
    page_size: int = Field(..., description="每页数量")
    total_pages: int = Field(..., description="总页数")

    @classmethod
    def create(cls, items: List[T], total: int, page: int, page_size: int) -> "PaginatedResponse[T]":
        """创建分页响应"""
        return cls(
            items=items,
            total=total,
            page=page,
            page_size=page_size,
            total_pages=(total + page_size - 1) // page_size
        )


class ErrorResponse(BaseModel):
    """
    错误响应模型。
    """
    error: str = Field(..., description="错误类型")
    message: str = Field(..., description="错误详情")
    details: Optional[Dict[str, Any]] = Field(default=None, description="详细错误信息")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="错误发生时间")
    request_id: Optional[str] = Field(default=None, description="请求 ID")

    class Config:
        json_schema_extra = {
            "example": {
                "error": "ValidationError",
                "message": "请求参数验证失败",
                "details": {"field": "必须字段"},
                "timestamp": "2024-01-01T00:00:00Z",
                "request_id": "req-123456"
            }
        }


class HealthCheckResponse(BaseModel):
    """
    健康检查响应。
    """
    status: str = Field(..., description="服务状态（healthy/unhealthy）")
    version: str = Field(..., description="服务版本")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="检查时间")
    services: Dict[str, str] = Field(default_factory=dict, description="依赖服务状态")

    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "version": "1.0.0",
                "timestamp": "2024-01-01T00:00:00Z",
                "services": {
                    "database": "connected",
                    "vector_db": "connected",
                    "llm": "available"
                }
            }
        }


class PaginationParams(BaseModel):
    """
    分页参数。
    """
    page: int = Field(default=1, ge=1, description="页码")
    page_size: int = Field(default=20, ge=1, le=100, description="每页数量")

    @property
    def offset(self) -> int:
        """计算偏移量"""
        return (self.page - 1) * self.page_size