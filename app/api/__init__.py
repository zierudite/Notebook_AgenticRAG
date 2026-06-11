"""
API 层初始化。
"""

from fastapi import APIRouter
from app.api.routes import chat_router, documents_router

# 创建主路由器
api_router = APIRouter()

# 注册路由
api_router.include_router(chat_router, prefix="/api/v1")
api_router.include_router(documents_router, prefix="/api/v1")

__all__ = ["api_router"]