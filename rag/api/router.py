from fastapi import APIRouter
from loguru import logger

from rag.api.endpoints import documents, chat, tasks


api_router = APIRouter(prefix="/api/v1")

# 包含所有子路由模块
api_router.include_router(documents.router)  # -> /api/v1/documents
api_router.include_router(chat.router)       # -> /api/v1/chat
api_router.include_router(tasks.router)      # -> /api/v1/tasks

# 记录路由注册日志
logger.info("API v1 路由注册完成")
logger.info("/api/v1/documents - 文档管理")
logger.info("/api/v1/chat - 知识库问答")
logger.info("/api/v1/tasks - 任务进度")

# 未来可以继续添加其他路由
# api_router.include_router(users.router, prefix="/users", tags=["👥 用户管理"])
# api_router.include_router(admin.router, prefix="/admin", tags=["🔧 管理后台"])

# 导出路由器
router = api_router