"""
Celery 任务模块初始化。
启动命令: celery -A app.tasks.celery_app worker --loglevel=info --pool=solo
"""

from app.tasks.celery_app import celery_app
from app.tasks.document_processing import process_document_task

__all__ = ["celery_app", "process_document_task"]
