"""
Celery 实例配置。
启动命令: celery -A app.tasks.celery_app worker --loglevel=info --pool=solo
"""

from celery import Celery
from app.core.config import settings

celery_app = Celery(
    "agentic_rag",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="Asia/Shanghai",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    result_expires=3600 * 24,
    task_soft_time_limit=600,
    task_time_limit=900,
)

celery_app.autodiscover_tasks(["app.tasks"])
