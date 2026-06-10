import threading
from typing import Callable, Optional

import redis
from loguru import logger
from rq import Queue
from rq.job import Job

from rag import config
from rag.config import app_config


class TaskQueue:
    """
    任务队列基础设施 (基于 Redis Queue)
    负责后台异步任务的入队、状态查询和取消
    """
    _instance = None
    _lock = threading.Lock()

    def __init__(self, redis_url: str):
        # decode_responses=True 保证取出来的字符串而不是 bytes
        self.redis_conn = redis.from_url(redis_url, decode_responses=True)
        self.queue = Queue(connection=self.redis_conn)
        logger.info(f"Redis 任务队列连接成功: {redis_url}")

    @classmethod
    def get_instance(cls) -> 'TaskQueue':
        """单例模式获取"""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls(redis_url=app_config.redis.url)
        return cls._instance

    def enqueue(self, func: Callable, *args, **kwargs) -> Job:
        """
        将任务加入队列 ( API 层调用)
        :param func: 任务函数 (如：process_document_task)
        :param job_timeout: 任务超时时间 (秒)
        """
        # 提取 job_timeout，如果没有则使用默认配置
        job_timeout = kwargs.pop('job_timeout', getattr(config.RedisConfig, 'task_timeout', 600))

        job = self.queue.enqueue(
            func,
            *args,
            **kwargs,
            job_timeout=job_timeout
        )
        logger.info(f"任务已入队: {job.id} -> {func.__name__}")
        return job

    def get_job(self, job_id: str) -> Optional[Job]:
        """获取任务状态和进度信息 (API 层查询进度时调用)"""
        try:
            return Job.fetch(job_id, connection=self.redis_conn)
        except Exception:
            return None

    def cancel_job(self, job_id: str) -> bool:
        """取消正在排队或执行的任务"""
        job = self.get_job(job_id)
        if job:
            job.cancel()
            return True
        return False
