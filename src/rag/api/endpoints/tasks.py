from typing import Any, Dict
from fastapi import APIRouter, Depends, HTTPException
from loguru import logger

from rag.api.dependencies import get_task_queue
from rag.api.schemas import TaskStatusResponse
from rag.core.task_queue import TaskQueue

router = APIRouter(prefix="/tasks", tags=["任务进度管理"])


@router.get(
    "/{task_id}",
    summary="查询任务处理进度",
    response_model=TaskStatusResponse,
    responses={
        200: {"description": "查询成功"},
        404: {"description": "任务不存在"},
        500: {"description": "服务器内部错误"}
    }
)
async def get_task_progress(
        task_id: str,
        task_queue: TaskQueue = Depends(get_task_queue)
) -> TaskStatusResponse:
    """
    根据 task_id 查询文档处理任务的实时进度。

    状态说明：
    - queued: 任务已入队，等待处理
    - processing: 任务正在处理中
    - completed: 任务已完成
    - failed: 任务失败
    - canceled: 任务已取消
    """
    try:
        logger.debug(f"查询任务进度: task_id={task_id}")

        job = task_queue.get_job(task_id)

        if not job:
            logger.warning(f"任务不存在: task_id={task_id}")
            raise HTTPException(
                status_code=404,
                detail=f"任务 {task_id} 不存在"
            )

        status = job.get_status()

        status_map = {
            'queued': 'queued',
            'started': 'processing',
            'finished': 'completed',
            'failed': 'failed',
            'canceled': 'canceled',
            'deferred': 'queued',  # 延迟任务视为排队中
            'scheduled': 'queued',  # 计划任务视为排队中
        }

        api_status = status_map.get(status, 'unknown')

        # 提取进度信息
        meta = job.meta or {}

        logger.debug(f"任务状态: task_id={task_id}, status={api_status}, progress={meta.get('progress', 0)}")


        return TaskStatusResponse(
            task_id=task_id,
            status=api_status,
            progress=meta.get('progress', 0),
            message=meta.get('message', ''),
            step=meta.get('step', ''),
            error=meta.get('error') if status == 'failed' else None
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"查询任务进度失败: task_id={task_id}")
        raise HTTPException(
            status_code=500,
            detail=f"查询任务进度失败: {str(e)}"
        )


@router.delete(
    "/{task_id}",
    summary="取消任务",
    responses={
        200: {"description": "取消成功"},
        404: {"description": "任务不存在"},
        400: {"description": "任务已完成或无法取消"},
        500: {"description": "服务器内部错误"}
    }
)
async def cancel_task(
        task_id: str,
        task_queue: TaskQueue = Depends(get_task_queue)
) -> Dict[str, Any]:
    """
    取消正在排队或处理中的任务。

    已完成或失败的任务无法取消。
    """
    try:
        logger.info(f"尝试取消任务: task_id={task_id}")

        job = task_queue.get_job(task_id)

        if not job:
            logger.warning(f"任务不存在，无法取消: task_id={task_id}")
            raise HTTPException(
                status_code=404,
                detail=f"任务 {task_id} 不存在"
            )

        status = job.get_status()

        # 检查任务状态
        if status in ['finished', 'completed']:
            logger.info(f"任务已完成，无法取消: task_id={task_id}")
            raise HTTPException(
                status_code=400,
                detail=f"任务已完成，无法取消 (当前状态: {status})"
            )

        if status in ['failed', 'canceled']:
            logger.info(f"任务已失败或已取消: task_id={task_id}")
            raise HTTPException(
                status_code=400,
                detail=f"任务已失败或已取消，无法再次取消 (当前状态: {status})"
            )

        # 执行取消
        success = task_queue.cancel_job(task_id)

        if success:
            logger.info(f"任务已成功取消: task_id={task_id}")
            return {
                "message": "任务已取消",
                "task_id": task_id,
                "previous_status": status
            }
        else:
            logger.error(f"取消任务失败: task_id={task_id}")
            raise HTTPException(
                status_code=500,
                detail="取消任务失败，请稍后重试"
            )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"取消任务异常: task_id={task_id}")
        raise HTTPException(
            status_code=500,
            detail=f"取消任务失败: {str(e)}"
        )