from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum


class SSEEventType(str, Enum):
    """SSE 事件类型枚举"""
    MESSAGE = "message"  # 普通消息
    PROGRESS = "progress"  # 进度更新
    SOURCE = "source"  # 引用来源
    ERROR = "error"  # 错误消息
    DONE = "done"  # 流结束标记


class SSEMessage(BaseModel):
    """
    SSE 消息基础模型

    用于流式响应的标准格式
    """
    type: SSEEventType = Field(..., description="消息类型")
    data: Dict[str, Any] = Field(..., description="消息数据")
    timestamp: str = Field(
        default_factory=lambda: datetime.utcnow().isoformat(),
        description="消息时间戳"
    )

    def to_sse_format(self) -> str:
        """
        转换为 SSE 标准格式

        Returns:
            str: SSE 格式字符串，如 "data: {...}\n\n"
        """
        import json
        return f"data: {self.model_dump_json()}\n\n"


class StreamChunk(BaseModel):
    """
    流式响应片段（LLM 生成的文本片段）
    """
    content: str = Field(..., description="文本片段内容")
    finish_reason: Optional[str] = Field(
        default=None,
        description="结束原因 (stop/length/tool_calls)",
        examples=["stop"]
    )
    index: int = Field(default=0, ge=0, description="片段索引")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "content": "RAG（检索增强生成）",
                    "finish_reason": None,
                    "index": 0
                }
            ]
        }
    }


class ProgressUpdate(BaseModel):
    """
    进度更新消息
    """
    step: str = Field(..., description="当前步骤", examples=["retrieving", "reranking", "generating"])
    message: str = Field(..., description="进度描述", examples=["正在检索知识库..."])
    progress: int = Field(..., ge=0, le=100, description="进度百分比 (0-100)", examples=[75])

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "step": "retrieving",
                    "message": "正在检索知识库...",
                    "progress": 30
                },
                {
                    "step": "reranking",
                    "message": "正在进行重排序...",
                    "progress": 60
                },
                {
                    "step": "generating",
                    "message": "正在生成答案...",
                    "progress": 90
                }
            ]
        }
    }


class SourceReference(BaseModel):
    """
    引用来源信息
    """
    index: int = Field(..., ge=1, description="引用序号", examples=[1])
    filename: str = Field(..., description="来源文件名", examples=["rag_paper.pdf"])
    page: int = Field(default=0, ge=0, description="页码", examples=[3])
    score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="相关性分数",
        examples=[0.95]
    )
    content: Optional[str] = Field(
        default=None,
        description="引用内容片段",
        examples=["RAG 是一种..."]
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "index": 1,
                    "filename": "rag_paper.pdf",
                    "page": 3,
                    "score": 0.95,
                    "content": "RAG（检索增强生成）是一种..."
                }
            ]
        }
    }


class SSEError(BaseModel):
    """
    SSE 错误消息
    """
    code: str = Field(..., description="错误代码", examples=["RETRIEVAL_FAILED"])
    message: str = Field(..., description="错误描述", examples=["检索失败"])
    details: Optional[str] = Field(default=None, description="详细信息")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "code": "RETRIEVAL_FAILED",
                    "message": "检索失败",
                    "details": "向量数据库连接超时"
                }
            ]
        }
    }


# ================= 工厂函数 =================

def create_message_event(content: str, index: int = 0) -> SSEMessage:
    """
    创建消息事件

    Args:
        content: 文本内容
        index: 片段索引

    Returns:
        SSEMessage: 消息事件
    """
    return SSEMessage(
        type=SSEEventType.MESSAGE,
        data={
            "content": content,
            "index": index
        }
    )


def create_progress_event(step: str, message: str, progress: int) -> SSEMessage:
    """
    创建进度更新事件

    Args:
        step: 当前步骤
        message: 进度描述
        progress: 进度百分比

    Returns:
        SSEMessage: 进度事件
    """
    return SSEMessage(
        type=SSEEventType.PROGRESS,
        data=ProgressUpdate(
            step=step,
            message=message,
            progress=progress
        ).model_dump()
    )


def create_source_event(sources: List[Dict[str, Any]]) -> SSEMessage:
    """
    创建引用来源事件

    Args:
        sources: 引用来源列表

    Returns:
        SSEMessage: 来源事件
    """
    return SSEMessage(
        type=SSEEventType.SOURCE,
        data={
            "sources": [
                SourceReference(**source).model_dump()
                for source in sources
            ]
        }
    )


def create_error_event(code: str, message: str, details: Optional[str] = None) -> SSEMessage:
    """
    创建错误事件

    Args:
        code: 错误代码
        message: 错误描述
        details: 详细信息

    Returns:
        SSEMessage: 错误事件
    """
    return SSEMessage(
        type=SSEEventType.ERROR,
        data=SSEError(
            code=code,
            message=message,
            details=details
        ).model_dump()
    )


def create_done_event() -> SSEMessage:
    """
    创建流结束事件

    Returns:
        SSEMessage: 结束事件
    """
    return SSEMessage(
        type=SSEEventType.DONE,
        data={"status": "completed"}
    )


# ================= SSE 流生成器辅助类 =================

class SSEStreamGenerator:
    """
    SSE 流生成器辅助类

    用于简化 SSE 流的生成和管理
    """

    def __init__(self):
        self.events: List[SSEMessage] = []

    def add_message(self, content: str, index: int = 0) -> str:
        """添加消息并返回 SSE 格式"""
        event = create_message_event(content, index)
        self.events.append(event)
        return event.to_sse_format()

    def add_progress(self, step: str, message: str, progress: int) -> str:
        """添加进度更新并返回 SSE 格式"""
        event = create_progress_event(step, message, progress)
        self.events.append(event)
        return event.to_sse_format()

    def add_sources(self, sources: List[Dict[str, Any]]) -> str:
        """添加引用来源并返回 SSE 格式"""
        event = create_source_event(sources)
        self.events.append(event)
        return event.to_sse_format()

    def add_error(self, code: str, message: str, details: Optional[str] = None) -> str:
        """添加错误事件并返回 SSE 格式"""
        event = create_error_event(code, message, details)
        self.events.append(event)
        return event.to_sse_format()

    def add_done(self) -> str:
        """添加结束事件并返回 SSE 格式"""
        event = create_done_event()
        self.events.append(event)
        return event.to_sse_format()

    def clear(self):
        """清空所有事件"""
        self.events.clear()