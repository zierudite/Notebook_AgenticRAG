"""
聊天相关的 API 模型。
"""

from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field
from datetime import datetime


class ChatMessage(BaseModel):
    """
    聊天消息模型。
    """
    role: Literal["user", "assistant", "system"] = Field(..., description="消息角色")
    content: str = Field(..., description="消息内容")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="消息时间")

    class Config:
        json_schema_extra = {
            "example": {
                "role": "user",
                "content": "公司的年假规定是什么？",
                "timestamp": "2024-01-01T00:00:00Z"
            }
        }


class Citation(BaseModel):
    """
    引用来源模型。
    """
    rank: int = Field(..., description="引用排名")
    source: str = Field(..., description="文档来源")
    headers: Dict[str, str] = Field(default_factory=dict, description="文档标题层级")
    score: float = Field(..., description="相关性分数", ge=0.0, le=1.0)
    content_preview: Optional[str] = Field(default=None, description="内容预览")

    class Config:
        json_schema_extra = {
            "example": {
                "rank": 1,
                "source": "employee_handbook.pdf",
                "headers": {"H1": "第三章 福利制度", "H2": "3.1 年假"},
                "score": 0.92,
                "content_preview": "员工年假根据工龄计算..."
            }
        }


class ChatRequest(BaseModel):
    """
    聊天请求模型。
    """
    query: str = Field(..., min_length=1, max_length=5000, description="用户查询")
    conversation_id: Optional[str] = Field(default=None, description="会话 ID（用于多轮对话）")
    parent_message_id: Optional[str] = Field(default=None, description="父消息 ID（用于回复）")

    # 检索配置
    top_k: int = Field(default=10, ge=1, le=50, description="检索文档数量")
    use_hybrid_search: bool = Field(default=True, description="是否使用混合检索")

    # 生成配置
    temperature: float = Field(default=0.1, ge=0.0, le=2.0, description="生成温度")
    max_tokens: Optional[int] = Field(default=None, ge=100, le=4000, description="最大生成 Token 数")

    # 高级配置
    stream: bool = Field(default=False, description="是否流式输出")
    include_citations: bool = Field(default=True, description="是否包含引用来源")
    include_thoughts: bool = Field(default=False, description="是否包含思考过程")

    class Config:
        json_schema_extra = {
            "example": {
                "query": "公司的年假规定是什么？",
                "conversation_id": "conv-123456",
                "top_k": 10,
                "use_hybrid_search": True,
                "temperature": 0.1,
                "stream": True,
                "include_citations": True
            }
        }


class ChatResponse(BaseModel):
    """
    聊天响应模型（非流式）。
    """
    answer: str = Field(..., description="回答内容")
    conversation_id: str = Field(..., description="会话 ID")
    message_id: str = Field(..., description="消息 ID")

    # 引用信息
    citations: List[Citation] = Field(default_factory=list, description="引用来源")

    # 元数据
    processing_time_ms: float = Field(..., description="处理耗时（毫秒）")
    tokens_used: Optional[int] = Field(default=None, description="消耗的 Token 数")
    model_used: str = Field(..., description="使用的模型")

    # 检索信息
    retrieval_info: Optional[Dict[str, Any]] = Field(default=None, description="检索信息")

    class Config:
        json_schema_extra = {
            "example": {
                "answer": "根据员工手册，年假天数根据工龄计算...",
                "conversation_id": "conv-123456",
                "message_id": "msg-789012",
                "citations": [
                    {
                        "rank": 1,
                        "source": "employee_handbook.pdf",
                        "headers": {"H1": "第三章 福利制度"},
                        "score": 0.92
                    }
                ],
                "processing_time_ms": 1250.5,
                "tokens_used": 450,
                "model_used": "qwen-max"
            }
        }


class ChatStreamChunk(BaseModel):
    """
    流式输出数据块。
    """
    type: Literal["start", "token", "status", "citation", "end", "error"] = Field(
        ...,
        description="数据块类型"
    )
    data: Dict[str, Any] = Field(..., description="数据内容")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="时间戳")

    class Config:
        json_schema_extra = {
            "example": {
                "type": "token",
                "data": {"content": "根"},
                "timestamp": "2024-01-01T00:00:00Z"
            }
        }

    @classmethod
    def start(cls, conversation_id: str, message_id: str) -> "ChatStreamChunk":
        """创建开始块"""
        return cls(
            type="start",
            data={
                "conversation_id": conversation_id,
                "message_id": message_id
            }
        )

    @classmethod
    def token(cls, content: str) -> "ChatStreamChunk":
        """创建 Token 块"""
        return cls(
            type="token",
            data={"content": content}
        )

    @classmethod
    def status(cls, message: str) -> "ChatStreamChunk":
        """创建状态块"""
        return cls(
            type="status",
            data={"message": message}
        )

    @classmethod
    def citation(cls, citation: Citation) -> "ChatStreamChunk":
        """创建引用块"""
        return cls(
            type="citation",
            data=citation.model_dump()
        )

    @classmethod
    def end(cls, processing_time_ms: float, tokens_used: int) -> "ChatStreamChunk":
        """创建结束块"""
        return cls(
            type="end",
            data={
                "processing_time_ms": processing_time_ms,
                "tokens_used": tokens_used
            }
        )

    @classmethod
    def error(cls, error: str, message: str) -> "ChatStreamChunk":
        """创建错误块"""
        return cls(
            type="error",
            data={
                "error": error,
                "message": message
            }
        )


class ConversationInfo(BaseModel):
    """
    会话信息。
    """
    conversation_id: str = Field(..., description="会话 ID")
    title: Optional[str] = Field(default=None, description="会话标题")
    created_at: datetime = Field(..., description="创建时间")
    updated_at: datetime = Field(..., description="更新时间")
    message_count: int = Field(..., description="消息数量")

    class Config:
        json_schema_extra = {
            "example": {
                "conversation_id": "conv-123456",
                "title": "年假咨询",
                "created_at": "2024-01-01T00:00:00Z",
                "updated_at": "2024-01-01T01:00:00Z",
                "message_count": 5
            }
        }