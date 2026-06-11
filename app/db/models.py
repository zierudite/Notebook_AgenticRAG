"""
PostgreSQL ORM 模型。
包含：Document、Conversation、Message 三张核心表。
"""

import uuid
from datetime import datetime
from typing import Optional, List

from sqlalchemy import String, Text, Integer, BigInteger, Float, Boolean, DateTime, ForeignKey, Index
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.dialects.postgresql import UUID, JSONB

from app.db.base import Base, TimestampMixin


class Document(TimestampMixin, Base):
    """
    文档表：记录上传文档的元信息、处理状态。
    """
    __tablename__ = "documents"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    filename: Mapped[str] = mapped_column(String(500), nullable=False, comment="原始文件名")
    title: Mapped[Optional[str]] = mapped_column(String(500), nullable=True, comment="文档标题")
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="文档描述")

    file_path: Mapped[str] = mapped_column(String(1000), nullable=False, comment="服务端存储路径")
    file_size: Mapped[int] = mapped_column(BigInteger, default=0, comment="文件大小(字节)")
    file_type: Mapped[str] = mapped_column(String(100), default="", comment="MIME type")
    page_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, comment="PDF 页数")

    status: Mapped[str] = mapped_column(
        String(20), default="pending", nullable=False,
        comment="文档状态: pending/processing/completed/failed/deleted"
    )
    processing_status: Mapped[Optional[str]] = mapped_column(
        String(20), nullable=True,
        comment="处理阶段: uploaded/parsing/chunking/embedding/indexing/completed/failed"
    )
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="处理失败原因")

    chunk_count: Mapped[int] = mapped_column(Integer, default=0, comment="总分块数")
    parent_chunk_count: Mapped[int] = mapped_column(Integer, default=0, comment="父块数")
    child_chunk_count: Mapped[int] = mapped_column(Integer, default=0, comment="子块数")

    tags: Mapped[Optional[list]] = mapped_column(JSONB, default=list, comment="标签列表")
    extra_metadata: Mapped[Optional[dict]] = mapped_column(JSONB, default=dict, comment="自定义元数据")

    processed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True, comment="处理完成时间"
    )

    __table_args__ = (
        Index("ix_documents_status", "status"),
        Index("ix_documents_created_at", "created_at"),
    )


class Conversation(TimestampMixin, Base):
    """
    会话表：记录用户的聊天会话。
    """
    __tablename__ = "conversations"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    title: Mapped[Optional[str]] = mapped_column(String(500), nullable=True, comment="会话标题(自动取第一条消息摘要)")
    message_count: Mapped[int] = mapped_column(Integer, default=0, comment="消息总数")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, comment="是否有效")

    messages: Mapped[List["Message"]] = relationship(
        back_populates="conversation", order_by="Message.created_at", lazy="selectin"
    )

    __table_args__ = (
        Index("ix_conversations_created_at", "created_at"),
    )


class Message(TimestampMixin, Base):
    """
    消息表：记录每条对话消息。
    """
    __tablename__ = "messages"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False
    )
    parent_message_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), nullable=True, comment="父消息ID(用于回复链)"
    )

    role: Mapped[str] = mapped_column(
        String(20), nullable=False, comment="角色: user/assistant/system"
    )
    content: Mapped[str] = mapped_column(Text, nullable=False, comment="消息内容")

    model_used: Mapped[Optional[str]] = mapped_column(String(50), nullable=True, comment="使用的模型")
    tokens_used: Mapped[int] = mapped_column(Integer, default=0, comment="消耗的 Token 数")
    processing_time_ms: Mapped[float] = mapped_column(Float, default=0.0, comment="处理耗时(ms)")

    citations: Mapped[Optional[list]] = mapped_column(JSONB, default=list, comment="引用来源")
    retrieval_info: Mapped[Optional[dict]] = mapped_column(JSONB, default=dict, comment="检索信息")
    extra_metadata: Mapped[Optional[dict]] = mapped_column(JSONB, default=dict, comment="额外元数据")

    conversation: Mapped["Conversation"] = relationship(back_populates="messages")

    __table_args__ = (
        Index("ix_messages_conversation_id", "conversation_id"),
    )
