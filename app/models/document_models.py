"""
文档处理相关的核心 Pydantic 数据模型。
包含：文档块、元数据、解析结果等跨层传递的契约。
"""

from enum import Enum
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from langchain_core.documents import Document


class ChunkType(str, Enum):
    """分块类型枚举"""
    PARENT = "parent"  # 父块（大粒度，含完整上下文）
    CHILD = "child"  # 子块（小粒度，用于检索）


class ChunkMetadata(BaseModel):
    """
    文档块的元数据模型。
    用于向量数据库存储和检索时的过滤/排序。
    """
    source: str = Field(..., description="原始文档名称或来源标识")
    chunk_type: ChunkType = Field(..., description="分块类型（parent/child）")
    chunk_id: str = Field(..., description="块的唯一标识符（UUID）")
    parent_id: Optional[str] = Field(None, description="所属父块的 ID（子块特有）")

    # 层级信息（来自 Markdown 标题）
    headers: Dict[str, str] = Field(default_factory=dict,
                                    description="Markdown 标题层级，如 {'H1': '简介', 'H2': '背景'}")

    # 位置信息
    page_number: Optional[int] = Field(None, description="PDF 页码（如果适用）")
    chunk_index: int = Field(..., description="在同级块中的索引位置")

    # 检索相关
    score: Optional[float] = Field(None, description="检索相似度分数（检索时填充）")

    # 业务扩展
    extra_metadata: Dict[str, Any] = Field(default_factory=dict, description="额外的业务元数据")

    class Config:
        json_schema_extra = {
            "example": {
                "source": "employee_handbook.pdf",
                "chunk_type": "child",
                "chunk_id": "550e8400-e29b-41d4-a716-446655440000",
                "parent_id": "660e8400-e29b-41d4-a716-446655440001",
                "headers": {"H1": "第三章 福利制度", "H2": "3.1 健康保险"},
                "page_number": 15,
                "chunk_index": 3,
                "score": 0.85
            }
        }


class DocumentChunk(BaseModel):
    """
    标准化的文档块模型。
    用于在 Parser → Chunker → VectorDB 之间传递数据。
    """
    content: str = Field(..., description="块的文本内容", min_length=1)
    metadata: ChunkMetadata = Field(..., description="块的元数据")

    # 向量字段（可选，由 Embedding Service 填充）
    dense_vector: Optional[List[float]] = Field(None, description="Dense 向量（1024 维）")
    sparse_vector: Optional[Dict[int, float]] = Field(None, description="Sparse 向量（BM25）")
    colbert_vectors: Optional[List[List[float]]] = Field(None, description="ColBERT 多向量（用于精排）")

    class Config:
        json_schema_extra = {
            "example": {
                "content": "公司为全体员工提供健康保险...",
                "metadata": {
                    "source": "employee_handbook.pdf",
                    "chunk_type": "child",
                    "chunk_id": "550e8400-e29b-41d4-a716-446655440000",
                    "parent_id": "660e8400-e29b-41d4-a716-446655440001",
                    "headers": {"H1": "第三章 福利制度"},
                    "chunk_index": 3
                }
            }
        }

    def to_langchain_document(self):
        """
        转换为 LangChain Document 格式。
        用于与 LangChain 生态工具集成。
        """
        from langchain_core.documents import Document

        # 合并 metadata 字段
        metadata_dict = self.metadata.model_dump()

        return Document(
            page_content=self.content,
            metadata=metadata_dict
        )

    @classmethod
    def from_langchain_document(cls, doc: Document, chunk_type: ChunkType = ChunkType.PARENT):
        """
        从 LangChain Document 创建实例。
        """
        metadata = doc.metadata.copy()

        # 提取 chunk_id，如果没有则生成
        chunk_id = metadata.pop('chunk_id', None)
        if not chunk_id:
            import uuid
            chunk_id = str(uuid.uuid4())

        # 构建 ChunkMetadata
        chunk_metadata = ChunkMetadata(
            source=metadata.get('source', 'unknown'),
            chunk_type=chunk_type,
            chunk_id=chunk_id,
            parent_id=metadata.get('parent_id'),
            headers=metadata.get('headers', {}),
            page_number=metadata.get('page_number'),
            chunk_index=metadata.get('chunk_index', 0),
            score=metadata.get('score'),
            extra_metadata={k: v for k, v in metadata.items()
                            if k not in ['source', 'chunk_type', 'chunk_id', 'parent_id',
                                         'headers', 'page_number', 'chunk_index', 'score']}
        )

        return cls(
            content=doc.page_content,
            metadata=chunk_metadata
        )


class ParsedDocument(BaseModel):
    """
    解析后的文档模型。
    包含原始文档信息和解析生成的 Markdown 内容。
    """
    source: str = Field(..., description="原始文件路径或名称")
    markdown_content: str = Field(..., description="解析后的 Markdown 内容")
    file_size: int = Field(..., description="文件大小（字节）")
    page_count: Optional[int] = Field(None, description="PDF 页数（如果适用）")
    images_saved: bool = Field(default=False, description="是否保存了提取的图片")
    images_dir: Optional[str] = Field(None, description="图片保存目录（如果已保存）")

    class Config:
        json_schema_extra = {
            "example": {
                "source": "employee_handbook.pdf",
                "markdown_content": "# 员工手册\n\n## 第一章 总则...",
                "file_size": 2048576,
                "page_count": 50,
                "images_saved": True,
                "images_dir": "/app/storage/documents/employee_handbook/images"
            }
        }


class RetrievalResult(BaseModel):
    """
    检索结果模型。
    用于在 Retriever → Generator 之间传递检索到的文档及分数。
    """
    chunk: DocumentChunk = Field(..., description="检索到的文档块")
    score: float = Field(..., description="检索分数（归一化后）")
    rank: int = Field(..., description="排名位置")

    # 检索阶段信息
    retrieval_stage: str = Field(..., description="检索阶段（phase1_hybrid/phase2_colbert/phase3_rerank）")

    class Config:
        json_schema_extra = {
            "example": {
                "chunk": {
                    "content": "公司为全体员工提供健康保险...",
                    "metadata": {
                        "source": "employee_handbook.pdf",
                        "chunk_type": "parent",
                        "chunk_id": "550e8400-e29b-41d4-a716-446655440000"
                    }
                },
                "score": 0.92,
                "rank": 1,
                "retrieval_stage": "phase2_colbert"
            }
        }


