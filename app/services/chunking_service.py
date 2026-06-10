"""
企业级文档分块服务：实现 Parent-Child分块策略。
父块基于 Markdown 层级切分，子块基于递归字符切分，并建立严格的父子关联。
"""

import uuid
import logging
from typing import List, Tuple, Dict, Any
from pydantic import BaseModel, Field

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class ChunkMetadata(BaseModel):
    """分块元数据模型，确保存入向量库的数据结构一致"""
    source: str = Field(description="原始文件名或来源")
    is_parent: bool = Field(description="是否为父块")
    parent_id: str = Field(default="", description="所属父块的 ID，若是父块则为空或等于自身 ID")
    headers: Dict[str, str] = Field(default_factory=dict,
                                    description="Markdown 标题层级上下文，如 {'H1': '简介', 'H2': '背景'}")
    chunk_index: int = Field(description="在同级块中的索引")


class DocumentChunk(BaseModel):
    """标准化的文档块模型"""
    chunk_id: str = Field(description="块的唯一标识符 (UUID)")
    content: str = Field(description="块的文本内容")
    metadata: ChunkMetadata = Field(description="块的元数据")


class ChunkingService:
    """
    父子分块服务类。
    负责将 Markdown 文本切分为具有层级关联的 Parent 和 Child Chunks。
    """

    def __init__(
            self,
            parent_chunk_size: int = 1000,
            parent_chunk_overlap: int = 100,
            child_chunk_size: int = 300,
            child_chunk_overlap: int = 50
    ):
        """
        Args:
            parent_chunk_size: 父块最大字符数
            parent_chunk_overlap: 父块重叠字符数
            child_chunk_size: 子块最大字符数 (聚焦单一语义，适合向量 Embedding)
            child_chunk_overlap: 子块重叠字符数
        """
        self.parent_chunk_size = parent_chunk_size
        self.parent_chunk_overlap = parent_chunk_overlap
        self.child_chunk_size = child_chunk_size
        self.child_chunk_overlap = child_chunk_overlap

        # 1. 初始化父块切分器：按 Markdown 标题层级切分
        # 可以根据需要增删标题层级，如 ["#", "##", "###", "####"]
        self.parent_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "H1"),
                ("##", "H2"),
                ("###", "H3"),
            ]
        )

        # 2. 初始化子块切分器：递归字符切分，优先按段落、句子切分
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.child_chunk_size,
            chunk_overlap=self.child_chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""]
        )

    def process_markdown(
            self,
            markdown_text: str,
            source_name: str
    ) -> Tuple[List[DocumentChunk], List[DocumentChunk]]:
        """
        核心处理函数：将 Markdown 文本转换为父子关联的 Chunks。

        Args:
            markdown_text: 解析后的 Markdown 字符串
            source_name: 原始文件名 (用于溯源)

        Returns:
            Tuple[List[DocumentChunk], List[DocumentChunk]]: (父块列表, 子块列表)
        """
        if not markdown_text or not markdown_text.strip():
            logger.warning("Empty markdown text provided for chunking.")
            return [], []

        logger.info(f"Starting Parent-Child chunking for source: {source_name}")

        # Step 1: 生成 Parent Chunks (基于 Markdown 层级)
        # MarkdownHeaderTextSplitter 返回的是 LangChain Document 列表，metadata 中包含 headers
        raw_parent_docs = self.parent_splitter.split_text(markdown_text)

        # 如果 Markdown 没有任何标题，split_text 会返回一个包含全文的列表，这也是符合预期的

        parent_chunks: List[DocumentChunk] = []
        child_chunks: List[DocumentChunk] = []

        for idx, p_doc in enumerate(raw_parent_docs):
            # 清理空白内容
            content = p_doc.page_content.strip()
            if not content:
                continue

            # 生成父块唯一 ID
            parent_id = str(uuid.uuid4())

            # 构建父块 Metadata
            p_metadata = ChunkMetadata(
                source=source_name,
                is_parent=True,
                parent_id=parent_id,  # 父块的 parent_id 指向自己，方便统一查询
                headers=p_doc.metadata,  # 继承 MarkdownHeaderTextSplitter 提取的标题层级
                chunk_index=idx
            )

            parent_chunk = DocumentChunk(
                chunk_id=parent_id,
                content=content,
                metadata=p_metadata
            )
            parent_chunks.append(parent_chunk)

            # Step 2: 生成 Child Chunks (基于 RecursiveCharacter)
            # 将父块的内容再次切分，以获得更细粒度的语义块
            raw_child_docs = self.child_splitter.split_text(content)

            for c_idx, c_doc in enumerate(raw_child_docs):
                c_content = c_doc.strip()
                if not c_content:
                    continue

                child_id = str(uuid.uuid4())

                # 构建子块 Metadata (继承父块的 headers，并关联 parent_id)
                c_metadata = ChunkMetadata(
                    source=source_name,
                    is_parent=False,
                    parent_id=parent_id,  # 关键：建立父子关联
                    headers=p_doc.metadata,  # 子块同样需要知道它属于哪个章节
                    chunk_index=c_idx
                )

                child_chunk = DocumentChunk(
                    chunk_id=child_id,
                    content=c_content,
                    metadata=c_metadata
                )
                child_chunks.append(child_chunk)

        logger.info(
            f"Chunking completed. Generated {len(parent_chunks)} parent chunks and {len(child_chunks)} child chunks.")
        return parent_chunks, child_chunks

    def to_langchain_docs(self, chunks: List[DocumentChunk]) -> List[Document]:
        """
        辅助方法：将自定义的 DocumentChunk 模型转换回 LangChain 的 Document 格式，
        以便直接喂给 Embedding 模型或 VectorDB。
        """
        docs = []
        for chunk in chunks:
            # Pydantic model 转 dict，作为 LangChain Document 的 metadata
            meta_dict = chunk.metadata.model_dump()
            doc = Document(page_content=chunk.content, metadata=meta_dict)
            docs.append(doc)
        return docs


# ==========================================
# 全局单例实例
# ==========================================
# 默认配置：父块 ~1000 字符，子块 ~300 字符 (可根据具体业务文档调整)
chunking_service = ChunkingService(
    parent_chunk_size=1000,
    parent_chunk_overlap=100,
    child_chunk_size=300,
    child_chunk_overlap=50
)