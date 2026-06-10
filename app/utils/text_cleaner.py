"""
提供文本清洗和文档去重的纯函数工具。
"""

import re
import hashlib
from typing import List, Dict, Any
from langchain_core.documents import Document


def clean_text(text: str) -> str:
    """
    清洗原始文本，去除多余空白、不可见控制字符和常见的解析残留。

    Args:
        text: 原始文本

    Returns:
        清洗后的文本
    """
    if not isinstance(text, str):
        return str(text)

    # 1. 替换常见的不可见控制字符 (保留换行符 \n 和 \t)
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)

    # 2. 将多个连续的空格或制表符替换为单个空格
    text = re.sub(r'[ \t]+', ' ', text)

    # 3. 将 3 个及以上的连续换行符缩减为 2 个 (保留段落结构)
    text = re.sub(r'\n{3,}', '\n\n', text)

    # 4. 去除每行首尾的空白字符
    lines = [line.strip() for line in text.split('\n')]

    # 5. 过滤掉纯空白行，但保留段落间的单空行
    cleaned_lines = [line for line in lines if line]

    return '\n'.join(cleaned_lines).strip()


def deduplicate_documents(docs: List[Document], threshold: float = 0.0) -> List[Document]:
    """
    对检索到的文档列表进行去重。
    在 Multi-Query RAG 中，不同的 Query 极易召回相同的 Chunk。
    此函数基于文档内容的 MD5 哈希进行去重，若内容相同，则保留元数据中 score 最高的那个。

    Args:
        docs: 待去重的 Document 列表
        threshold: (预留) 未来可接入基于 Embedding 的语义去重阈值

    Returns:
        去重后的 Document 列表
    """
    if not docs:
        return []

    seen_hashes: Dict[str, Document] = {}

    for doc in docs:
        # 清洗文本后计算哈希，确保格式微调不影响去重判断
        cleaned_content = clean_text(doc.page_content)
        content_hash = hashlib.md5(cleaned_content.encode('utf-8')).hexdigest()

        if content_hash in seen_hashes:
            # 如果已存在，比较 metadata 中的 score (如果有)，保留分数更高的
            existing_doc = seen_hashes[content_hash]
            current_score = doc.metadata.get('score', 0.0)
            existing_score = existing_doc.metadata.get('score', 0.0)

            if current_score > existing_score:
                # 更新为分数更高的文档，并恢复清洗后的文本
                doc.page_content = cleaned_content
                seen_hashes[content_hash] = doc
        else:
            # 首次见到，记录并清洗文本
            doc.page_content = cleaned_content
            seen_hashes[content_hash] = doc

    # 按照 score 降序排列 (假设 Reranker 或 VectorDB 已经打分)
    # 如果没有 score，则默认为 0，保持原有相对顺序
    return sorted(
        list(seen_hashes.values()),
        key=lambda x: x.metadata.get('score', 0.0),
        reverse=True
    )