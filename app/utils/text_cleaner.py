"""
提供文本清洗和文档去重的纯函数工具。
"""
import logging
import re
import hashlib
from typing import List, Dict, Any, Literal
from langchain_core.documents import Document

try:
    from datasketch import MinHash, MinHashLSH

    MINHASH_AVAILABLE = True
except ImportError:
    MINHASH_AVAILABLE = False
    logging.warning("datasketch not installed. MinHash deduplication will fallback to exact match.")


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


def deduplicate_documents(
        docs: List[Document],
        strategy: Literal["exact", "fuzzy", "hybrid"] = "hybrid",
        jaccard_threshold: float = 0.85,
        num_perm: int = 128
) -> List[Document]:
    """
    对检索到的文档列表进行去重。

    Args:
        docs: 待去重的 Document 列表
        strategy: 去重策略
            - exact: 仅 MD5 精确去重 (最快，仅去除完全相同的 chunk)
            - fuzzy: 仅 MinHash 模糊去重 (去除高度相似但表述微调的 chunk)
            - hybrid: 混合策略 (先 MD5 后 MinHash，推荐)
        jaccard_threshold: MinHash 的 Jaccard 相似度阈值 (0.0-1.0)，越高要求越严格
        num_perm: MinHash 排列数，越大越准确但越慢 (默认 128)

    Returns:
        去重后的 Document 列表
    """
    if not docs:
        return []

    logging.debug(f"Starting deduplication for {len(docs)} documents using strategy: {strategy}")

    # Step 1: 精确去重 (MD5)
    if strategy in ["exact", "hybrid"]:
        docs = _exact_deduplicate(docs)

    # Step 2: 模糊去重 (MinHash)
    if strategy in ["fuzzy", "hybrid"] and len(docs) > 1:
        if not MINHASH_AVAILABLE:
            logging.warning("datasketch is missing. Skipping fuzzy deduplication.")
        else:
            docs = _minhash_deduplicate(docs, jaccard_threshold, num_perm)

    return _sort_by_score(docs)


def _exact_deduplicate(docs: List[Document]) -> List[Document]:
    """基于 MD5 的精确去重"""
    seen_hashes: Dict[str, Document] = {}

    for doc in docs:
        # 清洗后计算哈希，确保格式微调不影响判断
        cleaned_content = clean_text(doc.page_content)
        content_hash = hashlib.md5(cleaned_content.encode('utf-8')).hexdigest()

        if content_hash in seen_hashes:
            existing_doc = seen_hashes[content_hash]
            current_score = doc.metadata.get('score', 0.0)
            existing_score = existing_doc.metadata.get('score', 0.0)

            if current_score > existing_score:
                doc.page_content = cleaned_content
                seen_hashes[content_hash] = doc
        else:
            doc.page_content = cleaned_content
            seen_hashes[content_hash] = doc

    return list(seen_hashes.values())


def _minhash_deduplicate(
        docs: List[Document],
        threshold: float,
        num_perm: int
) -> List[Document]:
    """
    基于 MinHash 的模糊去重。
    针对 RAG 召回量（通常 < 50）进行了优化，直接两两计算比 LSH 索引更快。
    """
    if len(docs) <= 1:
        return docs

    # 1. 为所有文档生成 MinHash 签名
    minhashes = [_create_minhash(doc.page_content, num_perm) for doc in docs]

    # 2. 标记需要保留的文档索引
    keep_indices = set(range(len(docs)))

    # 3. 两两比较 (对于小规模列表 O(N^2) 极快)
    for i in range(len(docs)):
        if i not in keep_indices:
            continue

        for j in range(i + 1, len(docs)):
            if j not in keep_indices:
                continue

            # 计算 Jaccard 相似度
            similarity = minhashes[i].jaccard(minhashes[j])

            if similarity >= threshold:
                # 高度相似，保留分数更高的
                score_i = docs[i].metadata.get('score', 0.0)
                score_j = docs[j].metadata.get('score', 0.0)

                if score_i >= score_j:
                    keep_indices.discard(j)
                else:
                    keep_indices.discard(i)
                    break  # i 已被丢弃，跳出内层循环

    return [docs[i] for i in sorted(keep_indices)]


def _create_minhash(text: str, num_perm: int) -> MinHash:
    """为文本创建 MinHash 签名 (使用字符级 3-gram)"""
    mh = MinHash(num_perm=num_perm)

    # 清理并转小写，提升跨大小写/标点的鲁棒性
    text = re.sub(r'[^\w\s]', '', text.lower())

    # 提取字符级 3-gram (shingles)
    shingles = [text[i:i + 3] for i in range(len(text) - 2)]

    # 如果文本太短，fallback 到单字符
    if not shingles:
        shingles = list(text)

    for shingle in shingles:
        mh.update(shingle.encode('utf8'))

    return mh


def _sort_by_score(docs: List[Document]) -> List[Document]:
    """按 score 降序排列"""
    return sorted(
        docs,
        key=lambda x: x.metadata.get('score', 0.0),
        reverse=True
    )
