from typing import List, Optional, Dict, Any
from datetime import datetime
from langchain_core.documents import Document
from loguru import logger

from rag.retrievers.base_retriever import BaseRetriever


class EmptyRetriever(BaseRetriever):
    """
    空检索器（降级方案 / Null Object Pattern）

    使用场景：
    1. 向量数据库未初始化或连接失败
    2. 用户没有任何上传的文档
    3. 系统过载，需要快速返回空结果以保护系统
    4. 测试环境不需要真实检索
    5. 功能灰度发布时的临时降级

    特点：
    - 永远返回空列表或友好提示
    - 零开销，不消耗任何资源
    - 线程安全，无状态设计
    """

    def __init__(self, fallback_message: Optional[str] = None, log_calls: bool = False):
        """
        Args:
            fallback_message: 降级提示消息。
                            如果为 None，返回空列表。
                            如果设置了，返回包含该消息的 Document。
            log_calls: 是否记录每次调用（用于监控和统计）
        """
        self.fallback_message = fallback_message
        self.log_calls = log_calls
        self._call_count = 0  # 调用计数器（用于监控）

    async def retrieve(
            self,
            query: str,
            k: int = 5,
            filters: Optional[Dict[str, Any]] = None  # ✅ 修复：改为 filters
    ) -> List[Document]:
        """
        实现基类接口，返回空结果或降级提示

        Args:
            query: 用户查询
            k: 期望返回数量（被忽略）
            filters: 过滤条件（被忽略）

        Returns:
            空列表或包含降级消息的 Document 列表
        """
        # 增加调用计数
        self._call_count += 1

        # 记录日志（如果启用）
        if self.log_calls:
            logger.debug(
                f"🔇 [EmptyRetriever] 第 {self._call_count} 次调用: "
                f"query='{query[:50]}...', k={k}"
            )

        # 如果没有设置降级消息，直接返回空列表（最快路径）
        if not self.fallback_message:
            return []

        # 提取 user_id（如果有）
        user_id = None
        if filters and isinstance(filters, dict):
            user_id = filters.get('user_id')

        # 返回系统级的 Document
        logger.info(
            f"⚠️ [EmptyRetriever] 返回降级提示: "
            f"user={user_id}, query='{query[:30]}...'"
        )

        return [
            Document(
                page_content=self.fallback_message,
                metadata={
                    'source': 'system',
                    'is_fallback': True,
                    'chunk_id': 'fallback_001',
                    'user_id': user_id,
                    'timestamp': datetime.utcnow().isoformat(),
                    'reason': 'retriever_unavailable'
                }
            )
        ]

    def is_available(self) -> bool:
        """
        检查检索器是否可用

        Returns:
            False（空检索器永远不可用）
        """
        return False

    def get_stats(self) -> Dict[str, Any]:
        """
        获取调用统计信息（用于监控）

        Returns:
            包含调用次数的字典
        """
        return {
            'type': 'EmptyRetriever',
            'call_count': self._call_count,
            'fallback_enabled': self.fallback_message is not None
        }

    def reset_stats(self):
        """重置统计信息"""
        self._call_count = 0