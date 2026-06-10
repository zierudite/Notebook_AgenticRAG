# rag/retrievers/base_retriever.py
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
from langchain_core.documents import Document


class BaseRetriever(ABC):
    """
    检索器抽象基类

    核心原则：
    1. 无状态（Stateless）：不保存任何请求级别的状态（如 user_id）。
    2. 单一职责：只定义检索接口，不关心日志、过滤等具体实现。
    3. 依赖倒置：通过 filter 字典传递过滤条件，解耦具体数据库的实现。
    4. 异步优先：所有检索方法必须是异步的，避免阻塞事件循环。
    """

    @abstractmethod
    async def retrieve(
            self,
            query: str,
            k: int = 5,
            filters: Optional[Dict[str, Any]] = None  # ✅ 修复：改为 filters，避免 shadow 内置函数
    ) -> List[Document]:
        """
        核心检索接口

        Args:
            query: 用户的查询文本
            k: 期望返回的文档数量 (Top-K)。默认 5。
            filters: 向量数据库的过滤条件字典。
                     例如: 
                     - {"user_id": "123"}
                     - {"$and": [{"user_id": "123"}, {"file_type": "pdf"}]}
                     - {"file_md5": {"$in": ["md5_1", "md5_2"]}}

                     由调用方（Service层）负责组装，Retriever 只负责透传给底层数据库。
                     如果为 None，则不进行任何过滤。

        Returns:
            List[Document]: 检索到的文档列表，按相关性降序排列。
                           每个 Document 包含 page_content 和 metadata。

        Raises:
            ValueError: 如果 query 为空或 k <= 0
            ConnectionError: 如果向量数据库连接失败
            TimeoutError: 如果检索超时

        Example:
            # >>> retriever = HybridRetriever(...)
            # >>> docs = await retriever.retrieve(
            # ...     query="什么是RAG？",
            # ...     k=5,
            # ...     filters={"user_id": "user_123"}
            # ... )
            # >>> print(f"检索到 {len(docs)} 个文档")
        """
        pass

    # ================= 可选的扩展方法 =================
    # 如果你的系统需要动态添加/删除文档，可以取消以下注释

    # @abstractmethod
    # async def add_documents(self, documents: List[Document]) -> None:
    #     """
    #     批量添加文档到检索器
    #     
    #     Args:
    #         documents: 要添加的文档列表
    #     """
    #     pass

    # @abstractmethod
    # async def delete(self, filters: Dict[str, Any]) -> None:
    #     """
    #     根据过滤条件删除文档
    #     
    #     Args:
    #         filters: 删除条件，如 {"user_id": "123", "file_md5": "xxx"}
    #     """
    #     pass