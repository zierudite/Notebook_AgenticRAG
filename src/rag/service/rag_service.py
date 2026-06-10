import asyncio
from typing import List, Dict, Any, Optional, AsyncGenerator
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from loguru import logger

from rag.core.md5_store import MD5Store
from rag.retrievers.base_retriever import BaseRetriever


class RAGService:
    """
    RAG 核心问答服务
    负责完整的检索增强生成流程：检索 → (可选)重排序 → Prompt 构造 → LLM 生成
    """

    def __init__(
            self,
            retriever: BaseRetriever,
            llm: Any,  # BaseChatModel 实例
            md5_store: MD5Store,
            system_prompt: Optional[str] = None,
            top_k: int = 5,
            max_context_length: int = 15000  # 约 8k tokens
    ):
        """
        Args:
            retriever: 检索器实例（HybridRetriever，已包含 Reranker）
            llm: 大语言模型实例
            md5_store: 元数据存储（用于前置检查）
            system_prompt: 系统提示词模板
            top_k: 检索返回的文档数量
            max_context_length: 最大上下文长度（字符数）
        """
        self.retriever = retriever
        self.llm = llm
        self.md5_store = md5_store

        # 默认 Prompt 模板
        self.system_prompt = system_prompt or """你是一个专业的知识库助手。请根据以下提供的参考资料回答用户的问题。

要求：
1. 只基于提供的参考资料回答，不要编造信息。
2. 如果参考资料中没有相关信息，请明确告知用户"知识库中未找到相关信息"。
3. 回答时请标注引用来源（如：[1]、[2]）。
4. 保持回答简洁、准确、专业。

参考资料：
{context}"""

        # 🌟 预构建 Prompt 模板，避免每次请求重复构建
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", self.system_prompt),
            ("human", "用户问题：{question}")
        ])

        self.top_k = top_k
        self.max_context_length = max_context_length

    async def answer(
            self,
            user_id: str,
            query: str,
            top_k: Optional[int] = None,
            include_sources: bool = True
    ) -> Dict[str, Any]:
        """
        完整的 RAG 问答流程（同步返回）

        Args:
            user_id: 用户ID
            query: 用户问题
            top_k: 检索数量
            include_sources: 是否返回引用来源

        Returns:
            {
                "answer": "生成的答案",
                "sources": [...],  # 引用来源
                "is_fallback": False
            }
        """
        k = top_k or self.top_k

        try:
            # 1. 前置检查：用户是否有知识库
            user_docs = await self.md5_store.get_user_documents(user_id)
            if not user_docs:
                return {
                    "answer": "您的知识库暂无文档，请先上传相关资料。",
                    "sources": [],
                    "is_fallback": True
                }

            # 2. 检索相关文档（Retriever 内部已包含 Reranker）
            logger.info(f"🔍 开始检索：user={user_id}, query='{query[:50]}...'")
            retrieved_docs = await self.retriever.retrieve(
                query=query,
                k=k,
                filters={"user_id": user_id}
            )

            if not retrieved_docs:
                return {
                    "answer": "知识库中未找到与您的问题相关的资料。",
                    "sources": [],
                    "is_fallback": True
                }

            logger.info(f"✅ 检索完成：召回 {len(retrieved_docs)} 个文档")

            # 3. 构造上下文
            context, sources = self._build_context(retrieved_docs)

            # 4. 调用 LLM 生成答案
            answer = await self._generate_answer(query, context)

            # 5. 组装返回结果
            result = {
                "answer": answer,
                "sources": sources if include_sources else [],
                "is_fallback": False
            }

            logger.info(f"✅ RAG 问答完成：answer_length={len(answer)}")
            return result

        except Exception as e:
            logger.exception(f"❌ RAG 问答失败：user={user_id}, query='{query[:50]}...'")
            return {
                "answer": f"抱歉，处理您的问题时出现了错误：{str(e)}",
                "sources": [],
                "is_fallback": True
            }

    async def answer_stream(
            self,
            user_id: str,
            query: str,
            top_k: Optional[int] = None
    ) -> AsyncGenerator[str, None]:
        """
        流式 RAG 问答（SSE 输出）

        Yields:
            逐字生成的答案片段
        """
        k = top_k or self.top_k

        try:
            # 1. 前置检查
            user_docs = await self.md5_store.get_user_documents(user_id)
            if not user_docs:
                yield "您的知识库暂无文档，请先上传相关资料。"
                return

            # 2. 检索
            retrieved_docs = await self.retriever.retrieve(
                query=query,
                k=k,
                filters={"user_id": user_id}
            )

            if not retrieved_docs:
                yield "知识库中未找到与您的问题相关的资料。"
                return

            # 3. 构造上下文
            context, _ = self._build_context(retrieved_docs)

            # 4. 流式调用 LLM
            chain = self.prompt_template | self.llm

            async for chunk in chain.astream({
                "context": context,
                "question": query
            }):
                if hasattr(chunk, 'content'):
                    yield chunk.content
                else:
                    yield str(chunk)

        except Exception as e:
            logger.exception(f"❌ 流式 RAG 问答失败")
            yield f"抱歉，处理您的问题时出现了错误：{str(e)}"

    def _build_context(
            self,
            documents: List[Document]
    ) -> tuple[str, List[Dict[str, Any]]]:
        """
        将检索到的文档构造为 LLM 上下文

        Args:
            documents: 检索到的文档列表

        Returns:
            (context_text, sources)
        """
        context_parts = []
        sources = []

        for idx, doc in enumerate(documents, 1):
            context_parts.append(f"[{idx}] {doc.page_content}")

            metadata = doc.metadata
            sources.append({
                "index": idx,
                "filename": metadata.get('file_name', metadata.get('filename', '未知文件')),
                "page": metadata.get('page_number', metadata.get('page', 0)),
                "score": metadata.get('rerank_score', metadata.get('rrf_score', 0.0))
            })

        # 拼接上下文，并限制长度
        context = "\n\n".join(context_parts)
        if len(context) > self.max_context_length:
            context = context[:self.max_context_length] + "\n\n...（上下文已截断）"

        return context, sources

    async def _generate_answer(self, query: str, context: str) -> str:
        """
        调用 LLM 生成答案

        Args:
            query: 用户问题
            context: 检索到的上下文

        Returns:
            生成的答案文本
        """
        chain = self.prompt_template | self.llm

        response = await chain.ainvoke({
            "context": context,
            "question": query
        })

        return response.content if hasattr(response, 'content') else str(response)