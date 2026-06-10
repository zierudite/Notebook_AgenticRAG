"""
Agentic RAG 协调器

替代原来 RAGService 中的硬编码线性流程，
实现动态决策、反思循环、多工具路由
"""

import asyncio
from typing import Any, Optional, List, Dict
from dataclasses import dataclass, field
from enum import Enum
from loguru import logger


class AgentState(str, Enum):
    ANALYZING = "analyzing"
    RETRIEVING = "retrieving"
    REFLECTING = "reflecting"
    GENERATING = "generating"
    DONE = "done"


@dataclass
class AgentContext:
    query: str
    user_id: str
    analysis: Optional[Any] = None
    retrieved_docs: List[Dict] = field(default_factory=list)
    reflection: Optional[Any] = None
    final_answer: Optional[str] = None
    state: AgentState = AgentState.ANALYZING
    retry_count: int = 0
    trace: List[Dict] = field(default_factory=list)

    def log(self, step: str, detail: str):
        self.trace.append({"step": step, "detail": detail})
        logger.debug(f"[Orchestrator] {step}: {detail}")


class AgenticOrchestrator:
    """
    核心 Agentic RAG 循环：

    分析(Analyze) → 检索(Retrieve) → 反思(Reflect) → 生成(Generate)
                                       ↑______________|
                                       (质量不足时重试)
    """

    def __init__(
        self,
        llm: Any,
        query_analyzer: Any,        # QueryAnalyzer 实例
        reflection_agent: Any,      # ReflectionAgent 实例
        tools: Dict[str, Any],      # {"knowledge": KnowledgeTool, "web": WebTool}
        max_retries: int = 2,
        reflection_threshold: float = 0.7,
    ):
        self.llm = llm
        self.query_analyzer = query_analyzer
        self.reflection_agent = reflection_agent
        self.tools = tools
        self.max_retries = max_retries
        self.reflection_threshold = reflection_threshold

    async def run(
        self,
        query: str,
        user_id: str,
        chat_history: Optional[List[dict]] = None,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        ctx = AgentContext(query=query, user_id=user_id)

        # ── Step 1: 查询分析 ──
        ctx.state = AgentState.ANALYZING
        ctx.analysis = await self.query_analyzer.analyze(
            query, chat_history=chat_history, user_id=user_id
        )
        ctx.log("analyze", f"intent={ctx.analysis.intent.value}, strategy={ctx.analysis.strategy.value}")

        # ── 意图路由 ──
        from rag.agents.query_analyzer import QueryIntent

        if ctx.analysis.intent == QueryIntent.CHITCHAT:
            answer = await self._generate_chitchat(query)
            return self._build_result(answer, [], ctx)

        if ctx.analysis.intent == QueryIntent.CLARIFY:
            return self._build_result(
                ctx.analysis.clarification_question or "能否请您详细描述一下？", [], ctx
            )

        # ── Step 2+: 检索-反思循环 ──
        while ctx.retry_count <= self.max_retries:
            # 检索
            ctx.state = AgentState.RETRIEVING
            ctx.retrieved_docs = await self._retrieve(ctx, top_k)
            ctx.log("retrieve", f"获取 {len(ctx.retrieved_docs)} 个文档")

            # 反思
            ctx.state = AgentState.REFLECTING
            ctx.reflection = await self.reflection_agent.evaluate(
                query=ctx.analysis.rewritten_queries[0] if ctx.analysis.rewritten_queries else query,
                documents=ctx.retrieved_docs,
            )
            ctx.log("reflect", f"score={ctx.reflection.overall_score:.2f}")

            if ctx.reflection.overall_score >= self.reflection_threshold:
                break

            # 质量不足 → 调整策略重试
            ctx.retry_count += 1
            ctx.log("retry", f"第{ctx.retry_count}次，调整策略")
            await self._adjust_strategy(ctx)

        # ── 生成回答 ──
        ctx.state = AgentState.GENERATING
        answer = await self._generate_answer(ctx)
        ctx.state = AgentState.DONE

        return self._build_result(answer, ctx.retrieved_docs, ctx)

    async def _retrieve(self, ctx: AgentContext, top_k: int) -> List[Dict]:
        """根据策略选择工具执行检索"""
        analysis = ctx.analysis
        search_query = (
            analysis.rewritten_queries[0]
            if analysis.rewritten_queries else ctx.query
        )

        # 子问题分解场景
        if analysis.sub_questions:
            tasks = [self._search(sq, ctx, top_k) for sq in analysis.sub_questions]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            merged, seen = [], set()
            for docs in results:
                if isinstance(docs, Exception):
                    continue
                for doc in docs:
                    doc_id = doc.get("metadata", {}).get("chunk_id", hash(doc.get("content", "")))
                    if doc_id not in seen:
                        seen.add(doc_id)
                        merged.append(doc)
            return merged

        # 多路改写场景
        if len(analysis.rewritten_queries) > 1:
            tasks = [self._search(q, ctx, top_k) for q in analysis.rewritten_queries]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            merged, seen = [], set()
            for docs in results:
                if isinstance(docs, Exception):
                    continue
                for doc in docs:
                    doc_id = doc.get("metadata", {}).get("chunk_id", hash(doc.get("content", "")))
                    if doc_id not in seen:
                        seen.add(doc_id)
                        merged.append(doc)
            return merged

        # 单次检索
        return await self._search(search_query, ctx, top_k)

    async def _search(self, query: str, ctx: AgentContext, top_k: int) -> List[Dict]:
        """调用具体工具检索"""
        # 优先知识库 → 不足时补充网络搜索
        if "knowledge" in self.tools:
            docs = await self.tools["knowledge"].search(
                query, user_id=ctx.user_id, top_k=top_k
            )
            if docs:
                return docs

        if "web" in self.tools:
            return await self.tools["web"].search(query, top_k=top_k)

        return []

    async def _adjust_strategy(self, ctx: AgentContext):
        """反思后策略升级"""
        from rag.agents.query_analyzer import RetrievalStrategy
        analysis = ctx.analysis

        if analysis.strategy == RetrievalStrategy.SINGLE_QUERY:
            analysis.strategy = RetrievalStrategy.MULTI_QUERY
            ctx.log("adjust", "升级 → MULTI_QUERY")
        elif analysis.strategy == RetrievalStrategy.MULTI_QUERY:
            analysis.strategy = RetrievalStrategy.DECOMPOSE
            if not analysis.sub_questions:
                decomposer = self.query_analyzer
                result = await decomposer._decompose_query(ctx.query)
                analysis.sub_questions = result.sub_questions
            ctx.log("adjust", "升级 → DECOMPOSE")
        else:
            ctx.log("adjust", "尝试网络搜索补充")

    async def _generate_chitchat(self, query: str) -> str:
        from langchain_core.prompts import ChatPromptTemplate
        prompt = ChatPromptTemplate.from_messages([
            ("system", "你是友好的AI助手，请自然地回应用户的闲聊。"),
            ("human", "{query}")
        ])
        chain = prompt | self.llm
        resp = await chain.ainvoke({"query": query})
        return resp.content

    async def _generate_answer(self, ctx: AgentContext) -> str:
        from langchain_core.prompts import ChatPromptTemplate
        docs_text = "\n\n".join([
            f"[{i+1}] {doc.get('content', '')}"
            for i, doc in enumerate(ctx.retrieved_docs[:10])
        ])
        prompt = ChatPromptTemplate.from_messages([
            ("system", f"""你是专业的知识库助手。基于参考资料回答问题。
规则：1.优先使用参考资料 2.无相关信息则明确告知 3.用[1][2]标注来源

参考资料：
{docs_text}"""),
            ("human", "{query}")
        ])
        chain = prompt | self.llm
        resp = await chain.ainvoke({"query": ctx.query})
        return resp.content

    def _build_result(self, answer: str, docs: List[Dict], ctx: AgentContext) -> Dict:
        sources = [
            {
                "index": i + 1,
                "filename": d.get("metadata", {}).get("file_name", "未知"),
                "page": d.get("metadata", {}).get("page_number", 0),
                "score": d.get("metadata", {}).get("rerank_score", d.get("score", 0.0)),
            }
            for i, d in enumerate(docs[:10])
        ]
        return {
            "answer": answer,
            "sources": sources,
            "is_fallback": not docs,
            "trace": ctx.trace,
            "retry_count": ctx.retry_count,
        }
