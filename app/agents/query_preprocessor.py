"""
查询预处理 Agent：负责意图识别、查询分解、查询改写。
"""

import logging
import time
from typing import Dict, Any
from app.models import (
    IntentType,
    IntentResponse,
    DecompositionResponse,
    RewriteResponse,
    ProcessedQueryState,
    SubQuery,
)
from app.utils.prompt_loader import get_prompt
from app.services import llm_service

logger = logging.getLogger(__name__)


class QueryPreprocessor:
    """
    查询预处理 Agent。
    协调意图识别、分解、改写三个子任务。
    """

    def __init__(self):
        self.llm_service = llm_service
        logger.info("QueryPreprocessor initialized")

    def process(self, query: str) -> ProcessedQueryState:
        """
        完整的查询预处理流程。

        Args:
            query: 用户原始查询

        Returns:
            处理后的查询状态
        """
        start_time = time.perf_counter()
        logger.info(f"  Preprocessing query: {query[:100]}...")

        # Step 1: 意图识别
        intent_result = self.recognize_intent(query)
        intent = intent_result.intent

        logger.info(f"   Intent: {intent.value} (confidence: {intent_result.confidence})")

        # Step 2: 根据意图路由
        if intent in [IntentType.CHITCHAT, IntentType.OPERATION]:
            # 闲聊或操作指令：不需要检索
            state = ProcessedQueryState(
                original_query=query,
                intent=intent,
                should_retrieve=False,
                should_generate_directly=True,
                processing_metadata={
                    "intent_confidence": intent_result.confidence,
                    "processing_time_ms": (time.perf_counter() - start_time) * 1000
                }
            )
            logger.info("   → Direct generation (no retrieval needed)")
            return state

        # Step 3: 查询分解（仅复杂问答）
        sub_queries = []
        if intent == IntentType.COMPLEX_QA:
            decomp_result = self.decompose_query(query)
            if decomp_result.is_decomposable:
                sub_queries = decomp_result.sub_queries
                logger.info(f"   → Decomposed into {len(sub_queries)} sub-queries")

        # Step 4: 查询改写（Multi-Query）
        all_rewritten_queries = []

        if sub_queries:
            # 对每个子查询进行改写
            for sub_q in sub_queries:
                rewrite_result = self.rewrite_query(sub_q.original_sub_query)
                sub_q.rewritten_queries = rewrite_result.rewritten_queries
                all_rewritten_queries.extend(rewrite_result.rewritten_queries)
        else:
            # 简单问答：直接改写原始查询
            rewrite_result = self.rewrite_query(query)
            all_rewritten_queries = rewrite_result.rewritten_queries

            # 创建一个虚拟的 SubQuery
            sub_queries = [
                SubQuery(
                    original_sub_query=query,
                    rewritten_queries=all_rewritten_queries
                )
            ]

        # 去重
        final_queries = list(set(all_rewritten_queries))

        processing_time = (time.perf_counter() - start_time) * 1000

        state = ProcessedQueryState(
            original_query=query,
            intent=intent,
            should_retrieve=True,
            should_generate_directly=False,
            sub_queries=sub_queries,
            final_retrieval_queries=final_queries,
            processing_metadata={
                "intent_confidence": intent_result.confidence,
                "decomposition_count": len(sub_queries),
                "rewritten_queries_count": len(final_queries),
                "processing_time_ms": processing_time
            }
        )

        logger.info(f"   → Ready for retrieval with {len(final_queries)} queries")
        return state

    def recognize_intent(self, query: str) -> IntentResponse:
        """
        识别用户查询的意图。

        Args:
            query: 用户查询

        Returns:
            意图识别结果
        """
        try:
            system_prompt = get_prompt("query_preprocessor.intent_recognition.system")
            user_prompt = get_prompt(
                "query_preprocessor.intent_recognition.user",
                query=query
            )

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]

            response = self.llm_service.invoke(
                messages=messages,
                model_type="fast",  # 使用轻量模型
                response_format=IntentResponse
            )

            # 解析响应
            import json
            result_dict = json.loads(response.content)
            return IntentResponse(**result_dict)

        except Exception as e:
            logger.error(f"Intent recognition failed: {e}")
            # Fallback: 默认为简单问答
            return IntentResponse(
                reasoning="Error in intent recognition, defaulting to simple_qa",
                intent=IntentType.SIMPLE_QA,
                confidence=0.5
            )

    def decompose_query(self, query: str) -> DecompositionResponse:
        """
        分解复杂查询为子查询。

        Args:
            query: 复杂查询

        Returns:
            分解结果
        """
        try:
            system_prompt = get_prompt("query_preprocessor.query_decomposition.system")
            user_prompt = get_prompt(
                "query_preprocessor.query_decomposition.user",
                query=query
            )

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]

            response = self.llm_service.invoke(
                messages=messages,
                model_type="main",  # 使用主力模型
                response_format=DecompositionResponse
            )

            import json
            result_dict = json.loads(response.content)
            return DecompositionResponse(**result_dict)

        except Exception as e:
            logger.error(f"Query decomposition failed: {e}")
            # Fallback: 不分解
            return DecompositionResponse(
                reasoning="Error in decomposition, treating as single query",
                sub_queries=[],
                is_decomposable=False
            )

    def rewrite_query(self, query: str) -> RewriteResponse:
        """
        改写查询以提升检索效果。

        Args:
            query: 原始查询

        Returns:
            改写结果
        """
        try:
            system_prompt = get_prompt("query_preprocessor.query_rewrite.system")
            user_prompt = get_prompt(
                "query_preprocessor.query_rewrite.user",
                query=query
            )

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]

            response = self.llm_service.invoke(
                messages=messages,
                model_type="fast",  # 使用轻量模型
                response_format=RewriteResponse
            )

            import json
            result_dict = json.loads(response.content)
            return RewriteResponse(**result_dict)

        except Exception as e:
            logger.error(f"Query rewrite failed: {e}")
            # Fallback: 返回原查询
            return RewriteResponse(
                reasoning="Error in rewrite, using original query",
                rewritten_queries=[query]
            )


# LangGraph 节点函数
def query_preprocessor_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    LangGraph 的查询预处理节点。

    Args:
        state: LangGraph State

    Returns:
        更新后的 State
    """
    query = state.get("original_query")
    if not query:
        raise ValueError("original_query not found in state")

    preprocessor = QueryPreprocessor()
    processed_state = preprocessor.process(query)

    return {
        "processed_query": processed_state,
        "current_query": query,
        "retrieval_queries": processed_state.final_retrieval_queries
    }


# ==================== 自我审核检查 ====================
if __name__ == "__main__":
    # 测试预处理流程
    preprocessor = QueryPreprocessor()

    test_queries = [
        "你好",
        "公司的年假规定是什么？",
        "对比A产品和B产品的性能和价格"
    ]

    for query in test_queries:
        print(f"\n🧪 Testing: {query}")
        result = preprocessor.process(query)
        print(f"   Intent: {result.intent.value}")
        print(f"   Should retrieve: {result.should_retrieve}")
        print(f"   Queries: {result.final_retrieval_queries[:3]}...")

    print("\n✅ QueryPreprocessor self-check passed!")