"""
查询预处理相关的 Pydantic 数据模型。
包含：意图识别、查询分解、查询改写等 Agent 决策模型。
"""

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class IntentType(str, Enum):
    """
    用户意图分类。
    用于路由决策，决定是否需要走 RAG 流程。
    """
    CHITCHAT = "chitchat"  # 闲聊、问候
    SIMPLE_QA = "simple_qa"  # 简单问答（单跳检索）
    COMPLEX_QA = "complex_qa"  # 复杂问答（多跳、对比、推理）
    OPERATION = "operation"  # 操作指令（如"写邮件"、"总结"）
    UNKNOWN = "unknown"  # 未知意图


class IntentResponse(BaseModel):
    """
    意图识别的 LLM 输出结构。
    用于 QueryPreprocessor 的意图识别节点。
    """
    reasoning: str = Field(
        ...,
        description="简短的分析推理过程，说明为什么归为此类",
        min_length=10
    )
    intent: IntentType = Field(
        ...,
        description="最终判定的意图类别"
    )
    confidence: float = Field(
        default=1.0,
        description="置信度分数（0-1）",
        ge=0.0,
        le=1.0
    )

    class Config:
        json_schema_extra = {
            "example": {
                "reasoning": "用户询问公司年假政策，这是一个明确的事实性问题，只需要检索单一知识点即可回答。",
                "intent": "simple_qa",
                "confidence": 0.95
            }
        }


class SubQuery(BaseModel):
    """
    分解后的子查询模型。
    用于 Complex QA 场景，将复杂问题拆解为多个简单问题。
    """
    original_sub_query: str = Field(
        ...,
        description="分解后的子问题原文",
        min_length=1
    )
    rewritten_queries: List[str] = Field(
        default_factory=list,
        description="该子问题改写后的多个检索 Query（Multi-Query 策略）"
    )
    dependencies: List[str] = Field(
        default_factory=list,
        description="依赖的其他子问题 ID（用于有向分解）"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "original_sub_query": "公司的年假天数是多少？",
                "rewritten_queries": [
                    "年假 天数 规定",
                    "employee annual leave days policy",
                    "休假制度 具体天数"
                ],
                "dependencies": []
            }
        }


class DecompositionResponse(BaseModel):
    """
    查询分解的 LLM 输出结构。
    用于 Complex QA 场景的问题拆解。
    """
    reasoning: str = Field(
        ...,
        description="分析原问题为什么复杂，以及分解的逻辑"
    )
    sub_queries: List[SubQuery] = Field(
        ...,
        description="分解后的独立子问题列表，每个子问题应表述完整且可独立检索",
        min_items=1
    )
    is_decomposable: bool = Field(
        default=True,
        description="是否真的需要分解（有时 LLM 会误判）"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "reasoning": "原问题包含两个对比维度（性能和价格）和两个对象（A产品和B产品），需要分别检索后综合对比。",
                "sub_queries": [
                    {
                        "original_sub_query": "A产品的性能指标有哪些？",
                        "rewritten_queries": ["A产品 性能 参数", "A product performance specs"],
                        "dependencies": []
                    },
                    {
                        "original_sub_query": "B产品的性能指标有哪些？",
                        "rewritten_queries": ["B产品 性能 参数", "B product performance specs"],
                        "dependencies": []
                    },
                    {
                        "original_sub_query": "A产品和B产品的价格对比",
                        "rewritten_queries": ["A产品 B产品 价格 对比", "pricing comparison A vs B"],
                        "dependencies": ["sub_query_1", "sub_query_2"]
                    }
                ],
                "is_decomposable": True
            }
        }


class RewriteResponse(BaseModel):
    """
    查询改写的 LLM 输出结构。
    用于 Multi-Query 策略，生成多个视角的检索 Query。
    """
    reasoning: str = Field(
        ...,
        description="分析原查询的检索痛点，说明改写的策略"
    )
    rewritten_queries: List[str] = Field(
        ...,
        description="改写后的查询列表，建议提供 3-5 个不同视角的表述以提高召回率",
        min_items=1,
        max_items=10
    )

    class Config:
        json_schema_extra = {
            "example": {
                "reasoning": "原查询'年假'过于简短，可能召回率低。通过同义词替换、中英文混合、专业术语扩展来提升覆盖。",
                "rewritten_queries": [
                    "年假 休假 天数 规定",
                    "annual leave policy days",
                    "员工 带薪年休假 制度",
                    "vacation entitlement"
                ]
            }
        }


class ProcessedQueryState(BaseModel):
    """
    查询预处理后的统一状态。
    这是 QueryPreprocessor 的最终输出，将传递给 LangGraph 的下游节点。
    """
    original_query: str = Field(..., description="用户原始输入")
    intent: IntentType = Field(..., description="识别出的意图")

    # 路由决策
    should_retrieve: bool = Field(
        ...,
        description="是否需要走 RAG 检索流程（chitchat 和 operation 为 False）"
    )
    should_generate_directly: bool = Field(
        default=False,
        description="是否直接由 LLM 生成答案（不检索）"
    )

    # 分解结果（仅 Complex QA）
    sub_queries: List[SubQuery] = Field(
        default_factory=list,
        description="处理后的子问题及改写 Query 列表"
    )

    # 最终检索 Query 列表（去重后）
    final_retrieval_queries: List[str] = Field(
        default_factory=list,
        description="扁平化后的最终用于向量检索的 Query 列表（已去重）"
    )

    # 元数据
    processing_metadata: dict = Field(
        default_factory=dict,
        description="处理过程的元数据（如耗时、使用的模型等）"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "original_query": "对比A产品和B产品的性能和价格",
                "intent": "complex_qa",
                "should_retrieve": True,
                "should_generate_directly": False,
                "sub_queries": [
                    {
                        "original_sub_query": "A产品的性能指标",
                        "rewritten_queries": ["A产品 性能", "A product performance"]
                    },
                    {
                        "original_sub_query": "B产品的性能指标",
                        "rewritten_queries": ["B产品 性能", "B product performance"]
                    }
                ],
                "final_retrieval_queries": [
                    "A产品 性能 参数",
                    "A product performance specs",
                    "B产品 性能 参数",
                    "B product performance specs"
                ],
                "processing_metadata": {
                    "intent_model": "qwen-plus",
                    "decomposition_model": "qwen-max",
                    "processing_time_ms": 350
                }
            }
        }

    def get_all_queries(self) -> List[str]:
        """
        获取所有需要检索的 Query（包括原始 Query 和子 Query 的改写）。
        用于 LangGraph 的检索节点。
        """
        if not self.should_retrieve:
            return []

        # 如果已经生成了 final_retrieval_queries，直接使用
        if self.final_retrieval_queries:
            return self.final_retrieval_queries

        # 否则从 sub_queries 中提取
        all_queries = []
        for sub_query in self.sub_queries:
            if sub_query.rewritten_queries:
                all_queries.extend(sub_query.rewritten_queries)
            else:
                all_queries.append(sub_query.original_sub_query)

        # 去重
        return list(set(all_queries))

    def is_simple_query(self) -> bool:
        """判断是否为简单查询（无需分解）"""
        return self.intent == IntentType.SIMPLE_QA and not self.sub_queries


class QueryRewriteHistory(BaseModel):
    """
    查询重写历史记录。
    用于防止无限循环和调试。
    """
    original_query: str = Field(..., description="原始查询")
    rewrite_count: int = Field(..., description="重写次数")
    queries: List[str] = Field(..., description="历史查询列表")
    reasons: List[str] = Field(..., description="每次重写的原因")

    def should_stop(self, max_retries: int = 3) -> bool:
        """判断是否应该停止重写（防止无限循环）"""
        return self.rewrite_count >= max_retries


# ==================== 自我审核检查 ====================
if __name__ == "__main__":
    import json

    # 测试 IntentResponse
    intent_resp = IntentResponse(
        reasoning="用户询问年假政策，是简单问答",
        intent=IntentType.SIMPLE_QA,
        confidence=0.95
    )
    print("✅ IntentResponse 实例化成功")

    # 测试 SubQuery
    sub_query = SubQuery(
        original_sub_query="年假天数是多少？",
        rewritten_queries=["年假 天数", "annual leave days"]
    )
    print("✅ SubQuery 实例化成功")

    # 测试 DecompositionResponse
    decomp_resp = DecompositionResponse(
        reasoning="问题包含对比，需要分解",
        sub_queries=[sub_query],
        is_decomposable=True
    )
    print("✅ DecompositionResponse 实例化成功")

    # 测试 RewriteResponse
    rewrite_resp = RewriteResponse(
        reasoning="扩展查询词提升召回",
        rewritten_queries=["年假 天数", "annual leave", "vacation policy"]
    )
    print("✅ RewriteResponse 实例化成功")

    # 测试 ProcessedQueryState
    processed_state = ProcessedQueryState(
        original_query="对比A和B产品",
        intent=IntentType.COMPLEX_QA,
        should_retrieve=True,
        sub_queries=[sub_query],
        final_retrieval_queries=["A产品", "B产品"]
    )
    print("✅ ProcessedQueryState 实例化成功")

    # 测试辅助方法
    queries = processed_state.get_all_queries()
    print(f"✅ get_all_queries() 返回: {queries}")

    is_simple = processed_state.is_simple_query()
    print(f"✅ is_simple_query() 返回: {is_simple}")

    # 测试 QueryRewriteHistory
    history = QueryRewriteHistory(
        original_query="test",
        rewrite_count=2,
        queries=["test", "test v2"],
        reasons=["扩展", "简化"]
    )
    should_stop = history.should_stop(max_retries=3)
    print(f"✅ QueryRewriteHistory.should_stop() 返回: {should_stop}")

    # 输出 JSON Schema
    print("\n📄 IntentType 枚举值:")
    print([e.value for e in IntentType])

    print("\n✅ 所有查询模型自我审核通过！")